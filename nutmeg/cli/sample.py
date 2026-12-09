"""Sample neutrino-nucleus events from a local or Hugging Face NUTMEG M2 model."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

import nutmeg._runtime  # noqa: F401
from nutmeg.cli.banner import print_banner
from nutmeg.cli.hf import is_hf_repo_id, resolve_model_checkpoint


def _select_device(requested: str) -> torch.device:
    req = requested.strip().lower()
    if req == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        # Note: M2 exact-closure geometry uses FP64 arithmetic; CPU is the
        # safest default on Apple Silicon where MPS lacks float64 support.
        return torch.device("cpu")
    return torch.device(req)


def _resolve_world_index(registry: dict[str, Any], world_spec: str) -> tuple[int, dict[str, Any]]:
    worlds = registry.get("worlds", [])
    if not worlds:
        raise ValueError("worlds.json contains no worlds")
    try:
        idx = int(world_spec)
        if 0 <= idx < len(worlds):
            return idx, worlds[idx]
    except ValueError:
        pass
    needle = world_spec.strip().lower()
    for i, w in enumerate(worlds):
        label = f"{w.get('name', '')}/{w.get('release', '')}/{w.get('tune', '')}".lower()
        if needle == label or needle in label or needle == str(w.get("key", "")).lower():
            return i, w
    available = [f"{i}: {w.get('name')}/{w.get('release')}/{w.get('tune')}" for i, w in enumerate(worlds[:12])]
    raise ValueError(f"World {world_spec!r} not found. Examples:\n  " + "\n  ".join(available))


def _load_lora_payload(
    lora_adapter: str | Path,
    *,
    model_or_path: str,
    revision: str | None = None,
) -> dict[str, Any]:
    lora_p = Path(lora_adapter).expanduser()
    if not lora_p.is_file() and is_hf_repo_id(model_or_path):
        from huggingface_hub import hf_hub_download

        lora_p = Path(
            hf_hub_download(
                repo_id=model_or_path,
                filename=str(lora_adapter),
                revision=revision,
            )
        )
    if not lora_p.is_file():
        raise FileNotFoundError(f"LoRA adapter checkpoint not found: {lora_adapter!r}")
    return torch.load(lora_p, map_location="cpu", weights_only=False)


def _apply_lora_payload(
    c: torch.nn.Module,
    k: torch.nn.Module,
    lora_payload: Mapping[str, Any],
    *,
    use_raw: bool,
    adapted_meta: dict[str, Any] | None,
) -> tuple[dict[str, Any], str | None]:
    from nutmeg.uq.fast_lora_zp import load_lora_checkpoint_into_models

    lora_which = "raw" if (use_raw and "raw" in lora_payload) else ("ema" if "ema" in lora_payload else "raw")
    c.float()
    k.float()
    prev_rms = os.environ.get("SC_LORA_RMS_FIX")
    os.environ["SC_LORA_RMS_FIX"] = "1"
    try:
        load_lora_checkpoint_into_models(c, k, lora_payload, which=lora_which, merge=True)
    finally:
        if prev_rms is None:
            os.environ.pop("SC_LORA_RMS_FIX", None)
        else:
            os.environ["SC_LORA_RMS_FIX"] = prev_rms

    branch = lora_payload.get(lora_which) or {}
    lora_meta = lora_payload.get("meta") or {}
    out_meta = dict(adapted_meta) if adapted_meta is not None else {}
    if "z" in branch:
        z_val = branch["z"]
        out_meta["z_cent"] = z_val.detach().cpu().tolist() if torch.is_tensor(z_val) else list(z_val)
    if "theta_rate" in branch:
        tr_val = branch["theta_rate"]
        out_meta["theta_rate"] = tr_val.detach().cpu().tolist() if torch.is_tensor(tr_val) else list(tr_val)
    if "arm" in lora_meta and "arm" not in out_meta:
        out_meta["arm"] = str(lora_meta["arm"])
    elif "arm" not in out_meta:
        out_meta["arm"] = str(lora_meta.get("init_mode") or lora_meta.get("theory_recipe") or "lora")
    if "base_model" in lora_meta and "base_model" not in out_meta:
        out_meta["base_model"] = str(lora_meta["base_model"])
    return out_meta, ("EMA" if lora_which == "ema" else None)


def load_m2_generator(
    model_or_path: str,
    *,
    worlds_path: str | Path | None = None,
    device: str = "auto",
    use_raw: bool = False,
    seed: int = 12345,
    revision: str | None = None,
    filename: str | None = None,
    lora_adapter: str | Path | None = None,
) -> dict[str, Any]:
    """Load a NUTMEG multi-channel M2 model from local disk or Hugging Face Hub."""
    from nutmeg.evaluation.m2_physics_validation import resolve_validation_contract
    from nutmeg.m2.channels import build_unified_open_catalog
    from nutmeg.m2.composition import load_multichan_network_state_dict, make_multichan_composition
    from nutmeg.m2.fast.config import M2FastConfig
    from nutmeg.m2.kinematics import (
        build_multichan_context,
        build_multichan_k,
        ensure_m2_standalone_env,
    )
    from nutmeg.m2.trainer import ParameterEMA, build_zmap_from_registry

    ensure_m2_standalone_env()

    ckpt_path, resolved_worlds = resolve_model_checkpoint(
        model_or_path,
        filename=filename,
        revision=revision,
    )
    w_path = Path(worlds_path) if worlds_path else resolved_worlds
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    lora_payload: dict[str, Any] | None = None
    is_standalone_lora = (
        isinstance(saved, Mapping)
        and "model" not in saved
        and "meta" in saved
        and ("ema" in saved or "raw" in saved)
    )
    if is_standalone_lora:
        if lora_adapter is not None:
            raise ValueError("Cannot pass lora_adapter when model_or_path is already a standalone LoRA checkpoint.")
        lora_payload = dict(saved)
        lora_meta = lora_payload.get("meta") or {}
        base_spec = lora_meta.get("base_model") or lora_meta.get("base_ckpt")
        if not base_spec:
            raise ValueError(
                "Standalone LoRA checkpoint has no 'model' state_dict and no 'meta.base_model'/'meta.base_ckpt'; "
                "pass the base model via --model and the LoRA checkpoint via --lora-adapter."
            )
        base_ckpt_path, base_worlds = resolve_model_checkpoint(str(base_spec), revision=revision)
        saved = torch.load(base_ckpt_path, map_location="cpu", weights_only=False)
        if w_path is None:
            w_path = base_worlds
    elif lora_adapter is not None:
        lora_payload = _load_lora_payload(lora_adapter, model_or_path=model_or_path, revision=revision)

    if w_path is not None and w_path.is_file():
        registry = json.loads(w_path.read_text(encoding="utf-8"))
    elif "worlds" in saved and isinstance(saved["worlds"], dict):
        registry = saved["worlds"]
    elif "registry" in saved and isinstance(saved["registry"], dict):
        registry = saved["registry"]
    else:
        raise FileNotFoundError(
            "Could not find worlds.json alongside checkpoint and checkpoint has no embedded registry. "
            "Pass --worlds /path/to/worlds.json."
        )

    dev = _select_device(device)
    contract = resolve_validation_contract(saved, registry)
    active_channels = sorted(registry["channels"].keys())
    ucat = build_unified_open_catalog()
    zmap = build_zmap_from_registry(registry, seed, dev)
    c = make_multichan_composition(
        ucat,
        zmap,
        channels=active_channels,
        device=dev,
        seed=seed,
        s_loss=True,
        joint_support=True,
        compile_fast=False,
        rate_head=contract["rate_head"],
        rate_knots=contract["rate_knots"],
        rate_mode=contract["rate_mode"],
        e_lo=contract["e_lo"],
        e_hi=contract["e_hi"],
        slot_cap=contract["slot_cap"],
        allow_high_e_beyond_9_gev=contract["allow_high_e_beyond_9_gev"],
    )
    k, k_trainer = build_multichan_k(
        zmap,
        seed=seed,
        device=dev,
        fast_cfg=M2FastConfig.for_tier("off"),
        compile_k=False,
        k_backbone=contract["k_backbone"],
        slot_cap=contract["slot_cap"],
        qmax=contract["qmax"],
    )
    context = build_multichan_context(ucat, k_backbone=contract["k_backbone"]).to(dev)
    network = torch.nn.ModuleDict({"composition": c, "kinematics": k, "context": context, "zmap": zmap})
    load_multichan_network_state_dict(network, saved["model"], ckpt_contract=saved.get("contract"))

    weight_tag = "RAW"
    if saved.get("weights") == "ema" and "ema" not in saved:
        weight_tag = "EMA"
    elif not use_raw and "ema" in saved:
        ema = ParameterEMA(network, decay=float(saved["ema"].get("decay", 0.999)))
        ema.load_state_dict(saved["ema"], dev)
        ema.swap_into(network)
        weight_tag = "EMA"

    adapted_meta: dict[str, Any] | None = (
        dict(saved["adapted_meta"]) if isinstance(saved.get("adapted_meta"), Mapping) else None
    )
    if lora_payload is not None:
        adapted_meta, lora_wtag = _apply_lora_payload(
            c,
            k,
            lora_payload,
            use_raw=use_raw,
            adapted_meta=adapted_meta,
        )
        if lora_wtag is not None:
            weight_tag = lora_wtag

    network.eval()
    k._val59 = True
    k.cmp_eps = 0.0

    if dev.type == "cuda":
        from nutmeg.m2.fast_inference import enable_m2_multichan_fast_inference

        enable_m2_multichan_fast_inference(c, ucat, device=dev)

    return {
        "checkpoint": str(ckpt_path),
        "step": int(saved.get("step", 0)),
        "weight_tag": weight_tag,
        "device": dev,
        "registry": registry,
        "contract": contract,
        "e_lo": float(contract["e_lo"]),
        "e_hi": float(contract["e_hi"]),
        "ucat": ucat,
        "c": c,
        "k": k,
        "k_trainer": k_trainer,
        "context": context,
        "zmap": zmap,
        "channels": active_channels,
        "adapted_meta": adapted_meta,
    }


def _build_chunk_rows_cpu(
    e_chunk: np.ndarray,
    *,
    proj_pdg: int,
    tgt_pdg: int,
    m_tgt: float,
    tbl: Any,
    slot_cap: int,
    zmap: Any,
    world_idx: int,
    z_cent_np: np.ndarray | None,
) -> dict[str, torch.Tensor]:
    from nutmeg._runtime._brc.full_event_cm_brc_stage_a import brc_kmag
    from nutmeg._runtime._brc.full_event_cm_invariants_first import scalar_context

    bsz = int(len(e_chunk))
    e_f64 = np.asarray(e_chunk, dtype=np.float64)
    ip4_64 = np.zeros((bsz, 2, 4), dtype=np.float64)
    ip4_64[:, 0, 0] = e_f64
    ip4_64[:, 0, 3] = e_f64
    ip4_64[:, 1, 0] = float(m_tgt)
    pf64 = torch.from_numpy(ip4_64)

    beam64 = pf64[:, 0, :]
    p_tot64 = pf64.sum(dim=1)
    w64 = (p_tot64[:, 0].square() - p_tot64[:, 1:].square().sum(dim=-1)).clamp_min(1e-12).sqrt()
    basis64 = torch.eye(3, dtype=torch.float64).unsqueeze(0).expand(bsz, 3, 3).contiguous()
    kmag_t = brc_kmag(beam64, p_tot64, w64).float()
    scal_t = scalar_context(pf64[:, 0, 0], w64).float()

    init_pdg_t = torch.tensor([int(proj_pdg), int(tgt_pdg)], dtype=torch.long).unsqueeze(0).expand(bsz, 2).contiguous()
    init_cls_t = tbl.initial_classes.detach().cpu().long().unsqueeze(0).expand(bsz, 2).contiguous()
    init_m_t = torch.tensor([0.0, float(m_tgt)], dtype=torch.float32).unsqueeze(0).expand(bsz, 2).contiguous()
    init_mask_t = torch.ones((bsz, 2), dtype=torch.bool)

    ndial = int(getattr(zmap, "ndial", 0))
    zdim = int(zmap.zdim)
    if z_cent_np is not None:
        zp_world_t = torch.full((bsz,), -1, dtype=torch.long)
        zp_free_t = torch.from_numpy(z_cent_np).to(dtype=torch.float32).view(1, 1, zdim).expand(bsz, 1, zdim).clone()
    else:
        zp_world_t = torch.full((bsz,), int(world_idx), dtype=torch.long)
        zp_free_t = torch.zeros((bsz, 1, zdim), dtype=torch.float32)

    return dict(
        initial_p4=pf64,
        initial_pdg=init_pdg_t,
        initial_species_id=init_cls_t,
        initial_masses=init_m_t,
        initial_mask=init_mask_t,
        W=w64,
        P=p_tot64,
        basis=basis64,
        beam=beam64.float(),
        kmag=kmag_t,
        projectile_index=torch.zeros(bsz, dtype=torch.long),
        scalars=scal_t,
        classes=torch.zeros((bsz, slot_cap), dtype=torch.long),
        modes=torch.zeros((bsz, slot_cap), dtype=torch.long),
        slot_mask=torch.zeros((bsz, slot_cap), dtype=torch.bool),
        variable=torch.zeros((bsz, slot_cap), dtype=torch.bool),
        p=torch.zeros((bsz, slot_cap, 4), dtype=torch.float32),
        zp_world=zp_world_t,
        zp_dial=torch.zeros((bsz, 1, ndial), dtype=torch.float32),
        zp_free=zp_free_t,
        zp_sfac=torch.zeros(bsz, dtype=torch.float64),
    )


@torch.no_grad()
def sample_events(
    bundle: dict[str, Any],
    *,
    channel: str,
    n_events: int,
    energy_gev: float | None = None,
    energy_min: float = 0.2,
    energy_max: float = 5.0,
    world: str | None = None,
    world_spec: str | None = None,
    batch_size: int = 512,
    seed: int = 42,
) -> dict[str, Any]:
    """Draw ``n_events`` events from a loaded NUTMEG M2 model with exact conservation."""
    from nutmeg.evaluation.m2_physics_validation import sample_multichan_chunk
    from nutmeg.m2.channels import CHANNELS, TARGET_INFO
    from nutmeg.m2.fast_inference import DEFAULT_K_MAX_SLOTS

    if channel not in bundle["channels"]:
        raise ValueError(f"Channel {channel!r} not in model channels: {bundle['channels']}")

    zmap = bundle["zmap"]
    eff_world = world if world is not None else world_spec
    adapted_meta = bundle.get("adapted_meta")
    has_adapted_z = isinstance(adapted_meta, Mapping) and adapted_meta.get("z_cent") is not None
    if eff_world is None:
        eff_world = "adapted" if has_adapted_z else "0"

    z_cent_np: np.ndarray | None = None
    if str(eff_world).strip().lower() == "adapted":
        if not has_adapted_z:
            raise ValueError("world='adapted' requested, but loaded bundle has no adapted_meta['z_cent'].")
        z_cent_np = np.asarray(adapted_meta["z_cent"], dtype=np.float32).reshape(-1)
        if z_cent_np.size != int(zmap.zdim):
            raise ValueError(f"adapted_meta['z_cent'] has dim {z_cent_np.size}, expected {int(zmap.zdim)}")
        world_idx = -1
        arm = str(adapted_meta.get("arm") or adapted_meta.get("theory_recipe") or "default")
        world_meta: dict[str, Any] = {
            "name": f"adapted ({arm})",
            "release": str(adapted_meta.get("campaign", "")),
            "tune": arm,
            "adapted": True,
            "z_cent": z_cent_np.tolist(),
        }
    else:
        world_idx, world_meta = _resolve_world_index(bundle["registry"], str(eff_world))

    proj_pdg, tgt_pdg = CHANNELS[channel]
    tgt_spec = TARGET_INFO[tgt_pdg]
    m_tgt = float(tgt_spec.mass)
    dev = bundle["device"]
    c = bundle["c"]
    k = bundle["k"]
    k_trainer = bundle["k_trainer"]
    context = bundle["context"]
    ucat = bundle["ucat"]
    tbl = c.reactions[channel]
    slot_cap = int(bundle["contract"]["slot_cap"])

    rng = np.random.default_rng(int(seed))
    if energy_gev is not None:
        energies = np.full(int(n_events), float(energy_gev), dtype=np.float64)
    else:
        energies = rng.uniform(float(energy_min), float(energy_max), size=int(n_events))

    all_init_pdg: list[np.ndarray] = []
    all_init_p4: list[np.ndarray] = []
    all_final_pdg: list[np.ndarray] = []
    all_final_p4: list[np.ndarray] = []
    all_final_mask: list[np.ndarray] = []
    max_dp_lab = 0.0
    n_valid = 0

    for start in range(0, int(n_events), int(batch_size)):
        e_chunk = energies[start : start + int(batch_size)]
        rows_cpu = _build_chunk_rows_cpu(
            e_chunk,
            proj_pdg=int(proj_pdg),
            tgt_pdg=int(tgt_pdg),
            m_tgt=m_tgt,
            tbl=tbl,
            slot_cap=slot_cap,
            zmap=zmap,
            world_idx=world_idx,
            z_cent_np=z_cent_np,
        )
        res = sample_multichan_chunk(
            c,
            k,
            context,
            zmap,
            k_trainer,
            ucat,
            channel,
            rows_cpu,
            dev,
            seed=int(seed) + start,
            k_max_slots=DEFAULT_K_MAX_SLOTS,
        )
        nv = int(res["n_valid"])
        if nv > 0:
            vs = res["valid_src"].numpy()
            n_valid += nv
            all_init_pdg.append(rows_cpu["initial_pdg"].numpy()[vs])
            all_init_p4.append(res["initial_p4"].numpy())
            all_final_pdg.append(res["pdg"].numpy())
            all_final_p4.append(res["p4_lab"].numpy())
            all_final_mask.append(res["slot_mask"].numpy())
            lc = res["lab_closure"].numpy()
            if lc.size > 0 and np.any(np.isfinite(lc)):
                max_dp_lab = max(max_dp_lab, float(np.nanmax(lc)))

    if n_valid == 0:
        return {
            "channel": channel,
            "world_index": world_idx,
            "world": world_meta,
            "n_events": int(n_events),
            "n_valid": 0,
            "valid_frac": 0.0,
            "max_dp_lab_gev": 0.0,
            "initial_pdg": np.empty((0, 2), dtype=np.int64),
            "initial_p4": np.empty((0, 2, 4), dtype=np.float64),
            "final_pdg": np.empty((0, 1), dtype=np.int64),
            "final_p4": np.empty((0, 1, 4), dtype=np.float64),
            "final_mask": np.empty((0, 1), dtype=bool),
        }

    m_max = max(arr.shape[1] for arr in all_final_p4)

    def _pad_slots(arr: np.ndarray) -> np.ndarray:
        if arr.shape[1] == m_max:
            return arr
        pad_width = [(0, 0), (0, m_max - arr.shape[1])] + [(0, 0)] * (arr.ndim - 2)
        return np.pad(arr, pad_width, mode="constant", constant_values=0)

    return {
        "channel": channel,
        "world_index": world_idx,
        "world": world_meta,
        "n_events": int(n_events),
        "n_valid": n_valid,
        "valid_frac": float(n_valid) / max(int(n_events), 1),
        "max_dp_lab_gev": max_dp_lab,
        "initial_pdg": np.concatenate(all_init_pdg, axis=0),
        "initial_p4": np.concatenate(all_init_p4, axis=0),
        "final_pdg": np.concatenate([_pad_slots(x) for x in all_final_pdg], axis=0),
        "final_p4": np.concatenate([_pad_slots(x) for x in all_final_p4], axis=0),
        "final_mask": np.concatenate([_pad_slots(x) for x in all_final_mask], axis=0),
    }


def sample_main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for ``nutmeg sample`` / ``nutmeg-sample``."""
    if sys.argv[0].endswith("nutmeg-sample"):
        print_banner(stream=sys.stderr)
    parser = argparse.ArgumentParser(
        prog="nutmeg sample",
        description="Sample neutrino-nucleus events from a local or Hugging Face NUTMEG M2 checkpoint.",
    )
    parser.add_argument(
        "--model",
        "--checkpoint",
        dest="model",
        required=True,
        help="Local checkpoint .pt file, model directory, or Hugging Face repo ID (e.g. NUTMEG-Generator/nutmeg-m2-50gev).",
    )
    parser.add_argument("--worlds", default=None, help="Path to worlds.json (optional if colocated or embedded).")
    parser.add_argument("--channel", default="nu14_Ar40", help="Interaction channel (default: nu14_Ar40).")
    parser.add_argument(
        "--world",
        default=None,
        help="Generator world index, name/tune substring, or 'adapted' (default: 'adapted' when adapted_meta exists, else '0').",
    )
    parser.add_argument(
        "--events",
        "--n-events",
        "-n",
        dest="events",
        type=int,
        default=1000,
        help="Number of events to sample (default: 1000).",
    )
    parser.add_argument("--energy", type=float, default=None, help="Fixed incoming neutrino energy in GeV.")
    parser.add_argument(
        "--energy-min",
        "--e-min",
        dest="energy_min",
        type=float,
        default=0.2,
        help="Min uniform energy in GeV if --energy is omitted.",
    )
    parser.add_argument(
        "--energy-max",
        "--e-max",
        dest="energy_max",
        type=float,
        default=5.0,
        help="Max uniform energy in GeV if --energy is omitted.",
    )
    parser.add_argument("--batch-size", type=int, default=512, help="Sampling batch size (default: 512).")
    parser.add_argument("--device", default="auto", help="Compute device: auto, cpu, or cuda (default: auto).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument("--use-raw", action="store_true", help="Use raw weights instead of EMA weights.")
    parser.add_argument("--revision", default=None, help="Optional Hugging Face Hub git revision.")
    parser.add_argument(
        "--filename",
        default=None,
        help="Optional checkpoint filename inside a model directory or Hugging Face repo (e.g. model_r10_bma_full.pt).",
    )
    parser.add_argument(
        "--lora-adapter",
        default=None,
        help="Optional LoRA adapter checkpoint (.pt) to merge onto the loaded model.",
    )
    parser.add_argument("--out", "-o", default=None, help="Output path (.npz or .h5).")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    bundle = load_m2_generator(
        args.model,
        worlds_path=args.worlds,
        device=args.device,
        use_raw=args.use_raw,
        seed=args.seed,
        revision=args.revision,
        filename=args.filename,
        lora_adapter=args.lora_adapter,
    )
    res = sample_events(
        bundle,
        channel=args.channel,
        n_events=args.events,
        energy_gev=args.energy,
        energy_min=args.energy_min,
        energy_max=args.energy_max,
        world=args.world,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    dt = time.perf_counter() - t0
    w = res["world"]
    w_label = str(w.get("name")) if w.get("adapted") else f"{w.get('name')}/{w.get('release')}/{w.get('tune')}"
    print(f"Model      : {bundle['checkpoint']} (step={bundle['step']}, {bundle['weight_tag']})")
    print(f"Channel    : {res['channel']} | World {res['world_index']} ({w_label})")
    print(f"Events     : {res['n_events']} in {dt:.2f}s ({res['n_events']/max(dt, 1e-6):.1f} ev/s)")
    print(f"Valid      : {res['n_valid']}/{res['n_events']} ({100.0*res['valid_frac']:.2f}%) | max|ΔP_lab| = {res['max_dp_lab_gev']:.3e} GeV")

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        if out_p.suffix == ".h5":
            from nutmeg.data.h5_writer import tensor_table_to_h5_arrays, write_generated_h5_shard

            init_mask = np.ones_like(res["initial_pdg"], dtype=bool)
            h5_arr = tensor_table_to_h5_arrays(
                {
                    "final_pdg": res["final_pdg"],
                    "final_mask": res["final_mask"],
                    "final_p4": res["final_p4"].astype(np.float32),
                },
                initial_pdg=res["initial_pdg"],
                initial_p4=res["initial_p4"].astype(np.float32),
                initial_mask=init_mask,
            )
            write_generated_h5_shard(out_p, h5_arr, split="train", overwrite=True)
        else:
            np.savez_compressed(
                out_p,
                initial_pdg=res["initial_pdg"],
                initial_p4=res["initial_p4"],
                final_pdg=res["final_pdg"],
                final_p4=res["final_p4"],
                final_mask=res["final_mask"],
            )
        print(f"Saved      : {out_p}")
    return 0
