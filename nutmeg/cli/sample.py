"""Sample neutrino-nucleus events from a local or Hugging Face NUTMEG M2 model."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

import nutmeg._runtime  # noqa: F401
from nutmeg.cli.banner import print_banner
from nutmeg.cli.hf import resolve_model_checkpoint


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


def load_m2_generator(
    model_or_path: str,
    *,
    worlds_path: str | Path | None = None,
    device: str = "auto",
    use_raw: bool = False,
    seed: int = 12345,
    revision: str | None = None,
    filename: str | None = None,
) -> dict[str, Any]:
    """Load a NUTMEG multi-channel M2 model from local disk or Hugging Face Hub."""
    from nutmeg.evaluation.m2_physics_validation import resolve_validation_contract
    from nutmeg.m2.channels import build_unified_open_catalog
    from nutmeg.m2.composition import load_multichan_network_state_dict, make_multichan_composition
    from nutmeg.m2.fast.config import M2FastConfig
    from nutmeg.m2.kinematics import build_multichan_context, build_multichan_k
    from nutmeg.m2.trainer import ParameterEMA, build_zmap_from_registry

    ckpt_path, resolved_worlds = resolve_model_checkpoint(
        model_or_path,
        filename=filename,
        revision=revision,
    )
    w_path = Path(worlds_path) if worlds_path else resolved_worlds
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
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
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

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
    )
    context = build_multichan_context(ucat, k_backbone=contract["k_backbone"]).to(dev)
    network = torch.nn.ModuleDict({"composition": c, "kinematics": k, "context": context, "zmap": zmap})
    load_multichan_network_state_dict(network, saved["model"])

    weight_tag = "RAW"
    if not use_raw and "ema" in saved:
        ema = ParameterEMA(network, decay=float(saved["ema"].get("decay", 0.999)))
        ema.load_state_dict(saved["ema"], dev)
        ema.swap_into(network)
        weight_tag = "EMA"

    network.eval()
    k._val59 = True
    k.cmp_eps = 0.0

    return {
        "checkpoint": str(ckpt_path),
        "step": int(saved.get("step", 0)),
        "weight_tag": weight_tag,
        "device": dev,
        "registry": registry,
        "contract": contract,
        "ucat": ucat,
        "c": c,
        "k": k,
        "k_trainer": k_trainer,
        "context": context,
        "zmap": zmap,
        "channels": active_channels,
    }


@torch.no_grad()
def sample_events(
    bundle: dict[str, Any],
    *,
    channel: str,
    n_events: int,
    energy_gev: float | None = None,
    energy_min: float = 0.2,
    energy_max: float = 5.0,
    world: str = "0",
    batch_size: int = 512,
    seed: int = 42,
) -> dict[str, Any]:
    """Draw ``n_events`` events from a loaded NUTMEG M2 model with exact conservation."""
    from eval24 import to_lab

    from nutmeg.m2.channels import CHANNELS, TARGET_INFO
    from nutmeg.m2.kinematics import build_sampled_rows_multichan, pack_k_encoded, set_lepton_chart

    if channel not in bundle["channels"]:
        raise ValueError(f"Channel {channel!r} not in model channels: {bundle['channels']}")

    world_idx, world_meta = _resolve_world_index(bundle["registry"], world)
    proj_pdg, tgt_pdg = CHANNELS[channel]
    tgt_spec = TARGET_INFO[tgt_pdg]
    m_tgt = float(tgt_spec.mass)
    dev = bundle["device"]
    c = bundle["c"]
    k = bundle["k"]
    context = bundle["context"]
    zmap = bundle["zmap"]
    ucat = bundle["ucat"]
    tbl = c.reactions[channel]
    slot_cap = int(bundle["contract"]["slot_cap"])
    pdg_lut = ucat["pdg"].cpu().numpy()

    rng = np.random.default_rng(int(seed))
    if energy_gev is not None:
        energies = np.full(int(n_events), float(energy_gev), dtype=np.float64)
    else:
        energies = rng.uniform(float(energy_min), float(energy_max), size=int(n_events))

    # Build initial states and sample in chunks
    all_init_pdg = []
    all_init_p4 = []
    all_final_pdg = []
    all_final_p4 = []
    all_final_mask = []
    max_dp_lab = 0.0
    n_valid = 0

    for start in range(0, int(n_events), int(batch_size)):
        e_chunk = energies[start : start + int(batch_size)]
        B = len(e_chunk)
        e_t = torch.from_numpy(e_chunk).to(device=dev, dtype=torch.float64)
        s_t = m_tgt * m_tgt + 2.0 * m_tgt * e_t
        W_t = torch.sqrt(s_t)

        # Initial 4-momenta in lab frame: projectile along +z, target at rest
        beam_lab = torch.zeros(B, 4, device=dev, dtype=torch.float64)
        beam_lab[:, 0] = e_t
        beam_lab[:, 3] = e_t
        tgt_lab = torch.zeros(B, 4, device=dev, dtype=torch.float64)
        tgt_lab[:, 0] = m_tgt
        P_lab = beam_lab + tgt_lab

        world_t = torch.full((B,), int(world_idx), device=dev, dtype=torch.long)
        ndial = int(getattr(zmap, "ndial", 0))
        dial_t = torch.zeros(B, max(ndial, 1), device=dev, dtype=torch.float32) if ndial > 0 else torch.zeros(B, 0, device=dev, dtype=torch.float32)
        free_t = torch.zeros(B, int(zmap.zdim), device=dev, dtype=torch.float32)
        z_t = zmap(world_t, dial_t, free_t) if hasattr(zmap, "forward") else zmap.label_z(world_t)

        gen = torch.Generator(device=dev).manual_seed(int(seed) + start)
        top_out = c.sample(
            channel=channel,
            s=s_t,
            z=z_t,
            generator=gen,
        )
        before_rows = {
            "W": W_t,
            "beam": beam_lab.float(),
            "P": P_lab.float(),
            "world": world_t,
            "dial": dial_t,
            "free": free_t,
        }
        rows_s = build_sampled_rows_multichan(tbl, ucat, channel, before_rows, top_out, Mg=slot_cap)
        ctx = context(rows_s)
        set_lepton_chart(k, channel)
        enc = pack_k_encoded(rows_s, ctx, z_t)
        k_out = k.sample(rows_s, enc, generator=gen)

        p4_lab = to_lab(k_out["p4_cm"], rows_s["P"].double(), rows_s["W"].double())
        cls_s = rows_s["cls"].cpu().numpy()
        mask_s = cls_s > 0
        pdg_s = np.where(mask_s, pdg_lut[np.clip(cls_s, 0, len(pdg_lut) - 1)], 0).astype(np.int64)
        p4_np = p4_lab.cpu().numpy()
        P_np = P_lab.cpu().numpy()

        sum_p4 = (p4_np * mask_s[..., None]).sum(axis=1)
        dp = np.abs(sum_p4 - P_np).max(axis=1)
        valid_chunk = np.isfinite(dp) & (dp < 1e-4)
        n_valid += int(valid_chunk.sum())
        if np.any(np.isfinite(dp)):
            max_dp_lab = max(max_dp_lab, float(np.nanmax(dp)))

        init_pdg = np.tile(np.array([[proj_pdg, tgt_pdg]], dtype=np.int64), (B, 1))
        init_p4 = np.stack([beam_lab.cpu().numpy(), tgt_lab.cpu().numpy()], axis=1)
        all_init_pdg.append(init_pdg)
        all_init_p4.append(init_p4)
        all_final_pdg.append(pdg_s)
        all_final_p4.append(p4_np)
        all_final_mask.append(mask_s)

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
        "final_pdg": np.concatenate(all_final_pdg, axis=0),
        "final_p4": np.concatenate(all_final_p4, axis=0),
        "final_mask": np.concatenate(all_final_mask, axis=0),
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
    parser.add_argument("--world", default="0", help="Generator world index or name/tune substring (default: 0).")
    parser.add_argument("--events", "-n", type=int, default=1000, help="Number of events to sample (default: 1000).")
    parser.add_argument("--energy", type=float, default=None, help="Fixed incoming neutrino energy in GeV.")
    parser.add_argument("--energy-min", type=float, default=0.2, help="Min uniform energy in GeV if --energy is omitted.")
    parser.add_argument("--energy-max", type=float, default=5.0, help="Max uniform energy in GeV if --energy is omitted.")
    parser.add_argument("--batch-size", type=int, default=512, help="Sampling batch size (default: 512).")
    parser.add_argument("--device", default="auto", help="Compute device: auto, cpu, or cuda (default: auto).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument("--use-raw", action="store_true", help="Use raw weights instead of EMA weights.")
    parser.add_argument("--revision", default=None, help="Optional Hugging Face Hub git revision.")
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
    w_label = f"{w.get('name')}/{w.get('release')}/{w.get('tune')}"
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
