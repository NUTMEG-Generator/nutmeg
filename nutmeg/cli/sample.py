"""Sample neutrino-nucleus events from a local or Hugging Face NUTMEG M2 model."""
from __future__ import annotations

import argparse
import difflib
import json
import math
import os
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from nutmeg.cli._common import prepare_subcommand_cli, print_cli_error
from nutmeg.cli.hf import _configure_hf_proxy_defaults, is_hf_repo_id, resolve_model_checkpoint

if TYPE_CHECKING:
    import numpy as np
    import torch

_SUPPORTED_CHANNELS: tuple[tuple[str, str, str], ...] = (
    ("nu14_Ar40", "nu_mu (PDG 14)", "Ar-40 (PDG 1000180400)"),
    ("nu-14_Ar40", "anti-nu_mu (PDG -14)", "Ar-40 (PDG 1000180400)"),
    ("nu12_Ar40", "nu_e (PDG 12)", "Ar-40 (PDG 1000180400)"),
    ("nu-12_Ar40", "anti-nu_e (PDG -12)", "Ar-40 (PDG 1000180400)"),
    ("nu14_C12", "nu_mu (PDG 14)", "C-12 (PDG 1000060120)"),
    ("nu-14_C12", "anti-nu_mu (PDG -14)", "C-12 (PDG 1000060120)"),
    ("nu12_C12", "nu_e (PDG 12)", "C-12 (PDG 1000060120)"),
    ("nu-12_C12", "anti-nu_e (PDG -12)", "C-12 (PDG 1000060120)"),
    ("nu14_O16", "nu_mu (PDG 14)", "O-16 (PDG 1000080160)"),
    ("nu-14_O16", "anti-nu_mu (PDG -14)", "O-16 (PDG 1000080160)"),
    ("nu12_O16", "nu_e (PDG 12)", "O-16 (PDG 1000080160)"),
    ("nu-12_O16", "anti-nu_e (PDG -12)", "O-16 (PDG 1000080160)"),
    ("nu14_p", "nu_mu (PDG 14)", "proton (PDG 2212)"),
    ("nu-14_p", "anti-nu_mu (PDG -14)", "proton (PDG 2212)"),
    ("nu12_p", "nu_e (PDG 12)", "proton (PDG 2212)"),
    ("nu-12_p", "anti-nu_e (PDG -12)", "proton (PDG 2212)"),
    ("nu14_n", "nu_mu (PDG 14)", "neutron (PDG 2112)"),
    ("nu-14_n", "anti-nu_mu (PDG -14)", "neutron (PDG 2112)"),
)
_KNOWN_CHANNEL_NAMES: tuple[str, ...] = tuple(name for name, _, _ in _SUPPORTED_CHANNELS)


def format_channels_table() -> str:
    """Format the 18 supported neutrino-nucleus reaction channels."""
    lines = [f"Supported neutrino-nucleus channels ({len(_SUPPORTED_CHANNELS)}):"]
    for name, proj, tgt in _SUPPORTED_CHANNELS:
        lines.append(f"  {name:<12}  {proj:<20} on {tgt}")
    return "\n".join(lines)


def _validate_sample_device(device: str) -> str:
    req = device.strip().lower()
    if req in {"auto", "cpu", "mps", "cuda"}:
        return req
    if req.startswith("cuda:") and req[5:].isdigit():
        return req
    if req.startswith("mps:") and req[4:].isdigit():
        return req
    raise ValueError(f"Unsupported --device {device!r}; expected auto, cpu, mps, cuda, or cuda:<idx>.")


def _parse_batch_size_arg(raw: str) -> int | Literal["auto"]:
    val = raw.strip().lower()
    if val == "auto":
        return "auto"
    try:
        parsed = int(val)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected 'auto' or positive integer, got {raw!r}") from exc
    return parsed


def _select_device(requested: str) -> torch.device:
    import torch

    req = requested.strip().lower()
    if req == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(req)


def _resolve_world_index(registry: Mapping[str, Any], world_spec: str) -> tuple[int, dict[str, Any]]:
    worlds = registry.get("worlds", [])
    if not worlds:
        raise ValueError("worlds.json contains no worlds")
    try:
        idx = int(world_spec)
        if 0 <= idx < len(worlds):
            return idx, dict(worlds[idx])
    except ValueError:
        pass
    needle = world_spec.strip().lower()
    for i, w in enumerate(worlds):
        label = f"{w.get('name', '')}/{w.get('release', '')}/{w.get('tune', '')}".lower()
        if needle == label or needle in label or needle == str(w.get("key", "")).lower():
            return i, dict(w)
    available = [
        f"{entry['index']}: {entry.get('name')}/{entry.get('release')}/{entry.get('tune')}"
        for entry in list_unique_worlds(registry)[:16]
    ]
    raise ValueError(f"World {world_spec!r} not found. Available unique worlds:\n  " + "\n  ".join(available))


def list_unique_worlds(registry: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return deduplicated unique ``(name, release, tune)`` entries from ``worlds.json``."""
    worlds = registry.get("worlds", [])
    seen: dict[tuple[str, str, str], dict[str, Any]] = {}
    for i, w in enumerate(worlds):
        name = str(w.get("name", ""))
        release = str(w.get("release", ""))
        tune = str(w.get("tune", ""))
        key = (name, release, tune)
        if key not in seen:
            seen[key] = {
                "index": i,
                "name": name,
                "release": release,
                "tune": tune,
                "label": f"{name}/{release}/{tune}",
                "n_entries": 1,
            }
        else:
            seen[key]["n_entries"] += 1
    return list(seen.values())


def _parse_zprime_spec(spec: str | Path | Sequence[float] | np.ndarray, expected_dim: int) -> np.ndarray:
    """Parse an explicit latent ``z'`` vector from array, string, or `.npy`/`.npz`/`.json` path."""
    import numpy as np

    arr: np.ndarray | None = None
    if isinstance(spec, (np.ndarray, list, tuple)):
        arr = np.asarray(spec, dtype=np.float32)
    else:
        raw = str(spec).strip()
        p = Path(raw).expanduser()
        if p.is_file():
            if p.suffix.lower() == ".npy":
                arr = np.asarray(np.load(p), dtype=np.float32)
            elif p.suffix.lower() == ".npz":
                with np.load(p) as npz:
                    for key in ("z_cent", "zprime", "z"):
                        if key in npz:
                            arr = np.asarray(npz[key], dtype=np.float32)
                            break
                    if arr is None:
                        arr = np.asarray(npz[npz.files[0]], dtype=np.float32)
            elif p.suffix.lower() == ".json":
                payload = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(payload, Mapping):
                    for key in ("z_cent", "zprime", "z"):
                        if key in payload:
                            payload = payload[key]
                            break
                arr = np.asarray(payload, dtype=np.float32)
            else:
                tokens = [tok for tok in raw.replace(",", " ").split() if tok]
                arr = np.asarray([float(tok) for tok in tokens], dtype=np.float32)
        else:
            if raw.startswith("[") and raw.endswith("]"):
                arr = np.asarray(json.loads(raw), dtype=np.float32)
            else:
                tokens = [tok for tok in raw.replace(",", " ").split() if tok]
                if not tokens:
                    raise ValueError(f"Empty --zprime specification: {spec!r}")
                arr = np.asarray([float(tok) for tok in tokens], dtype=np.float32)

    flat = arr.reshape(-1)
    if flat.size != int(expected_dim):
        raise ValueError(f"Expected z' vector of length {int(expected_dim)}, got {flat.size} from {spec!r}.")
    if not np.all(np.isfinite(flat)):
        raise ValueError("Custom z' vector contains non-finite values.")
    return flat.astype(np.float32)


def _compute_centroid_zprime(
    registry: Mapping[str, Any],
    zmap: Any,
    *,
    family_balanced: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute the latent centroid across unique generator worlds (family-balanced or uniform)."""
    import numpy as np
    import torch

    uniq = list_unique_worlds(registry)
    if not uniq:
        raise ValueError("worlds.json contains no worlds to compute a centroid.")
    indices = torch.tensor([int(entry["index"]) for entry in uniq], dtype=torch.long)
    with torch.no_grad():
        dev = next(zmap.parameters()).device
        z_uniq = zmap.label_z(indices.to(dev)).detach().cpu().numpy().astype(np.float64)

    if family_balanced:
        by_family: dict[str, list[np.ndarray]] = {}
        for entry, z_vec in zip(uniq, z_uniq):
            by_family.setdefault(str(entry["name"]), []).append(z_vec)
        fam_means = [np.mean(vecs, axis=0) for vecs in by_family.values()]
        z_cent = np.mean(fam_means, axis=0).astype(np.float32)
        label = "centroid (family-balanced)"
        desc = f"{len(uniq)} unique worlds across {len(by_family)} generator families"
    else:
        z_cent = np.mean(z_uniq, axis=0).astype(np.float32)
        label = "centroid-uniform"
        desc = f"{len(uniq)} unique worlds (equal world weight)"

    meta = {
        "name": label,
        "release": desc,
        "tune": "mean",
        "centroid": True,
        "family_balanced": bool(family_balanced),
        "z_cent": z_cent.tolist(),
    }
    return z_cent, meta


def format_worlds_table(
    registry: Mapping[str, Any],
    *,
    adapted_meta: Mapping[str, Any] | None = None,
    checkpoint: str = "",
) -> str:
    """Format deduplicated generator worlds and special ``--world`` selectors."""
    uniq = list_unique_worlds(registry)
    has_adapted = isinstance(adapted_meta, Mapping) and adapted_meta.get("z_cent") is not None
    lines: list[str] = []
    if checkpoint:
        lines.append(f"Checkpoint: {checkpoint}")
    lines.append(f"Unique generator worlds ({len(uniq)}):")
    for pos, entry in enumerate(uniq):
        marker = "  [default]" if (pos == 0 and not has_adapted) else ""
        lines.append(f"  {entry['index']:3d}: {entry['label']}{marker}")
    lines.append("")
    lines.append("Special selectors:")
    if has_adapted and adapted_meta is not None:
        arm = str(adapted_meta.get("arm") or adapted_meta.get("theory_recipe") or "default")
        lines.append(f"  adapted          : fitted experimental z' ({arm})  [default]")
    lines.append("  centroid         : family-balanced latent mean across all generator families")
    lines.append("  centroid-uniform : uniform latent mean across unique worlds")
    lines.append("  --zprime <vec>   : explicit float vector (CSV, JSON list, or .npy/.npz/.json path)")
    return "\n".join(lines)


def _load_worlds_and_meta(
    model_or_path: str,
    *,
    worlds_path: str | Path | None = None,
    revision: str | None = None,
    filename: str | None = None,
    lora_adapter: str | Path | None = None,
) -> tuple[Path, dict[str, Any], dict[str, Any] | None]:
    """Load ``worlds.json`` and lightweight checkpoint ``adapted_meta`` for ``--list-worlds``."""
    import torch

    ckpt_path, resolved_worlds = resolve_model_checkpoint(model_or_path, filename=filename, revision=revision)
    w_path = Path(worlds_path) if worlds_path else resolved_worlds
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    adapted_meta = dict(saved["adapted_meta"]) if isinstance(saved.get("adapted_meta"), Mapping) else None

    if isinstance(saved, Mapping) and "model" not in saved and "meta" in saved and ("ema" in saved or "raw" in saved):
        lora_meta = saved.get("meta") or {}
        base_spec = lora_meta.get("base_model") or lora_meta.get("base_ckpt")
        if w_path is None and base_spec:
            _, w_path = resolve_model_checkpoint(str(base_spec), revision=revision)
        branch = saved.get("ema") or saved.get("raw") or {}
        if "z" in branch:
            adapted_meta = dict(adapted_meta or {})
            z_val = branch["z"]
            adapted_meta["z_cent"] = z_val.detach().cpu().tolist() if torch.is_tensor(z_val) else list(z_val)
            adapted_meta.setdefault("arm", str(lora_meta.get("arm") or lora_meta.get("init_mode") or "lora"))

    if lora_adapter is not None:
        lp = _load_lora_payload(lora_adapter, model_or_path=model_or_path, revision=revision)
        branch = lp.get("ema") or lp.get("raw") or {}
        lora_meta = lp.get("meta") or {}
        if "z" in branch:
            adapted_meta = dict(adapted_meta or {})
            z_val = branch["z"]
            adapted_meta["z_cent"] = z_val.detach().cpu().tolist() if torch.is_tensor(z_val) else list(z_val)
            adapted_meta.setdefault("arm", str(lora_meta.get("arm") or lora_meta.get("init_mode") or "lora"))

    if w_path is not None and w_path.is_file():
        registry = json.loads(w_path.read_text(encoding="utf-8"))
    elif isinstance(saved, Mapping) and isinstance(saved.get("worlds"), dict):
        registry = saved["worlds"]
    elif isinstance(saved, Mapping) and isinstance(saved.get("registry"), dict):
        registry = saved["registry"]
    else:
        raise FileNotFoundError(
            "Could not find worlds.json alongside checkpoint and checkpoint has no embedded registry. "
            "Pass --worlds /path/to/worlds.json."
        )
    return ckpt_path, registry, adapted_meta


def _load_lora_payload(
    lora_adapter: str | Path,
    *,
    model_or_path: str,
    revision: str | None = None,
) -> dict[str, Any]:
    import torch

    lora_p = Path(lora_adapter).expanduser()
    if not lora_p.is_file() and is_hf_repo_id(model_or_path):
        _configure_hf_proxy_defaults()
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
    import torch

    try:
        from nutmeg.uq.lora import load_lora_checkpoint_into_models
    except ImportError:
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
    for meta_key in ("campaign", "observable_mode"):
        if meta_key in lora_meta and meta_key not in out_meta:
            out_meta[meta_key] = str(lora_meta[meta_key])
    if "rate_knots_adapt" not in out_meta:
        rk_val = lora_meta.get("rate_knots_adapt", lora_meta.get("rate_knots"))
        if rk_val is not None:
            out_meta["rate_knots_adapt"] = int(rk_val)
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
    import torch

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
    if dev.type == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        raise RuntimeError("MPS device requested, but torch.backends.mps.is_available() is False.")
    build_dev = torch.device("cpu") if dev.type == "mps" else dev
    contract = resolve_validation_contract(dict(saved), registry)
    active_channels = sorted(registry["channels"].keys())
    ucat = build_unified_open_catalog()
    zmap = build_zmap_from_registry(registry, seed, build_dev)
    c = make_multichan_composition(
        ucat,
        zmap,
        channels=active_channels,
        device=build_dev,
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
        device=build_dev,
        fast_cfg=M2FastConfig.for_tier("off"),
        compile_k=False,
        k_backbone=contract["k_backbone"],
        slot_cap=contract["slot_cap"],
        qmax=contract["qmax"],
    )
    context = build_multichan_context(ucat, k_backbone=contract["k_backbone"]).to(build_dev)
    network = torch.nn.ModuleDict({"composition": c, "kinematics": k, "context": context, "zmap": zmap})
    load_multichan_network_state_dict(network, saved["model"], ckpt_contract=saved.get("contract"))

    weight_tag = "RAW"
    if saved.get("weights") == "ema" and "ema" not in saved:
        weight_tag = "EMA"
    elif not use_raw and "ema" in saved:
        ema = ParameterEMA(network, decay=float(saved["ema"].get("decay", 0.999)))
        ema.load_state_dict(saved["ema"], build_dev)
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

    from nutmeg.m2.fast_inference import enable_m2_multichan_fast_inference

    enable_m2_multichan_fast_inference(c, ucat, device=dev, k_model=k)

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
    import numpy as np
    import torch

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
    kp = beam64[:, 0] * p_tot64[:, 0] - (beam64[:, 1:] * p_tot64[:, 1:]).sum(dim=-1)
    kmag_t = (kp / w64).float()
    scal_t = torch.stack(
        (pf64[:, 0, 0].clamp_min(1e-6).log(), w64.clamp_min(1e-6).log()),
        dim=-1,
    ).float()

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


def sample_events(
    bundle: Mapping[str, Any],
    *,
    channel: str,
    n_events: int,
    energy_gev: float | None = None,
    energy_min: float = 0.2,
    energy_max: float = 5.0,
    world: str | None = None,
    world_spec: str | None = None,
    zprime: str | Path | Sequence[float] | np.ndarray | None = None,
    batch_size: int | Literal["auto"] = "auto",
    seed: int = 42,
) -> dict[str, Any]:
    """Draw ``n_events`` events from a loaded NUTMEG M2 model with exact conservation."""
    import torch

    from nutmeg.api import resolve_auto_batch_size

    resolved_bsz = resolve_auto_batch_size(batch_size, device=bundle["device"])
    with torch.inference_mode():
        return _sample_events_impl(
            bundle,
            channel=channel,
            n_events=n_events,
            energy_gev=energy_gev,
            energy_min=energy_min,
            energy_max=energy_max,
            world=world,
            world_spec=world_spec,
            zprime=zprime,
            batch_size=resolved_bsz,
            seed=seed,
        )


def _sample_events_impl(
    bundle: Mapping[str, Any],
    *,
    channel: str,
    n_events: int,
    energy_gev: float | None = None,
    energy_min: float = 0.2,
    energy_max: float = 5.0,
    world: str | None = None,
    world_spec: str | None = None,
    zprime: str | Path | Sequence[float] | np.ndarray | None = None,
    batch_size: int = 1024,
    seed: int = 42,
) -> dict[str, Any]:
    import numpy as np
    import torch

    from nutmeg.evaluation.m2_physics_validation import sample_multichan_chunk
    from nutmeg.m2.channels import CHANNELS, TARGET_INFO
    from nutmeg.m2.fast_inference import (
        DEFAULT_CPU_K_MAX_SLOTS,
        DEFAULT_K_MAX_SLOTS,
        configure_cpu_inference_threads,
    )

    if channel not in bundle["channels"]:
        raise ValueError(f"Channel {channel!r} not in model channels: {bundle['channels']}")

    zmap = bundle["zmap"]
    eff_world = world if world is not None else world_spec
    if eff_world is not None and zprime is not None:
        raise ValueError("Specify either world/world_spec or zprime, not both.")

    adapted_meta = bundle.get("adapted_meta")
    has_adapted_z = isinstance(adapted_meta, Mapping) and adapted_meta.get("z_cent") is not None
    world_is_default = eff_world is None and zprime is None

    z_cent_np: np.ndarray | None = None
    if zprime is not None:
        z_cent_np = _parse_zprime_spec(zprime, int(zmap.zdim))
        world_idx = -1
        world_meta: dict[str, Any] = {
            "name": "custom z'",
            "release": "",
            "tune": "zprime",
            "custom_zprime": True,
            "z_cent": z_cent_np.tolist(),
        }
    else:
        if eff_world is None:
            eff_world = "adapted" if has_adapted_z else "0"
        world_key = str(eff_world).strip().lower()
        if world_key == "adapted":
            if not has_adapted_z or adapted_meta is None:
                raise ValueError("world='adapted' requested, but loaded bundle has no adapted_meta['z_cent'].")
            z_cent_np = np.asarray(adapted_meta["z_cent"], dtype=np.float32).reshape(-1)
            if z_cent_np.size != int(zmap.zdim):
                raise ValueError(f"adapted_meta['z_cent'] has dim {z_cent_np.size}, expected {int(zmap.zdim)}")
            world_idx = -1
            arm = str(adapted_meta.get("arm") or adapted_meta.get("theory_recipe") or "default")
            world_meta = {
                "name": f"adapted ({arm})",
                "release": str(adapted_meta.get("campaign", "")),
                "tune": arm,
                "adapted": True,
                "z_cent": z_cent_np.tolist(),
            }
        elif world_key in {"centroid", "centroid-balanced", "centroid_balanced"}:
            world_idx = -1
            z_cent_np, world_meta = _compute_centroid_zprime(bundle["registry"], zmap, family_balanced=True)
        elif world_key in {"centroid-uniform", "centroid_uniform"}:
            world_idx = -1
            z_cent_np, world_meta = _compute_centroid_zprime(bundle["registry"], zmap, family_balanced=False)
        else:
            world_idx, world_meta = _resolve_world_index(bundle["registry"], str(eff_world))

    if z_cent_np is not None:
        z_active = z_cent_np
    else:
        with torch.no_grad():
            z_dev = next(zmap.parameters()).device
            z_active = (
                zmap.label_z(torch.tensor([world_idx], dtype=torch.long, device=z_dev))
                .detach()
                .cpu()
                .numpy()[0]
                .astype(np.float32)
            )
    z_norm = float(np.linalg.norm(z_active))

    proj_pdg, tgt_pdg = CHANNELS[channel]
    tgt_spec = TARGET_INFO[tgt_pdg]
    m_tgt = float(tgt_spec.mass)
    dev = bundle["device"]
    if dev.type in ("cpu", "mps"):
        configure_cpu_inference_threads()
    sample_dev = torch.device("cpu") if dev.type == "mps" else dev
    k_max_slots = DEFAULT_K_MAX_SLOTS if dev.type == "cuda" else DEFAULT_CPU_K_MAX_SLOTS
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
    all_final_var: list[np.ndarray] = []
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
            sample_dev,
            seed=int(seed) + start,
            k_max_slots=k_max_slots,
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
            if "variable" in res:
                all_final_var.append(res["variable"].numpy())
            else:
                all_final_var.append(np.zeros_like(all_final_mask[-1], dtype=bool))
            lc = res["lab_closure"].numpy()
            if lc.size > 0 and np.any(np.isfinite(lc)):
                max_dp_lab = max(max_dp_lab, float(np.nanmax(lc)))

    if n_valid == 0:
        return {
            "channel": channel,
            "world_index": world_idx,
            "world": world_meta,
            "world_is_default": world_is_default,
            "zprime": z_active,
            "zprime_norm": z_norm,
            "n_events": int(n_events),
            "n_valid": 0,
            "valid_frac": 0.0,
            "max_dp_lab_gev": 0.0,
            "initial_pdg": np.empty((0, 2), dtype=np.int64),
            "initial_p4": np.empty((0, 2, 4), dtype=np.float64),
            "final_pdg": np.empty((0, 1), dtype=np.int64),
            "final_p4": np.empty((0, 1, 4), dtype=np.float64),
            "final_mask": np.empty((0, 1), dtype=bool),
            "final_variable": np.empty((0, 1), dtype=bool),
            "p4_residual": np.empty((0, 4), dtype=np.float64),
        }

    m_max = max(arr.shape[1] for arr in all_final_p4)

    def _pad_slots(arr: np.ndarray) -> np.ndarray:
        if arr.shape[1] == m_max:
            return arr
        pad_width = [(0, 0), (0, m_max - arr.shape[1])] + [(0, 0)] * (arr.ndim - 2)
        return np.pad(arr, pad_width, mode="constant", constant_values=0)

    init_pdg_out = np.concatenate(all_init_pdg, axis=0)
    init_p4_out = np.concatenate(all_init_p4, axis=0)
    final_pdg_out = np.concatenate([_pad_slots(x) for x in all_final_pdg], axis=0)
    final_p4_out = np.concatenate([_pad_slots(x) for x in all_final_p4], axis=0)
    final_mask_out = np.concatenate([_pad_slots(x) for x in all_final_mask], axis=0)
    final_var_out = np.concatenate([_pad_slots(x) for x in all_final_var], axis=0)
    p4_residual_out = (final_p4_out * final_mask_out[..., None]).sum(axis=1) - init_p4_out.sum(axis=1)

    return {
        "channel": channel,
        "world_index": world_idx,
        "world": world_meta,
        "world_is_default": world_is_default,
        "zprime": z_active,
        "zprime_norm": z_norm,
        "n_events": int(n_events),
        "n_valid": n_valid,
        "valid_frac": float(n_valid) / max(int(n_events), 1),
        "max_dp_lab_gev": max_dp_lab,
        "initial_pdg": init_pdg_out,
        "initial_p4": init_p4_out,
        "final_pdg": final_pdg_out,
        "final_p4": final_p4_out,
        "final_mask": final_mask_out,
        "final_variable": final_var_out,
        "p4_residual": p4_residual_out,
    }


def sampled_events_to_h5_arrays(res: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Convert ``sample_events()`` output into NUTMEG H5 arrays with separated remnant datasets."""
    import numpy as np

    from nutmeg.data.h5_writer import tensor_table_to_h5_arrays
    from nutmeg.data.nuclear_pdg import ion_pdg_code_to_AZ
    from nutmeg.data.remnant import DEFAULT_NUCLEAR_MASSES, ground_state_nuclear_mass

    initial_pdg = np.asarray(res["initial_pdg"], dtype=np.int64)
    initial_p4 = np.asarray(res["initial_p4"], dtype=np.float64)
    final_pdg = np.asarray(res["final_pdg"], dtype=np.int64)
    final_p4 = np.asarray(res["final_p4"], dtype=np.float64)
    final_mask = np.asarray(res["final_mask"], dtype=np.bool_)
    final_var = (
        np.asarray(res["final_variable"], dtype=np.bool_)
        if "final_variable" in res
        else np.ones_like(final_mask, dtype=np.bool_)
    )

    n = int(initial_pdg.shape[0])
    m = int(final_pdg.shape[1]) if final_pdg.ndim == 2 else 0
    is_ion = np.abs(final_pdg) >= 1_000_000_000
    var_ion_mask = final_mask & final_var & is_ion
    any_ion_mask = final_mask & is_ion

    ord_pdg_list: list[np.ndarray] = []
    ord_p4_list: list[np.ndarray] = []
    ord_mask_list: list[np.ndarray] = []
    rem_present = np.zeros(n, dtype=np.bool_)
    rem_a = np.zeros(n, dtype=np.int64)
    rem_z = np.zeros(n, dtype=np.int64)
    rem_n = np.zeros(n, dtype=np.int64)
    rem_gmass = np.zeros(n, dtype=np.float32)
    rem_p4 = np.zeros((n, 4), dtype=np.float32)
    rem_p3 = np.zeros((n, 3), dtype=np.float32)
    rem_exc = np.zeros(n, dtype=np.float32)
    rem_valid_az = np.ones(n, dtype=np.bool_)
    rem_valid_closure = np.ones(n, dtype=np.bool_)
    rem_mass_approx = np.zeros(n, dtype=np.bool_)

    max_ord = 1
    for i in range(n):
        row_mask = final_mask[i].copy()
        is_nuclear_tgt = initial_pdg.shape[1] >= 2 and abs(int(initial_pdg[i, 1])) >= 1_000_000_000
        r_idx: int | None = None
        if is_nuclear_tgt:
            var_ions = np.flatnonzero(var_ion_mask[i])
            if var_ions.size > 0:
                r_idx = int(var_ions[-1])
            else:
                all_ions = np.flatnonzero(any_ion_mask[i])
                if all_ions.size > 0:
                    best_key = (-1, -1)
                    for idx_cand in all_ions.tolist():
                        az_cand = ion_pdg_code_to_AZ(int(final_pdg[i, idx_cand]))
                        if az_cand is None:
                            continue
                        key = (int(az_cand[0]), int(idx_cand))
                        if key > best_key:
                            best_key = key
                            r_idx = int(idx_cand)

        if r_idx is not None:
            r_pdg = int(final_pdg[i, r_idx])
            az = ion_pdg_code_to_AZ(r_pdg)
            if az is not None:
                A, Z = az
                rem_present[i] = True
                rem_a[i] = int(A)
                rem_z[i] = int(Z)
                rem_n[i] = int(A - Z)
                rp4_64 = final_p4[i, r_idx]
                rem_p4[i] = rp4_64.astype(np.float32)
                rem_p3[i] = rp4_64[1:4].astype(np.float32)
                try:
                    g_mass = ground_state_nuclear_mass(A, Z, DEFAULT_NUCLEAR_MASSES, allow_approximation=False)
                except KeyError:
                    g_mass = ground_state_nuclear_mass(A, Z, DEFAULT_NUCLEAR_MASSES, allow_approximation=True)
                    rem_mass_approx[i] = True
                rem_gmass[i] = np.float32(g_mass)
                m2 = float(rp4_64[0] ** 2 - np.dot(rp4_64[1:4], rp4_64[1:4]))
                rem_valid_az[i] = bool(A > 0 and 0 <= Z <= A)
                rem_valid_closure[i] = bool(m2 >= -1e-5 and float(rp4_64[0]) >= -1e-5)
                rem_exc[i] = np.float32(np.sqrt(max(m2, 0.0)) - g_mass)
                row_mask[r_idx] = False

        keep_idx = np.flatnonzero(row_mask)
        max_ord = max(max_ord, int(keep_idx.size))
        ord_pdg_list.append(final_pdg[i, keep_idx])
        ord_p4_list.append(final_p4[i, keep_idx])
        ord_mask_list.append(np.ones(keep_idx.size, dtype=np.bool_))

    ord_pdg = np.zeros((n, max_ord), dtype=np.int64)
    ord_p4 = np.zeros((n, max_ord, 4), dtype=np.float32)
    ord_mask = np.zeros((n, max_ord), dtype=np.bool_)
    for i in range(n):
        cnt = int(ord_pdg_list[i].size)
        if cnt > 0:
            ord_pdg[i, :cnt] = ord_pdg_list[i]
            ord_p4[i, :cnt] = ord_p4_list[i].astype(np.float32)
            ord_mask[i, :cnt] = True

    if "p4_residual" in res:
        p4_res = np.asarray(res["p4_residual"], dtype=np.float32)
    elif n > 0 and m > 0:
        p4_res = ((final_p4 * final_mask[..., None]).sum(axis=1) - initial_p4.sum(axis=1)).astype(np.float32)
    else:
        p4_res = np.zeros((n, 4), dtype=np.float32)

    init_mask = np.ones_like(initial_pdg, dtype=np.bool_)
    return tensor_table_to_h5_arrays(
        {
            "final_pdg": ord_pdg,
            "final_mask": ord_mask,
            "final_p4": ord_p4,
            "remnant_present": rem_present,
            "remnant_A": rem_a,
            "remnant_Z": rem_z,
            "remnant_N": rem_n,
            "remnant_ground_mass": rem_gmass,
            "remnant_p3": rem_p3,
            "remnant_p4": rem_p4,
            "remnant_excitation": rem_exc,
            "remnant_valid_AZ": rem_valid_az,
            "remnant_valid_closure": rem_valid_closure,
            "remnant_mass_approximated": rem_mass_approx,
            "p4_residual": p4_res,
        },
        initial_pdg=initial_pdg,
        initial_p4=initial_p4.astype(np.float32),
        initial_mask=init_mask,
    )


def build_sample_parser(prog: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Sample neutrino-nucleus events from a local or Hugging Face NUTMEG M2 checkpoint.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            f"  {prog} --list-channels\n"
            f"  {prog} --model NUTMEG-Generator/nutmeg-m2-50gev --list-worlds\n"
            f"  {prog} --model NUTMEG-Generator/nutmeg-m2-50gev --channel nu14_Ar40 --events 1000 --out events.h5\n"
            f"  {prog} --model ./checkpoints/model.pt --world centroid --energy 1.5 --events 5000 --out out.npz"
        ),
    )

    model_group = parser.add_argument_group("Model & World Selection")
    model_group.add_argument(
        "--model",
        "--checkpoint",
        dest="model",
        default=None,
        help="Local checkpoint .pt file, model directory, or Hugging Face repo ID (e.g. NUTMEG-Generator/nutmeg-m2-50gev).",
    )
    model_group.add_argument("--worlds", default=None, help="Path to worlds.json (optional if colocated or embedded).")
    model_group.add_argument(
        "--world",
        default=None,
        help=(
            "Generator world index, name/tune substring, 'adapted', 'centroid', or 'centroid-uniform' "
            "(default: 'adapted' when adapted_meta exists, else '0' standard reference tune)."
        ),
    )
    model_group.add_argument(
        "--zprime",
        default=None,
        help="Explicit latent z' vector (comma-separated floats, JSON list, or path to .npy/.npz/.json).",
    )
    model_group.add_argument(
        "--list-worlds",
        action="store_true",
        help="List unique generator worlds and special selectors for the model and exit.",
    )
    model_group.add_argument(
        "--list-channels",
        action="store_true",
        help="List the 18 supported neutrino-nucleus channels and exit.",
    )
    model_group.add_argument("--revision", default=None, help="Optional Hugging Face Hub git revision.")
    model_group.add_argument(
        "--filename",
        default=None,
        help="Optional checkpoint filename inside a model directory or Hugging Face repo (e.g. model_r10_bma_full.pt).",
    )
    model_group.add_argument(
        "--lora-adapter",
        default=None,
        help="Optional LoRA adapter checkpoint (.pt) to merge onto the loaded model.",
    )

    sampling_group = parser.add_argument_group("Kinematics & Sampling")
    sampling_group.add_argument("--channel", default="nu14_Ar40", help="Interaction channel (default: nu14_Ar40).")
    sampling_group.add_argument(
        "--events",
        "--n-events",
        "-n",
        dest="events",
        type=int,
        default=1000,
        help="Number of events to sample (default: 1000).",
    )
    sampling_group.add_argument("--energy", type=float, default=None, help="Fixed incoming neutrino energy in GeV.")
    sampling_group.add_argument(
        "--energy-min",
        "--e-min",
        "--e-lo",
        dest="energy_min",
        type=float,
        default=0.2,
        help="Min uniform energy in GeV if --energy is omitted (default: 0.2).",
    )
    sampling_group.add_argument(
        "--energy-max",
        "--e-max",
        "--e-hi",
        dest="energy_max",
        type=float,
        default=5.0,
        help="Max uniform energy in GeV if --energy is omitted (default: 5.0).",
    )
    sampling_group.add_argument(
        "--batch-size",
        "--chunk",
        dest="batch_size",
        type=_parse_batch_size_arg,
        default="auto",
        help="Sampling batch size: 'auto' (32768 on >=38 GiB CUDA, 16384 on CUDA, 1024 on CPU/MPS) or integer.",
    )
    sampling_group.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")

    runtime_group = parser.add_argument_group("Output & Runtime")
    runtime_group.add_argument("--out", "-o", "--output", dest="out", default=None, help="Output path (.npz or .h5).")
    runtime_group.add_argument(
        "--device",
        default="auto",
        help="Compute device: auto, cpu, mps, cuda, or cuda:<idx> (default: auto).",
    )
    runtime_group.add_argument("--use-raw", action="store_true", help="Use raw weights instead of EMA weights.")
    return parser


def sample_main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for ``nutmeg sample`` / ``nutmeg-sample``."""
    clean_argv, prog, early_rc = prepare_subcommand_cli(argv, "sample")
    if early_rc is not None:
        return early_rc

    parser = build_sample_parser(prog)
    args = parser.parse_args(clean_argv)

    if args.list_channels:
        print(format_channels_table())
        return 0

    if not args.model:
        parser.error("--model is required (unless --list-channels is passed)")

    if args.world is not None and args.zprime is not None:
        parser.error("--world and --zprime cannot be used together.")

    try:
        device = _validate_sample_device(args.device)
    except ValueError as exc:
        parser.error(str(exc))

    if args.channel not in _KNOWN_CHANNEL_NAMES:
        matches = difflib.get_close_matches(args.channel, _KNOWN_CHANNEL_NAMES, n=3, cutoff=0.4)
        hint = f" Did you mean: {', '.join(matches)}?" if matches else ""
        parser.error(
            f"Unknown channel {args.channel!r}.{hint} Run `{prog} --list-channels` to see all {len(_KNOWN_CHANNEL_NAMES)} supported channels."
        )

    if args.events <= 0:
        parser.error("--events must be a positive integer.")
    if args.batch_size != "auto" and int(args.batch_size) <= 0:
        parser.error("--batch-size must be 'auto' or a positive integer.")
    if args.energy is not None:
        if not math.isfinite(args.energy) or args.energy <= 0:
            parser.error("--energy must be a finite positive number (GeV).")
    else:
        if (
            not math.isfinite(args.energy_min)
            or not math.isfinite(args.energy_max)
            or args.energy_min <= 0
            or args.energy_min >= args.energy_max
        ):
            parser.error("--energy-min and --energy-max must satisfy 0 < energy-min < energy-max.")
    if args.out is not None and Path(args.out).suffix.lower() not in {".h5", ".npz"}:
        parser.error("--out must have a .h5 or .npz extension.")

    if args.list_worlds:
        try:
            ckpt_path, registry, adapted_meta = _load_worlds_and_meta(
                args.model,
                worlds_path=args.worlds,
                revision=args.revision,
                filename=args.filename,
                lora_adapter=args.lora_adapter,
            )
        except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
            return print_cli_error(prog, exc)
        print(format_worlds_table(registry, adapted_meta=adapted_meta, checkpoint=str(ckpt_path)))
        return 0

    try:
        t_load0 = time.perf_counter()
        bundle = load_m2_generator(
            args.model,
            worlds_path=args.worlds,
            device=device,
            use_raw=args.use_raw,
            seed=args.seed,
            revision=args.revision,
            filename=args.filename,
            lora_adapter=args.lora_adapter,
        )
        t_load = time.perf_counter() - t_load0
        t_sample0 = time.perf_counter()
        res = sample_events(
            bundle,
            channel=args.channel,
            n_events=args.events,
            energy_gev=args.energy,
            energy_min=args.energy_min,
            energy_max=args.energy_max,
            world=args.world,
            zprime=args.zprime,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        t_sample = time.perf_counter() - t_sample0
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        return print_cli_error(prog, exc)

    w = res["world"]
    is_default = bool(res.get("world_is_default", False))
    if w.get("adapted"):
        w_label = str(w.get("name"))
        w_tag = "default adapted z'" if is_default else "adapted z'"
    elif w.get("centroid"):
        w_label = f"{w.get('name')} ({w.get('release')})"
        w_tag = "centroid"
    elif w.get("custom_zprime"):
        w_label = "custom z'"
        w_tag = "custom z'"
    else:
        w_label = f"{w.get('name')}/{w.get('release')}/{w.get('tune')}"
        w_tag = "default reference tune" if is_default else "explicit"
    z_norm = res.get("zprime_norm")
    z_info = f", ||z'|| = {float(z_norm):.3f}" if z_norm is not None else ""
    print(f"Model      : {bundle['checkpoint']} (step={bundle['step']}, {bundle['weight_tag']})")
    print(f"Channel    : {res['channel']}")
    print(f"World      : {res['world_index']} ({w_label}) [{w_tag}{z_info}]")
    if is_default and not w.get("adapted"):
        print("Note       : Using default reference tune; pass --list-worlds, --world <tune|centroid>, or --zprime <vec> to change.")
    print(
        f"Timing     : load {t_load:.2f}s | sample {t_sample:.2f}s "
        f"({res['n_events']/max(t_sample, 1e-6):.1f} ev/s)"
    )
    print(
        f"Valid      : {res['n_valid']}/{res['n_events']} ({100.0*res['valid_frac']:.2f}%) | "
        f"max|ΔP_lab| = {res['max_dp_lab_gev']:.3e} GeV"
    )

    if args.out:
        import numpy as np

        out_p = Path(args.out)
        try:
            out_p.parent.mkdir(parents=True, exist_ok=True)
            if out_p.suffix.lower() == ".h5":
                from nutmeg.data.h5_writer import write_generated_h5_shard

                h5_arr = sampled_events_to_h5_arrays(res)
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
        except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
            return print_cli_error(prog, exc)
        print(f"Saved      : {out_p}")
    return 0
