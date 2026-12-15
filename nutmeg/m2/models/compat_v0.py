"""Legacy v0.0 -> v0.1 checkpoint compatibility, slot-cap upcasting, and canonical loader.

Transparently loads all v0.0 multi-channel M2 checkpoints (including checkpoints with
12 dead O65B keys, 3x ZMap triplication, (64, 0) zero-element dial weights, missing
rate_head, or lower slot_cap) into lean v0.1 ``ModuleDict({composition, kinematics,
context, zmap})`` networks with ``strict=True``.
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn

from ..channels import (
    CHANNELS,
    DEFAULT_E_HI,
    DEFAULT_E_LO,
    MAX_ALLOWED_E_HI,
    build_unified_open_catalog,
    resolve_energy_support,
)
from ..geometry.masks import (
    DEFAULT_SLOT_CAP,
    lmax76_for_slot_cap,
    resolve_slot_cap,
    validate_slot_cap,
)
from ..qmax import DEFAULT_QMAX, resolve_qmax, verify_k_model_qmax
from .composition_c76 import make_multichan_composition
from .kinematics_k91 import DEAD_O65B_KEYS, K_BACKBONE_SPECS, KinematicsGeneratorK91
from .rate_head import RateHeadM2, project_rate_head_knots_state_dict
from .zmap import ZMap

_SLOT_CAP_ROW_SUFFIXES: tuple[str, ...] = (
    "pos.weight",
    "step.weight",
    "encoder.rank.weight",
)


def _is_slot_cap_row_key(key: str) -> bool:
    return any(key == suf or key.endswith("." + suf) for suf in _SLOT_CAP_ROW_SUFFIXES)


def upcast_slot_cap_state_dict(
    src_sd: Mapping[str, torch.Tensor],
    dst_sd: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Zero-pad lower-capacity ``pos``/``step``/``encoder.rank`` rows into higher ``slot_cap``."""
    out = dict(src_sd)
    for key, dst_t in dst_sd.items():
        if key not in out or not _is_slot_cap_row_key(key):
            continue
        src_t = out[key]
        if not (torch.is_tensor(src_t) and torch.is_tensor(dst_t)):
            continue
        if src_t.ndim != 2 or dst_t.ndim != 2 or src_t.shape[1] != dst_t.shape[1]:
            continue
        src_rows, dst_rows = int(src_t.shape[0]), int(dst_t.shape[0])
        if src_rows == dst_rows:
            continue
        if src_rows > dst_rows:
            raise ValueError(
                f"Cannot downcast slot-capacity table {key!r}: source has {src_rows} rows, "
                f"target model has only {dst_rows} rows."
            )
        padded = torch.zeros((dst_rows, dst_t.shape[1]), dtype=src_t.dtype, device=src_t.device)
        padded[:src_rows].copy_(src_t)
        out[key] = padded
    return out


def upcast_ema_state_dict(
    ema_sd: Mapping[str, Any],
    dst_sd: Mapping[str, torch.Tensor],
) -> dict[str, Any]:
    """Upcast EMA shadow tensors (supports both wrapped ``{'shadow': ...}`` and bare shadow dicts)."""
    if isinstance(ema_sd.get("shadow"), Mapping):
        out = dict(ema_sd)
        out["shadow"] = upcast_slot_cap_state_dict(ema_sd["shadow"], dst_sd)
        return out
    return upcast_slot_cap_state_dict(ema_sd, dst_sd)


def extend_c_capacity(c_model: nn.Module, slot_cap: int) -> None:
    """Zero-pad ``c_model.pos`` and refresh ``causal`` buffer for elevated ``slot_cap``."""
    cap = validate_slot_cap(slot_cap)
    new_lmax76 = lmax76_for_slot_cap(cap)
    old_pos = c_model.pos
    if old_pos.num_embeddings < new_lmax76:
        new_pos = nn.Embedding(new_lmax76, old_pos.embedding_dim, device=old_pos.weight.device, dtype=old_pos.weight.dtype)
        with torch.no_grad():
            new_pos.weight.zero_()
            new_pos.weight[: old_pos.num_embeddings].copy_(old_pos.weight)
        c_model.pos = new_pos
    c_model.register_buffer(
        "causal",
        torch.triu(torch.full((new_lmax76, new_lmax76), float("-inf"), device=c_model.pos.weight.device), 1),
        persistent=False,
    )
    c_model.slot_cap = cap
    c_model.s_max = cap - 1
    c_model.lmax76 = new_lmax76


def _zero_pad_embedding(emb: nn.Embedding, new_rows: int) -> nn.Embedding:
    old_rows, dim = int(emb.num_embeddings), int(emb.embedding_dim)
    if new_rows <= old_rows:
        return emb
    padded = torch.zeros((new_rows, dim), device=emb.weight.device, dtype=emb.weight.dtype)
    with torch.no_grad():
        padded[:old_rows].copy_(emb.weight)
    padded.requires_grad_(bool(emb.weight.requires_grad))
    return nn.Embedding(
        new_rows,
        dim,
        padding_idx=emb.padding_idx,
        max_norm=emb.max_norm,
        norm_type=emb.norm_type,
        scale_grad_by_freq=emb.scale_grad_by_freq,
        sparse=emb.sparse,
        _weight=padded,
    )


def extend_k_capacity(k_model: nn.Module, slot_cap: int) -> None:
    """Zero-pad ``k_model.step`` and ``k_model.encoder.rank`` for elevated ``slot_cap``."""
    cap = validate_slot_cap(slot_cap)
    if hasattr(k_model, "_extend_capacity"):
        k_model._extend_capacity(cap)
    else:
        if hasattr(k_model, "step") and isinstance(k_model.step, nn.Embedding):
            k_model.step = _zero_pad_embedding(k_model.step, cap)
        enc = getattr(k_model, "encoder", None)
        if enc is not None and hasattr(enc, "rank") and isinstance(enc.rank, nn.Embedding):
            enc.rank = _zero_pad_embedding(enc.rank, cap)
    k_model.slot_cap = cap


def filter_v0_state_dict(
    state_dict: Mapping[str, torch.Tensor],
    *,
    strip_dead_o65b: bool = True,
    dedup_zmap: bool = True,
    strip_empty_dial: bool = True,
) -> dict[str, torch.Tensor]:
    """Normalize a legacy v0.0 or lean v0.1 ``state_dict`` (network, C, K, or ZMap)."""
    sd = dict(state_dict)
    has_net_prefix = any(k.startswith(("composition.", "kinematics.", "zmap.", "context.")) for k in sd)

    if dedup_zmap and has_net_prefix:
        has_top_zmap = any(k.startswith("zmap.") for k in sd)
        if not has_top_zmap:
            for src_pref in ("kinematics.zp_map.", "composition.label_map."):
                src_keys = [k for k in sd if k.startswith(src_pref)]
                if src_keys:
                    for k in src_keys:
                        sd["zmap." + k[len(src_pref) :]] = sd[k]
                    break
        for dup_pref in ("kinematics.zp_map.", "composition.label_map."):
            for k in [k for k in sd if k.startswith(dup_pref)]:
                sd.pop(k, None)
    elif dedup_zmap:
        for dup_pref in ("zp_map.", "label_map."):
            for k in [k for k in sd if k.startswith(dup_pref)]:
                sd.pop(k, None)

    if strip_dead_o65b:
        for dk in DEAD_O65B_KEYS:
            sd.pop(dk, None)
            sd.pop("kinematics." + dk, None)

    if strip_empty_dial:
        for d_pref in ("zmap.dial.", "dial."):
            w0 = sd.get(d_pref + "0.weight")
            if torch.is_tensor(w0) and w0.numel() == 0:
                for k in [k for k in sd if k.startswith(d_pref)]:
                    sd.pop(k, None)
    return sd


def filter_v0_ema_state(
    ema_state: Mapping[str, Any] | None,
    dst_sd: Mapping[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Filter legacy dead O65B / duplicate ZMap / empty dial keys out of an EMA dict (wrapped or bare)."""
    if not ema_state:
        return {}
    if isinstance(ema_state.get("shadow"), Mapping):
        out = dict(ema_state)
        clean_sh = filter_v0_state_dict(ema_state["shadow"])
        if dst_sd is not None:
            clean_sh = upcast_slot_cap_state_dict(clean_sh, dst_sd)
            clean_sh = {k: v for k, v in clean_sh.items() if k in dst_sd or "rate_head." in k}
        out["shadow"] = clean_sh
        return out
    clean = filter_v0_state_dict(ema_state)
    if dst_sd is not None:
        clean = upcast_slot_cap_state_dict(clean, dst_sd)
        clean = {k: v for k, v in clean.items() if k in dst_sd or "rate_head." in k}
    return clean


def load_multichan_c_state_dict(
    c_model: nn.Module,
    state_dict: Mapping[str, torch.Tensor],
    *,
    allow_rate_knots_projection: bool = False,
    allow_rate_head_upgrade: bool = False,
    src_rate_e_lo: float | None = None,
    src_rate_e_hi: float | None = None,
    allow_slot_cap_upcast: bool = True,
):
    """Load ``CompositionGeneratorC76`` strictly (v0.0 & v0.1 compatible)."""
    sd = filter_v0_state_dict(state_dict, strip_dead_o65b=False, dedup_zmap=True, strip_empty_dial=True)
    cur_sd = c_model.state_dict()
    if allow_slot_cap_upcast:
        sd = upcast_slot_cap_state_dict(sd, cur_sd)
    expected = set(cur_sd.keys())
    rh_keys = {k for k in expected if k.startswith("rate_head.")}
    if allow_rate_head_upgrade and rh_keys:
        sd_rh_keys = {k for k in sd.keys() if k.startswith("rate_head.")}
        mismatch = (sd_rh_keys != rh_keys) or any(
            tuple(sd[k].shape) != tuple(cur_sd[k].shape) for k in rh_keys if k in sd
        )
        if mismatch:
            for k in list(sd_rh_keys):
                sd.pop(k, None)

    provided = set(sd.keys())
    unexpected = sorted(provided - expected)
    missing = sorted(expected - provided)
    missing_non_rate = [k for k in missing if k not in rh_keys]

    if unexpected or missing_non_rate:
        parts = []
        if missing_non_rate:
            parts.append(f"Missing key(s) in state_dict: {missing_non_rate}.")
        if unexpected:
            parts.append(f"Unexpected key(s) in state_dict: {unexpected}.")
        raise RuntimeError("Error(s) in loading state_dict for CompositionGeneratorC76:\n\t" + "\n\t".join(parts))

    missing_rate = [k for k in missing if k in rh_keys]
    if missing_rate:
        if len(missing_rate) != len(rh_keys):
            raise RuntimeError(
                "Error(s) in loading state_dict for CompositionGeneratorC76:\n\t"
                f"Partially missing rate_head key(s) in state_dict: {missing_rate}."
            )
        rate_mod = getattr(c_model, "rate_head", None)
        if rate_mod is not None and hasattr(rate_mod, "reset_zero_offset_init"):
            rate_mod.reset_zero_offset_init()
        cur_sd = c_model.state_dict()
        for k in rh_keys:
            sd[k] = cur_sd[k].detach().clone()
        c_model.load_state_dict(sd, strict=True)
        return nn.modules.module._IncompatibleKeys(missing_keys=missing_rate, unexpected_keys=[])

    if allow_rate_knots_projection:
        rate_mod = getattr(c_model, "rate_head", None)
        if isinstance(rate_mod, RateHeadM2) and rate_mod.rate_mode == "s_head_residual":
            sd = project_rate_head_knots_state_dict(
                sd, rate_mod, prefix="rate_head.", src_e_lo=src_rate_e_lo, src_e_hi=src_rate_e_hi
            )
    return c_model.load_state_dict(sd, strict=True)


def load_multichan_network_state_dict(
    network: nn.ModuleDict,
    state_dict: Mapping[str, torch.Tensor],
    *,
    allow_slot_cap_upcast: bool = True,
    allow_rate_head_upgrade: bool = False,
    allow_rate_knots_projection: bool = False,
    src_rate_e_lo: float | None = None,
    src_rate_e_hi: float | None = None,
    ckpt_contract: Mapping[str, Any] | None = None,
):
    """Load top-level ``ModuleDict({composition, kinematics, context, zmap})`` strictly."""
    if ckpt_contract is not None and "kinematics" in network:
        verify_k_model_qmax(network["kinematics"], resolve_qmax(ckpt_contract))
    sd = filter_v0_state_dict(state_dict, strip_dead_o65b=True, dedup_zmap=True, strip_empty_dial=True)
    cur_sd = network.state_dict()
    if allow_slot_cap_upcast:
        sd = upcast_slot_cap_state_dict(sd, cur_sd)
    expected = set(cur_sd.keys())
    rh_keys = {k for k in expected if k.startswith("composition.rate_head.")}
    if allow_rate_head_upgrade and rh_keys:
        sd_rh_keys = {k for k in sd.keys() if k.startswith("composition.rate_head.")}
        mismatch = (sd_rh_keys != rh_keys) or any(
            tuple(sd[k].shape) != tuple(cur_sd[k].shape) for k in rh_keys if k in sd
        )
        if mismatch:
            for k in list(sd_rh_keys):
                sd.pop(k, None)

    provided = set(sd.keys())
    unexpected = sorted(provided - expected)
    missing = sorted(expected - provided)
    missing_non_rate = [k for k in missing if k not in rh_keys]
    if unexpected or missing_non_rate:
        parts = []
        if missing_non_rate:
            parts.append(f"Missing key(s) in state_dict: {missing_non_rate}.")
        if unexpected:
            parts.append(f"Unexpected key(s) in state_dict: {unexpected}.")
        raise RuntimeError("Error(s) in loading state_dict for ModuleDict:\n\t" + "\n\t".join(parts))

    missing_rate = [k for k in missing if k in rh_keys]
    if missing_rate:
        if len(missing_rate) != len(rh_keys):
            raise RuntimeError(
                "Error(s) in loading state_dict for ModuleDict:\n\t"
                f"Partially missing composition.rate_head key(s): {missing_rate}."
            )
        comp = network["composition"]
        if getattr(comp, "rate_head", None) is not None:
            comp.rate_head.reset_zero_offset_init()
        cur_sd = network.state_dict()
        for k in rh_keys:
            sd[k] = cur_sd[k].detach().clone()
        network.load_state_dict(sd, strict=True)
        return nn.modules.module._IncompatibleKeys(missing_keys=missing_rate, unexpected_keys=[])

    if allow_rate_knots_projection and "composition" in network:
        rate_mod = getattr(network["composition"], "rate_head", None)
        if isinstance(rate_mod, RateHeadM2) and rate_mod.rate_mode == "s_head_residual":
            sd = project_rate_head_knots_state_dict(
                sd, rate_mod, prefix="composition.rate_head.", src_e_lo=src_rate_e_lo, src_e_hi=src_rate_e_hi
            )
    return network.load_state_dict(sd, strict=True)


def _infer_zmap_from_checkpoint(
    ckpt: Mapping[str, Any],
    sd_clean: Mapping[str, torch.Tensor],
    worlds_path: str | Path | None = None,
) -> tuple[ZMap, list[dict[str, Any]], dict[str, Any]]:
    registry: dict[str, Any] = {}
    if worlds_path is not None:
        registry = json.loads(Path(worlds_path).read_text(encoding="utf-8"))
    elif isinstance(ckpt.get("registry"), Mapping):
        registry = dict(ckpt["registry"])
    elif isinstance(ckpt.get("worlds_registry"), Mapping):
        registry = dict(ckpt["worlds_registry"])

    wp = sd_clean["zmap.world_parts"].long()
    n_name, zdim = int(sd_clean["zmap.e_name.weight"].shape[0]), int(sd_clean["zmap.e_name.weight"].shape[1])
    n_rel = int(sd_clean["zmap.e_release.weight"].shape[0])
    n_tune = int(sd_clean["zmap.e_tune.weight"].shape[0])
    w0_dial = sd_clean.get("zmap.dial.0.weight")
    ndial = int(w0_dial.shape[1]) if (torch.is_tensor(w0_dial) and w0_dial.ndim == 2 and w0_dial.numel() > 0) else 0
    dial_hid = int(w0_dial.shape[0]) if (torch.is_tensor(w0_dial) and w0_dial.ndim == 2 and w0_dial.numel() > 0) else 64

    worlds_list: list[dict[str, Any]] = list(registry.get("worlds", [])) if registry else []
    if not worlds_list and isinstance(ckpt.get("worlds"), list):
        worlds_list = list(ckpt["worlds"])

    vocab = ckpt.get("zmap_vocab") if isinstance(ckpt.get("zmap_vocab"), Mapping) else None
    if vocab is not None and len(vocab.get("name", [])) == n_name and len(vocab.get("release", [])) == n_rel and len(vocab.get("tune", [])) == n_tune:
        names = list(vocab["name"])
        releases = list(vocab["release"])
        tunes = list(vocab["tune"])
    else:
        names = [f"name_{i}" for i in range(n_name)]
        releases = [f"release_{i}" for i in range(n_rel)]
        tunes = [f"tune_{i}" for i in range(n_tune)]
        for wi, w in enumerate(worlds_list):
            if wi < wp.shape[0]:
                ni, ri, ti = int(wp[wi, 0]), int(wp[wi, 1]), int(wp[wi, 2])
                if w.get("name") and ni < n_name:
                    names[ni] = str(w["name"])
                if w.get("release") is not None and ri < n_rel:
                    releases[ri] = str(w["release"])
                if w.get("tune") and ti < n_tune:
                    tunes[ti] = str(w["tune"])

    zmap = ZMap(names, releases, tunes, wp, ndial=ndial, zdim=zdim, dial_hidden=dial_hid)
    return zmap, worlds_list, registry


def _resolve_device(device: str | torch.device) -> torch.device:
    if isinstance(device, torch.device):
        return device
    s = str(device).strip().lower()
    if s == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)


def load_m2_checkpoint(
    path: str | Path,
    *,
    weights: str = "ema",
    device: str | torch.device = "auto",
    worlds_path: str | Path | None = None,
    seed: int = 1,
    compile_fast: bool = False,
    channels: tuple[str, ...] | list[str] | None = None,
    joint_support: bool = True,
) -> SimpleNamespace:
    """Canonical loader for any v0.0 or v0.1 M2 checkpoint (EMA weights by default).

    Automatically handles:
      - Legacy v0.0 checkpoints (12 dead O65B keys, 3x ZMap duplication, (64, 0) empty dial)
      - Lean v0.1 checkpoints
      - Official HF ``nutmeg-m2-50gev`` (``slot_cap=120, qmax=60, rate_knots=16``) and
        ``nutmeg-m2-microboone-tune`` checkpoints
      - Both ``raw`` and ``ema`` weight selection (default: ``weights="ema"``)
      - CPU, CUDA, and Apple Silicon hybrid MPS devices (keeps FP64 tables on CPU for MPS)
    """
    if weights not in ("ema", "raw"):
        raise ValueError(f"weights must be 'ema' or 'raw', got {weights!r}")
    req_dev = _resolve_device(device)
    build_dev = torch.device("cpu") if req_dev.type == "mps" else req_dev

    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    contract = dict(ckpt.get("contract") or ckpt.get("record") or {})
    raw_sd = ckpt.get("model") or ckpt.get("network") or ckpt.get("state_dict")
    if not isinstance(raw_sd, Mapping):
        raise ValueError(f"Checkpoint {path} missing 'model'/'network'/'state_dict' mapping")
    sd_clean = filter_v0_state_dict(raw_sd, strip_dead_o65b=True, dedup_zmap=True, strip_empty_dial=True)

    # Infer architecture & support dimensions directly from contract + state_dict tensors.
    pos_rows = int(sd_clean["composition.pos.weight"].shape[0])
    inferred_cap = pos_rows - 4 + 1
    slot_cap = resolve_slot_cap(contract, default=inferred_cap if inferred_cap in (33, 64, 120) else DEFAULT_SLOT_CAP)

    e_lo, e_hi = resolve_energy_support(
        contract if ("e_lo" in contract or "e_hi" in contract) else None,
        default_e_lo=float(contract.get("e_lo", DEFAULT_E_LO)),
        default_e_hi=float(contract.get("e_hi", DEFAULT_E_HI)),
        allow_high_e_beyond_9_gev=float(contract.get("e_hi", DEFAULT_E_HI)) > MAX_ALLOWED_E_HI + 1e-12,
    )
    qmax = resolve_qmax(contract) if "qmax" in contract else (60.0 if e_hi > 10.0 else DEFAULT_QMAX)
    k_backbone = "large" if "kinematics.gru.z_film.weight" in sd_clean else str(contract.get("k_backbone", "base"))
    d_c = int(sd_clean["composition.cls.weight"].shape[1])
    small_c = d_c == 64

    has_rate_head = any(k.startswith("composition.rate_head.") for k in sd_clean)
    if has_rate_head:
        if "composition.rate_head.out_proj.weight" in sd_clean:
            rate_mode = "direct_log_sigma_over_e"
            rate_knots = int(sd_clean["composition.rate_head.out_proj.weight"].shape[0])
        else:
            rate_mode = "s_head_residual"
            rate_knots = int(sd_clean["composition.rate_head.net.2.weight"].shape[0])
    else:
        rate_mode = str(contract.get("rate_mode", "s_head_residual"))
        rate_knots = int(contract.get("rate_knots", 5))

    zmap, worlds_list, registry = _infer_zmap_from_checkpoint(ckpt, sd_clean, worlds_path=worlds_path)
    zmap = zmap.to(build_dev)
    unified_catalog = build_unified_open_catalog()
    chan_list = list(channels) if channels is not None else list(contract.get("channels") or CHANNELS.keys())

    c_model = make_multichan_composition(
        unified_catalog,
        zmap,
        channels=chan_list,
        device=build_dev,
        seed=int(contract.get("seed", seed)),
        s_loss=bool(contract.get("s_loss", True)),
        joint_support=joint_support,
        compile_fast=compile_fast,
        small=small_c,
        rate_head=has_rate_head,
        rate_knots=rate_knots,
        rate_mode=rate_mode,
        e_lo=e_lo,
        e_hi=e_hi,
        slot_cap=slot_cap,
        allow_high_e_beyond_9_gev=e_hi > MAX_ALLOWED_E_HI + 1e-12,
    )

    from ..kinematics import _make_k_trainer_handle, build_multichan_context

    ctx_model = build_multichan_context(unified_catalog, k_backbone=k_backbone).to(build_dev)
    k_trainer = _make_k_trainer_handle(qmax, slot_cap)
    spec = K_BACKBONE_SPECS[k_backbone]
    k_model = KinematicsGeneratorK91(
        zmap=zmap,
        context_width=int(spec["ctx_width"]),
        slot_cap=slot_cap,
        qmax=qmax,
        k_backbone=k_backbone,
        seed=int(contract.get("seed", seed)),
        device=build_dev,
    )

    network = nn.ModuleDict(
        dict(composition=c_model, kinematics=k_model, context=ctx_model, zmap=zmap)
    )
    load_multichan_network_state_dict(network, sd_clean, allow_slot_cap_upcast=False, ckpt_contract=contract if "qmax" in contract else None)

    weights_loaded = str(ckpt.get("weights", "raw"))
    if weights == "ema":
        ema_raw = ckpt.get("ema") or ckpt.get("ema_state") or ckpt.get("ema_model")
        if isinstance(ema_raw, Mapping) and len(ema_raw) > 0:
            ema_clean = filter_v0_ema_state(ema_raw, network.state_dict())
            ema_shadow = ema_clean["shadow"] if isinstance(ema_clean.get("shadow"), Mapping) else ema_clean
            with torch.no_grad():
                for name, param in network.named_parameters():
                    if name in ema_shadow:
                        param.copy_(ema_shadow[name].to(device=param.device, dtype=param.dtype))
            weights_loaded = "ema"

    network.eval()
    return SimpleNamespace(
        network=network,
        composition=c_model,
        kinematics=k_model,
        k_trainer=k_trainer,
        context=ctx_model,
        zmap=zmap,
        catalog=unified_catalog,
        contract=contract,
        registry=registry,
        worlds=worlds_list,
        channels=chan_list,
        slot_cap=slot_cap,
        qmax=qmax,
        e_lo=e_lo,
        e_hi=e_hi,
        k_backbone=k_backbone,
        step=int(ckpt.get("step", 0)),
        weights=weights_loaded,
        device=req_dev,
        build_device=build_dev,
        checkpoint=ckpt,
    )


__all__ = [
    "DEAD_O65B_KEYS",
    "extend_c_capacity",
    "extend_k_capacity",
    "filter_v0_ema_state",
    "filter_v0_state_dict",
    "load_m2_checkpoint",
    "load_multichan_c_state_dict",
    "load_multichan_network_state_dict",
    "upcast_ema_state_dict",
    "upcast_slot_cap_state_dict",
]
