"""Multi-channel kinematics context, K91 builder, geometry helper, and row packing.

Zero legacy runtime imports and zero process-global ``QMAX``/``MASK128``/``_LEP``
singletons. Every K91 model owns its ``slot_cap`` and ``qmax`` per instance so models
with different capacities and energy ceilings coexist safely in one Python process.
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn

from .channels import CHANNELS, compute_closure_rank, lepton_family_codes
from .geometry.masks import DEFAULT_SLOT_CAP, validate_slot_cap
from .geometry.parse_candidates import with_parse
from .geometry.teacher_forcing import (
    SLOT_KEYS,
    build_k91_teacher_geometry,
    chart_from_batch,
    reorder_rows,
)
from .models.composition_kv import assert_canonical_closure_slot, canonicalize_closure_slot
from .models.kinematics_k91 import K_BACKBONE_SPECS, KinematicsGeneratorK91
from .models.trunk90 import FiLMBlock90, TargetedLargeTrunk90
from .models.trunk90 import RMSNorm as _RMSNorm
from .models.zmap import pack_z_payload
from .nuclear.catalog import standalone_cache_dir
from .qmax import DEFAULT_QMAX, validate_qmax


class MultiKinematicsContext(nn.Module):
    """Trainable initial-state and slot-identity encoder for K91 across all reactions."""

    def __init__(
        self,
        unified_catalog: dict[str, Any],
        width: int = 128,
        heads: int = 4,
        layers: int = 2,
    ):
        super().__init__()
        vocab = int(len(unified_catalog["pdg"]))
        self.width = int(width)
        self.identity = nn.Embedding(vocab, width)
        self.roles = nn.Embedding(3, width)
        self.initial_features = nn.Linear(6, width)
        self.slot_support = nn.Linear(2, width)
        layer = nn.TransformerEncoderLayer(
            width,
            heads,
            4 * width,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.initial_encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.device_checks = False

    def forward(self, channel: str, tables: Any, rows: dict[str, Any]) -> tuple[torch.Tensor, ...]:
        expected = torch.tensor(CHANNELS[channel], device=rows["initial_pdg"].device, dtype=rows["initial_pdg"].dtype)
        matches = (rows["initial_pdg"] == expected[None, :]).all()
        if self.device_checks and rows["initial_pdg"].is_cuda:
            torch._assert_async(matches, f"{channel} initial_pdg does not match reaction channel")
        elif not bool(matches):
            raise ValueError(f"{channel} initial_pdg does not match reaction channel")

        p4 = rows["initial_p4"].float()
        masses = rows["initial_masses"].float()
        mask = rows["initial_mask"].bool()
        features = torch.cat(
            (
                p4[..., :1].clamp_min(1e-6).log(),
                torch.asinh(p4[..., 1:]),
                masses[..., None],
                mask.float()[..., None],
            ),
            dim=-1,
        )
        initial_classes = tables.initial_classes[None].expand(len(p4), -1)
        role_ids = torch.arange(2, device=p4.device)[None]
        initial = self.identity(initial_classes) + self.roles(role_ids) + self.initial_features(features)
        memory = self.initial_encoder(initial)

        slot_mask = rows["slot_mask"].bool()
        classes = rows["classes"].long().masked_fill(~slot_mask, 0)
        support = torch.stack(
            (
                rows["fixed_mass"].float().clamp_min(0).log1p(),
                rows["variable"].float(),
            ),
            dim=-1,
        )
        identity = (self.identity(classes) + self.roles.weight[2] + self.slot_support(support)).masked_fill(
            ~slot_mask[..., None], 0.0
        )
        return (
            identity,
            rows["modes"].long(),
            slot_mask,
            memory,
            mask,
            rows["scalars"].float(),
        )


def build_multichan_context(unified_catalog: dict[str, Any], k_backbone: str = "base") -> MultiKinematicsContext:
    """Build ``MultiKinematicsContext`` matched to ``k_backbone`` (``'base'`` or ``'large'``)."""
    if k_backbone not in K_BACKBONE_SPECS:
        raise ValueError(f"Unknown k_backbone={k_backbone!r}; expected one of {sorted(K_BACKBONE_SPECS)}")
    spec = K_BACKBONE_SPECS[k_backbone]
    return MultiKinematicsContext(
        unified_catalog,
        width=spec["ctx_width"],
        heads=spec["ctx_heads"],
        layers=spec["ctx_layers"],
    )


def lepton_mask_for_channel(
    unified_catalog: dict[str, Any],
    channel: str,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Return per-channel boolean lepton-family mask over the stock catalog (pure, zero globals)."""
    proj, _ = CHANNELS[channel]
    codes = lepton_family_codes(proj)
    stock_size = int(unified_catalog.get("stock_size", len(unified_catalog["pdg"])))
    pdg = torch.as_tensor(unified_catalog["pdg"][:stock_size], dtype=torch.long).abs()
    dev = torch.device(device)
    return torch.isin(pdg, torch.tensor(codes, dtype=pdg.dtype)).to(dev)


def set_lepton_chart(
    unified_catalog: dict[str, Any],
    channel: str,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Return channel-specific lepton mask (no process-global mutation in v0.1)."""
    return lepton_mask_for_channel(unified_catalog, channel, device=device)


def _standalone_cache_dir() -> Path:
    """Return a writable cache directory for M2 catalog/table artifacts."""
    return standalone_cache_dir()


def ensure_m2_standalone_env() -> None:
    """No-op compatibility hook (NUTMEG v0.1 requires zero ``_runtime`` path or env setup)."""
    return None


def _make_k_trainer_handle(qmax: float, slot_cap: int) -> SimpleNamespace:
    """Lightweight stateless handle preserving ``k_trainer.C.chart`` & ``k_trainer.qmax`` API."""

    def _chart(bt: dict[str, Any], mb: int, *, lepton_mask: torch.Tensor | None = None) -> dict[str, Any]:
        ch = chart_from_batch(bt, mb)
        if lepton_mask is not None:
            ch["lepton_mask"] = lepton_mask
        return ch

    def _geometry(bt: dict[str, Any], mb: int, *_args: Any, lepton_mask: torch.Tensor | None = None) -> dict[str, Any]:
        return build_k91_teacher_geometry(bt, mb, qmax=qmax, lepton_mask=lepton_mask)

    return SimpleNamespace(
        qmax=float(qmax),
        slot_cap=int(slot_cap),
        C=SimpleNamespace(chart=_chart, rule_of=lambda _name: None, switch_of=lambda _name: None),
        GF=SimpleNamespace(geometry=_geometry),
    )


def build_multichan_k(
    label_map: nn.Module,
    *,
    seed: int,
    device: str | torch.device,
    fast_cfg: Any = None,
    compile_k: bool = True,
    k_backbone: str = "base",
    slot_cap: int = DEFAULT_SLOT_CAP,
    qmax: float = DEFAULT_QMAX,
) -> tuple[KinematicsGeneratorK91, SimpleNamespace]:
    """Build standalone ``KinematicsGeneratorK91`` (base or large) + stateless geometry handle."""
    if k_backbone not in K_BACKBONE_SPECS:
        raise ValueError(f"Unknown k_backbone={k_backbone!r}; expected one of {sorted(K_BACKBONE_SPECS)}")
    cap = validate_slot_cap(slot_cap)
    qmax_val = validate_qmax(qmax)
    dev = torch.device(device)

    model = KinematicsGeneratorK91(
        zmap=label_map,
        slot_cap=cap,
        qmax=qmax_val,
        k_backbone=k_backbone,
        seed=int(seed),
        device=dev,
    )
    if compile_k and fast_cfg is not None and bool(getattr(fast_cfg, "k_compile", False)) and dev.type == "cuda":
        from .fast.k_fast import install_fast_k

        install_fast_k(model, fast_cfg)

    return model, _make_k_trainer_handle(qmax_val, cap)


def k_geometry_multichan(
    trainer: Any,
    unified_catalog: dict[str, Any],
    channel: str,
    rows: dict[str, Any],
    parse_code: int,
    *,
    parsed_proxy: dict[str, Any] | None = None,
    qmax: float | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build CPU K91 geometry for one homogeneous channel microbatch (zero global state)."""
    mb = int(rows["slot_mask"].sum(1).max())
    lep_mask = lepton_mask_for_channel(unified_catalog, channel, "cpu")
    qmax_eff = float(qmax) if qmax is not None else float(getattr(trainer, "qmax", DEFAULT_QMAX))
    physical = rows["classes"].long()
    proxy = unified_catalog["proxy_class"][physical].to(rows["classes"].dtype)
    proxy_rows = with_parse(dict(rows, classes=proxy), parse_code) if parsed_proxy is None else parsed_proxy
    proxy_rows, _ = reorder_rows(proxy_rows)
    geometry = build_k91_teacher_geometry(proxy_rows, mb, qmax=qmax_eff, lepton_mask=lep_mask)
    out = dict(proxy_rows, classes=physical.gather(1, proxy_rows["o63_perm"]))
    for key in SLOT_KEYS:
        if key in out:
            out[key] = out[key][:, :mb]
    return out, geometry


@contextmanager
def k_compile_policy(model: Any, eager: bool):
    """Temporarily disable compiled K graphs (e.g. for validation or tail fragments)."""
    saved: dict[str, Any] = {}
    prev_val = model.__dict__.get("_val59", False)
    if eager:
        for name in ("_nll51c", "_nll65gc", "_fast_trunk_compiled", "_fast_chooser_compiled"):
            if name in model.__dict__:
                saved[name] = model.__dict__.pop(name)
        model.__dict__["_val59"] = True
    try:
        yield
    finally:
        if eager:
            model.__dict__.update(saved)
            model.__dict__["_val59"] = prev_val


def pack_k_encoded(encoded: tuple[torch.Tensor, ...], rows: dict[str, Any], label_map: nn.Module) -> tuple[torch.Tensor, ...]:
    """Append z-prime payload (zp_world, zp_dial, zp_free) onto ``encoded[5]`` for ``ZScalar``."""
    dev = encoded[5].device
    payload = pack_z_payload(rows, label_map).to(device=dev, dtype=encoded[5].dtype)
    return encoded[:5] + (torch.cat((encoded[5], payload), dim=1),)


@torch.no_grad()
def k_remnant_mass_logp(
    model: Any,
    out: dict[str, Any],
    geo: dict[str, Any],
    physical_rows: dict[str, Any],
    nuc_table: torch.Tensor,
) -> torch.Tensor:
    """Compute detached log-density ``lxi_rem`` of the unobservable variable-remnant mass coordinate."""
    del model
    k_nll = out["nll59"] if "nll59" in out else -out["lp_split"].sum(1)
    bsz = len(k_nll)
    dev = k_nll.device
    out_lxi = torch.zeros(bsz, dtype=torch.float64, device=dev)

    slot_mask = physical_rows["slot_mask"].bool().to(dev)
    n_slots = slot_mask.sum(1)
    dep = (n_slots - 1).clamp_min(0)
    j_last = (n_slots - 2).clamp_min(0)
    ar = torch.arange(bsz, device=dev)

    cls_dep = physical_rows["classes"].long().to(dev)[ar, dep]
    var_dep = physical_rows["variable"].bool().to(dev)[ar, dep]
    nuc_dev = nuc_table.to(dev)
    is_var_rem = (n_slots >= 2) & var_dep & nuc_dev[cls_dep]
    if not bool(is_var_rem.any()) or "lxi" not in out:
        return out_lxi

    zpres_last = geo["zpres"][ar, j_last].bool() if "zpres" in geo else torch.ones(bsz, dtype=torch.bool, device=dev)
    ok_last = geo["split_ok"][ar, j_last].bool() if "split_ok" in geo else torch.ones(bsz, dtype=torch.bool, device=dev)
    active = is_var_rem & zpres_last & ok_last
    if not bool(active.any()):
        return out_lxi

    lxi_last = out["lxi"][ar, j_last].detach().double()
    return torch.where(active & torch.isfinite(lxi_last), lxi_last, out_lxi)


@torch.no_grad()
def k_observable_nll(
    model: Any,
    out: dict[str, Any],
    geo: dict[str, Any],
    physical_rows: dict[str, Any],
    nuc_table: torch.Tensor,
) -> torch.Tensor:
    """Observable-only K NLL (strips unobservable variable-remnant mass coordinate log-density)."""
    k_nll = (out["nll59"] if "nll59" in out else -out["lp_split"].sum(1)).detach().double()
    return k_nll + k_remnant_mass_logp(model, out, geo, physical_rows, nuc_table)


def _closure_rank_table(ucat_or_tables: Any, device: torch.device) -> torch.Tensor:
    if isinstance(ucat_or_tables, dict):
        if "closure_rank" in ucat_or_tables and torch.is_tensor(ucat_or_tables["closure_rank"]):
            return ucat_or_tables["closure_rank"].to(device=device, dtype=torch.long)
        rank = compute_closure_rank(ucat_or_tables["pdg"], ucat_or_tables["ref"], ucat_or_tables["nuc"])
        ucat_or_tables["closure_rank"] = rank
        return rank.to(device=device, dtype=torch.long)
    rank = getattr(ucat_or_tables, "_closure_rank", None)
    if rank is None:
        rank = compute_closure_rank(ucat_or_tables.pdg, ucat_or_tables.ref, ucat_or_tables.nuc)
        ucat_or_tables._closure_rank = rank
    return rank.to(device=device, dtype=torch.long)


def build_sampled_rows_multichan(
    tbl: Any,
    ucat: dict[str, Any],
    channel: str,
    before_rows: dict[str, torch.Tensor],
    top_out: dict[str, torch.Tensor],
    Mg: int | None = None,
) -> dict[str, torch.Tensor]:
    """Rebuild physical K91-input rows dict from ``C.sample`` output for any channel."""
    proj, _ = CHANNELS[channel]
    dev = before_rows["W"].device
    mg_eff = int(getattr(tbl, "slot_cap", DEFAULT_SLOT_CAP)) if Mg is None else int(Mg)
    cls = top_out["classes"].to(dev).long()
    n = top_out["n"].to(dev).long().clone()
    mode = top_out["mode"].to(dev).long()

    bsz = int(len(n))
    if not tbl.free and tbl.allow_null_residual and bsz > 0:
        has_pos = n > 0
        last_pos = (n - 1).clamp_min(0).clamp_max(cls.shape[1] - 1)
        ar_b = torch.arange(bsz, device=dev)
        is_null = has_pos & (cls[ar_b, last_pos] == 0)
        n = torch.where(is_null, (n - 1).clamp_min(0), n)

    ar = torch.arange(mg_eff, device=dev)[None]
    sm = ar < n[:, None]
    clc = torch.zeros(bsz, mg_eff, dtype=torch.long, device=dev)
    w_in = min(mg_eff, cls.shape[1])
    clc[:, :w_in] = cls[:, :w_in].clamp_min(0)
    clc = torch.where(sm, clc, torch.zeros_like(clc))

    clc, _ = canonicalize_closure_slot(clc, sm, ucat)
    assert_canonical_closure_slot(clc, sm, ucat, context=f"build_sampled_rows_multichan({channel})")

    remm = sm & (ar == (n - 1).clamp_min(0)[:, None])
    has_nuc_rem = (~torch.tensor(tbl.free, device=dev)) & (ucat["nuc"].to(dev)[clc])
    var = remm & has_nuc_rem & (mode == 1)[:, None]

    ref = ucat["ref"].to(dev)[clc]
    energy = tbl.energy(before_rows["W"].double().to(tbl.dev)).to(dev)
    cont_fl = tbl.continuum_floor(clc.to(tbl.dev), energy[:, None].to(tbl.dev)).to(dev)
    lower = torch.where(var, cont_fl, ref)

    r = {k: v for k, v in before_rows.items()}
    r["slot_mask"] = sm
    r["classes"] = clc.to(before_rows["classes"].dtype)
    r["modes"] = torch.where(var, 1, 0).to(before_rows["modes"].dtype)
    r["variable"] = var
    r["fixed_mass64"] = torch.where(sm, lower, torch.zeros_like(lower))
    r["fixed_mass"] = r["fixed_mass64"].float()
    r["mass_lower"] = r["fixed_mass64"].clone()
    r["reference"] = torch.where(sm, ref, torch.zeros_like(ref))

    pdg = ucat["pdg"].to(dev)[clc]
    lep_codes = torch.tensor(lepton_family_codes(proj), device=dev, dtype=pdg.dtype)
    fam = torch.isin(pdg.abs(), lep_codes) & sm & ~remm
    has_lep = fam.any(1)
    first_lep = torch.where(fam, ar.expand(bsz, -1), torch.full_like(clc, mg_eff)).amin(1)
    r["lep_slot"] = torch.where(has_lep, first_lep, torch.zeros_like(first_lep)).to(
        before_rows["lep_slot"].dtype if "lep_slot" in before_rows else torch.long
    )
    r["lep_ok"] = has_lep
    r["p_true"] = before_rows["p"] if "p" in before_rows else torch.zeros(bsz, mg_eff, 4, device=dev)
    r["p"] = torch.zeros(bsz, mg_eff, 4, dtype=r["p_true"].dtype, device=dev)
    if "lead" in before_rows:
        r["lead"] = torch.zeros_like(before_rows["lead"])
    for k_drop in ("g61_top", "g61_sub"):
        if k_drop in r:
            r[k_drop] = torch.zeros_like(r[k_drop])
    return r


def draws_to_rows_multichan(original: dict[str, Any], draws: dict[str, Any], tables: Any) -> dict[str, Any]:
    """Convert ``C`` composition draws into K91 input rows for any target."""
    n = draws["n"].clone()
    cls_in = draws["classes"].long()
    bsz, m_slots = cls_in.shape
    if not getattr(tables, "free", False) and getattr(tables, "allow_null_residual", False) and bsz > 0:
        has_pos = n > 0
        last_pos = (n - 1).clamp_min(0).clamp_max(m_slots - 1)
        ar_b = torch.arange(bsz, device=n.device)
        is_null = has_pos & (cls_in[ar_b, last_pos] == 0)
        n = torch.where(is_null, (n - 1).clamp_min(0), n)
    positions = torch.arange(m_slots, device=n.device)[None, :]
    mask = positions < n[:, None]
    cls = cls_in.masked_fill(~mask, 0).clamp_min(0)
    cls, _ = canonicalize_closure_slot(cls, mask, tables)
    assert_canonical_closure_slot(cls, mask, tables, context="draws_to_rows_multichan")
    remm = mask & (positions == (n - 1).clamp_min(0)[:, None])
    variable = remm & tables.nuc[cls] & draws["mode"].bool()[:, None]
    ref = tables.ref[cls]
    energy = original["initial_p4"][:, 0, 0].double()
    low = tables.continuum_floor(cls, energy[:, None])
    fixed = torch.where(variable, low, ref).masked_fill(~mask, 0.0)
    return dict(
        original,
        classes=cls,
        modes=variable.long(),
        slot_mask=mask,
        variable=variable,
        fixed_mass=fixed.float(),
        fixed_mass64=fixed,
        mass_lower=fixed,
        reference=ref,
    )


__all__ = [
    "FiLMBlock90",
    "K_BACKBONE_SPECS",
    "KinematicsGeneratorK91",
    "MultiKinematicsContext",
    "TargetedLargeTrunk90",
    "_RMSNorm",
    "_closure_rank_table",
    "_standalone_cache_dir",
    "assert_canonical_closure_slot",
    "build_multichan_context",
    "build_multichan_k",
    "build_sampled_rows_multichan",
    "canonicalize_closure_slot",
    "draws_to_rows_multichan",
    "ensure_m2_standalone_env",
    "k_compile_policy",
    "k_geometry_multichan",
    "k_observable_nll",
    "k_remnant_mass_logp",
    "lepton_mask_for_channel",
    "pack_k_encoded",
    "set_lepton_chart",
]
