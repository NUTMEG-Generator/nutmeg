"""Configuration, presets, z-probe sampling, and channel helpers for M2 theory regularizers."""
from __future__ import annotations

import inspect
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from ..channels import (
    CHANNELS,
    DEFAULT_E_HI,
    DEFAULT_E_LO,
    TARGET_INFO,
    resolve_energy_support,
)
from ..composition import resolve_world_rate_spec

MUON_MASS_GEV = 0.1056583755
ELECTRON_MASS_GEV = 0.00051099895
HIGH_E_MAX_E_HI = 50.0

DEFAULT_THEORY_PENALTY_MODE = "t1"
POSTTRAIN_T1_T3_EXTRAP_PRESET: dict[str, Any] = {
    "mode": "t1_t3",
    "every": 8,
    "t1_every": 1,
    "t1_weight": 0.05,
    "t1_extrap_scale": 1.55,
    "t1_detach_z": True,
    "t3_weight": 0.004,
    "t3_n_rows": 48,
    "t3_tail_quantile": 0.85,
    "t3_grad_scope": "joint_zck",
    "t3_extrap_frac": 0.30,
    "t3_extrap_lo": 1.25,
    "t3_extrap_hi": 1.55,
}

CANONICAL_MODES = (
    "rate_head_theory",
    "interior_born_cone",
    "twin_stencil",
    "az_n3",
)

MODE_ALIASES: dict[str, tuple[str, ...]] = {
    "none": (),
    "off": (),
    "t1": ("rate_head_theory",),
    "rate_head_theory": ("rate_head_theory",),
    "t2": ("interior_born_cone",),
    "interior_born_cone": ("interior_born_cone",),
    "t1_t2": ("rate_head_theory", "interior_born_cone"),
    "t1+t2": ("rate_head_theory", "interior_born_cone"),
    "t1_t3": ("rate_head_theory", "twin_stencil"),
    "t1+t3": ("rate_head_theory", "twin_stencil"),
    "t1_t3_extrap": ("rate_head_theory", "twin_stencil"),
    "t1_t2_t3": ("rate_head_theory", "interior_born_cone", "twin_stencil"),
    "t1_t2_t4": ("rate_head_theory", "interior_born_cone", "az_n3"),
    "t3": ("twin_stencil",),
    "twin_stencil": ("twin_stencil",),
    "t4": ("az_n3",),
    "az_n3": ("az_n3",),
    "all": CANONICAL_MODES,
}

# Paired channels for Lepton Flavor Universality (muon <-> electron) and Charge Symmetry (nu <-> nubar).
LFU_CHANNEL_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("nu14_Ar40", "nu12_Ar40", "Ar40"),
    ("nu-14_Ar40", "nu-12_Ar40", "Ar40"),
    ("nu14_C12", "nu12_C12", "C12"),
    ("nu-14_C12", "nu-12_C12", "C12"),
    ("nu14_O16", "nu12_O16", "O16"),
    ("nu-14_O16", "nu-12_O16", "O16"),
    ("nu14_p", "nu12_p", "p"),
    ("nu-14_p", "nu-12_p", "p"),
)

CHARGE_SYMMETRY_PAIRS: tuple[tuple[str, str, str, float], ...] = (
    # (nu_ch, nubar_ch, target_name, isospin_asym = (N-Z)/A)
    ("nu14_C12", "nu-14_C12", "C12", 0.0),
    ("nu12_C12", "nu-12_C12", "C12", 0.0),
    ("nu14_O16", "nu-14_O16", "O16", 0.0),
    ("nu12_O16", "nu-12_O16", "O16", 0.0),
    ("nu14_Ar40", "nu-14_Ar40", "Ar40", 0.10),
    ("nu12_Ar40", "nu-12_Ar40", "Ar40", 0.10),
)


def parse_theory_penalty_modes(mode_spec: str | Sequence[str] | None) -> tuple[str, ...]:
    """Parse CLI/config mode specification into an ordered deduplicated tuple of canonical modes."""
    if mode_spec is None:
        return ()
    if isinstance(mode_spec, str):
        raw_tokens = [tok.strip().lower() for tok in mode_spec.replace("+", ",").split(",") if tok.strip()]
    else:
        raw_tokens = [str(tok).strip().lower() for tok in mode_spec if str(tok).strip()]
    if not raw_tokens:
        return ()
    resolved: list[str] = []
    for tok in raw_tokens:
        if tok not in MODE_ALIASES:
            valid = ", ".join(sorted(MODE_ALIASES.keys()))
            raise ValueError(f"Unknown theory penalty mode {tok!r}; expected one of: {valid}")
        for m in MODE_ALIASES[tok]:
            if m not in resolved:
                resolved.append(m)
    return tuple(resolved)


def channel_lepton_mass(channel: str) -> float:
    """Return charged-lepton rest mass (GeV) for a neutrino/electron channel."""
    proj, _ = CHANNELS[channel]
    ap = abs(int(proj))
    if ap == 14:
        return MUON_MASS_GEV
    if ap in (11, 12):
        return ELECTRON_MASS_GEV
    return 0.0


def channel_eta(channel: str) -> float:
    """Return helicity sign eta = +1 for neutrino, -1 for antineutrino."""
    proj, _ = CHANNELS[channel]
    return -1.0 if int(proj) < 0 else 1.0


def channel_target_a(channel: str) -> int:
    """Return target nucleon number A for channel."""
    _, tgt = CHANNELS[channel]
    return int(TARGET_INFO[tgt].A)


def _to_device(tree: Any, device: torch.device) -> Any:
    """Recursively move nested dict/list/tuple tensor trees (e.g. K91 ``geo``) to ``device``."""
    if torch.is_tensor(tree):
        return tree.to(device, non_blocking=True)
    if isinstance(tree, dict):
        return {k: _to_device(v, device) for k, v in tree.items()}
    if isinstance(tree, tuple):
        return tuple(_to_device(v, device) for v in tree)
    if isinstance(tree, list):
        return [_to_device(v, device) for v in tree]
    return tree


@dataclass
class TheoryRegularizerConfig:
    """Configuration for M2 multi-channel training-time soft theory penalties (T1-T4)."""

    mode: str = DEFAULT_THEORY_PENALTY_MODE
    every: int = 8
    warmup_steps: int = 0
    e_lo: float = DEFAULT_E_LO
    e_hi: float = DEFAULT_E_HI
    allow_high_e_beyond_9_gev: bool = False
    seed: int = 20261206

    # T1: Zero-sampling differentiable rate-head structural prior
    t1_every: int = 1
    t1_weight: float = 0.05
    t1_curv_weight: float = 1.0
    t1_lfu_weight: float = 1.0
    t1_nubar_weight: float = 1.0
    t1_n_e_grid: int = 24
    t1_n_z_interior: int = 6
    t1_n_z_extrap: int = 4
    t1_extrap_scale: float = 1.55
    t1_detach_z: bool = True
    t1_huber_delta: float = 0.25
    t1_include_ar40_nubar: bool = False
    t1_vertex_mode: str = "all"  # "all" | "unsupervised_only"

    # T2: Periodic auxiliary-pool Full-Born + Exact Finite-m_l Positivity Cone + LFU/Charge-Symmetry
    t2_weight: float = 0.02
    t2_born_weight: float = 1.0
    t2_cone_weight: float = 1.0
    t2_lfu_weight: float = 0.5
    t2_csym_weight: float = 0.5
    t2_grad_scope: str = "c_z_rate"  # "c_rate_only" | "c_z_rate" | "joint_zck"
    t2_grad_routing: str = "within_cell_centered"  # "within_cell_centered" | "naive" | "decoupled_rate_lepton"
    t2_pool_refresh_every: int = 200
    t2_pool_size: int = 8192
    t2_sample_chunk: int = 16384
    t2_n_probes: int = 2
    t2_extrap_frac: float = 0.50
    t2_extrap_lo: float = 1.25
    t2_extrap_hi: float = 1.55
    t2_k_max: int = 6
    t2_score_chunk: int = 512
    t2_born_n_min: float = 50.0
    t2_dq_fine: float = 0.20
    t2_dw_fine: float = 0.10
    t2_parent_factor: int = 2
    t2_channels: tuple[str, ...] = ("nu14_Ar40", "nu12_Ar40", "nu14_C12", "nu-14_C12")
    t2_cone_margin: float = 0.5
    t2_huber_delta: float = 3.0
    t2_leverage_clip: float = 5.0
    t2_max_grad_ratio: float = 0.20

    # T3: Binning-free 4-point Full-Born Twin Stencil
    t3_every: int | None = None
    t3_weight: float = 0.01
    t3_n_rows: int = 64
    t3_n_energies: int = 4
    t3_log_e_span: float = 0.40
    t3_huber_delta: float = 0.5
    t3_tail_quantile: float = 0.85
    t3_grad_scope: str = "joint_zck"  # "joint_zck" | "c_z_rate" | "k_only"
    t3_use_mirror: bool = True
    t3_extrap_frac: float = 0.0
    t3_extrap_lo: float = 1.25
    t3_extrap_hi: float = 1.55

    # T4: Soft azimuthal n >= 3 suppression
    t4_weight: float = 0.01
    t4_harmonics: tuple[int, ...] = (3, 4)
    t4_grad_scope: str = "joint_zck"

    # Derived canonical active mode set
    modes: tuple[str, ...] = field(init=False)

    def __post_init__(self) -> None:
        self.modes = parse_theory_penalty_modes(self.mode)
        self.allow_high_e_beyond_9_gev = bool(self.allow_high_e_beyond_9_gev)
        self.e_lo, self.e_hi = resolve_energy_support(
            None,
            default_e_lo=float(self.e_lo),
            default_e_hi=float(self.e_hi),
            allow_high_e_beyond_9_gev=self.allow_high_e_beyond_9_gev,
        )
        self.every = max(1, int(self.every))
        self.t1_every = max(1, int(self.t1_every))
        if self.t3_every is not None:
            self.t3_every = max(1, int(self.t3_every))
        self.warmup_steps = max(0, int(self.warmup_steps))
        self.t2_sample_chunk = max(1, int(self.t2_sample_chunk))
        self.t2_score_chunk = max(1, int(self.t2_score_chunk))
        self.t2_born_n_min = float(self.t2_born_n_min)
        self.t2_dq_fine = float(self.t2_dq_fine)
        self.t2_dw_fine = float(self.t2_dw_fine)
        self.t2_parent_factor = max(1, int(self.t2_parent_factor))
        self.t2_extrap_frac = float(self.t2_extrap_frac)
        self.t2_extrap_lo = float(self.t2_extrap_lo)
        self.t2_extrap_hi = float(self.t2_extrap_hi)
        if not (0.0 <= self.t2_extrap_frac <= 1.0):
            raise ValueError(f"t2_extrap_frac must be in [0, 1], got {self.t2_extrap_frac}")
        if not (1.0 < self.t2_extrap_lo <= self.t2_extrap_hi <= 2.5):
            raise ValueError(
                f"Expected 1.0 < t2_extrap_lo <= t2_extrap_hi <= 2.5, got [{self.t2_extrap_lo}, {self.t2_extrap_hi}]"
            )
        if self.t2_born_n_min <= 0.0 or self.t2_dq_fine <= 0.0 or self.t2_dw_fine <= 0.0:
            raise ValueError(
                f"T2 cell binning must be positive: n_min={self.t2_born_n_min}, "
                f"dq_fine={self.t2_dq_fine}, dw_fine={self.t2_dw_fine}"
            )
        if self.t1_vertex_mode not in ("all", "unsupervised_only"):
            raise ValueError(f"Unsupported t1_vertex_mode={self.t1_vertex_mode!r}; expected 'all' or 'unsupervised_only'")
        if self.t2_grad_scope not in ("c_rate_only", "c_z_rate", "joint_zck"):
            raise ValueError(f"Unsupported t2_grad_scope={self.t2_grad_scope!r}")
        if self.t2_grad_routing not in ("within_cell_centered", "naive", "decoupled_rate_lepton"):
            raise ValueError(f"Unsupported t2_grad_routing={self.t2_grad_routing!r}")
        if self.t3_grad_scope not in ("joint_zck", "c_z_rate", "k_only"):
            raise ValueError(f"Unsupported t3_grad_scope={self.t3_grad_scope!r}")
        if self.t4_grad_scope not in ("joint_zck", "k_only"):
            raise ValueError(f"Unsupported t4_grad_scope={self.t4_grad_scope!r}")
        if not (0.1 <= float(self.t3_tail_quantile) <= 1.0):
            raise ValueError(f"t3_tail_quantile must be in [0.1, 1.0], got {self.t3_tail_quantile}")
        self.t3_extrap_frac = float(self.t3_extrap_frac)
        self.t3_extrap_lo = float(self.t3_extrap_lo)
        self.t3_extrap_hi = float(self.t3_extrap_hi)
        if not (0.0 <= self.t3_extrap_frac <= 1.0):
            raise ValueError(f"t3_extrap_frac must be in [0, 1], got {self.t3_extrap_frac}")
        if not (1.0 < self.t3_extrap_lo <= self.t3_extrap_hi <= 2.5):
            raise ValueError(
                f"Expected 1.0 < t3_extrap_lo <= t3_extrap_hi <= 2.5, got [{self.t3_extrap_lo}, {self.t3_extrap_hi}]"
            )
        if int(self.t2_k_max) > 8:
            raise ValueError(
                f"t2_k_max={self.t2_k_max} exceeds the K_max <= 8 truth-drift safety ceiling"
            )

    @property
    def enabled(self) -> bool:
        return len(self.modes) > 0

    def has_mode(self, canonical_mode: str) -> bool:
        return canonical_mode in self.modes

    def warmup_scale(self, step: int) -> float:
        if self.warmup_steps <= 0:
            return 1.0
        return float(min(max(int(step), 0) / float(self.warmup_steps), 1.0))

    def to_contract_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["modes"] = list(self.modes)
        d["t2_channels"] = list(self.t2_channels)
        d["t4_harmonics"] = list(self.t4_harmonics)
        return d


# ---------------------------------------------------------------------------
# z' probe generator (vertices + convex interior + slight 1.2x extrapolation)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ZProbeRecipe:
    """Reproducible recipe ``z' = (1 - alpha) * z(w_a) + alpha * z(w_b)`` enabling live ZMap gradients."""

    world_a: int
    world_b: int
    alpha: float
    region: str  # "vertex" | "interior" | "extrap"

    def eval_z(self, zmap: nn.Module, device: torch.device, *, detach: bool = False) -> torch.Tensor:
        w = torch.tensor([self.world_a, self.world_b], dtype=torch.long, device=device)
        zs = zmap.label_z(w)
        z = (1.0 - float(self.alpha)) * zs[0] + float(self.alpha) * zs[1]
        return z.detach() if detach else z


def is_world_born_eligible(world: Mapping[str, Any], *, has_abs_rate: bool) -> bool:
    """True iff ``world`` carries flux-free flat-E sigma_tot(E) supervision (never ``flux_tilt``/``off``).

    - When ``has_abs_rate=True`` (``RateHeadM2`` trained, e.g. Stream A): requires
      ``resolve_world_rate_spec(world)["has_abs_rate"]`` (keeps ``stock``, ``weighted``, ``grid``,
      ``grid_cc`` worlds supervised on true sigma_tot; excludes ``flux_tilt`` and ``off``).
    - When ``has_abs_rate=False`` (normalized-only, e.g. ``run_nogibuu``): requires
      ``s_term.mode in ("stock", "weighted", "grid")`` (flat-flux or quadrature-flat ``C.s_head``;
      strictly excludes peaked-beam ``flux_tilt`` and unsupervised ``off`` worlds).
    """
    if (
        bool(world.get("held_out", False))
        or bool(world.get("dial_world", False))
        or float(world.get("share", 0.0) or 0.0) <= 0.0
        or str(world.get("selection", "incl")) != "incl"
    ):
        return False
    st = world.get("s_term") or {}
    mode = str(st.get("mode", world.get("s_mode", "off")))
    if mode in ("off", "flux_tilt"):
        return False
    if has_abs_rate:
        return bool(resolve_world_rate_spec(world)["has_abs_rate"])
    return mode in ("stock", "weighted", "grid")


def world_born_energy_support(
    world: Mapping[str, Any],
    *,
    default_e_lo: float,
    default_e_hi: float,
    has_abs_rate: bool,
) -> tuple[float, float]:
    """Return valid flat-flux Born energy window ``(e_lo_w, e_hi_w)`` inside ``[default_e_lo, default_e_hi)``.

    For ``s_mode == "grid"`` without ``RateHeadM2``, clamps to ``s_term["grid"]["support"]`` / ``["E"]``
    (e.g. ``<= 4.9 GeV`` on ``data_nogibuu``) so Born/T3 never evaluate unconstrained ``s_head`` tails.
    """
    e_lo = float(default_e_lo)
    e_hi = float(default_e_hi)
    st = world.get("s_term") or {}
    mode = str(st.get("mode", world.get("s_mode", "off")))
    sup = st.get("support")
    if isinstance(sup, (list, tuple)) and len(sup) >= 2:
        try:
            e_lo = max(e_lo, float(sup[0]))
            e_hi = min(e_hi, float(sup[1]))
        except (TypeError, ValueError):
            pass
    if (not has_abs_rate) and mode in ("grid", "grid_cc"):
        grid = st.get("grid") or {}
        g_sup = grid.get("support")
        if isinstance(g_sup, (list, tuple)) and len(g_sup) >= 2:
            try:
                e_lo = max(e_lo, float(g_sup[0]))
                e_hi = min(e_hi, float(g_sup[1]))
            except (TypeError, ValueError):
                pass
        else:
            e_arr = grid.get("E")
            if e_arr is not None and len(e_arr) > 0:
                arr = np.asarray(e_arr, dtype=np.float64)
                arr = arr[np.isfinite(arr) & (arr > 0.0)]
                if arr.size > 0:
                    e_lo = max(e_lo, float(arr.min()))
                    e_hi = min(e_hi, float(arr.max()))
    if e_hi <= e_lo + 0.05:
        return float(default_e_lo), float(default_e_hi)
    return e_lo, e_hi


def collect_born_eligible_worlds(registry: Mapping[str, Any], *, has_abs_rate: bool) -> list[int]:
    """Return deduplicated representative world indices eligible for flat-flux Born/Cone/T1/T3 penalties.

    Prefers continuous flat-flux (``stock``/``weighted``) representatives over discrete ``grid``
    representatives for the same generator family, and strictly excludes ``flux_tilt``/``off`` worlds.
    """
    worlds = list(registry.get("worlds", []))
    by_gen: dict[tuple[str, str, str], tuple[int, int]] = {}
    order: list[tuple[str, str, str]] = []
    for wi, w in enumerate(worlds):
        if not is_world_born_eligible(w, has_abs_rate=has_abs_rate):
            continue
        st = w.get("s_term") or {}
        mode = str(st.get("mode", w.get("s_mode", "off")))
        prio = 0 if mode in ("stock", "weighted") else 1
        key = (str(w.get("name", "")), str(w.get("release", "")), str(w.get("tune", "")))
        if key not in by_gen:
            by_gen[key] = (prio, int(wi))
            order.append(key)
        elif prio < by_gen[key][0]:
            by_gen[key] = (prio, int(wi))
    return [by_gen[k][1] for k in order]


def collect_trained_vertex_worlds(registry: Mapping[str, Any]) -> list[int]:
    """Return deduplicated representative world indices for active trained inclusive non-dial worlds."""
    worlds = list(registry.get("worlds", []))
    seen: set[tuple[str, str, str]] = set()
    reps: list[int] = []
    for wi, w in enumerate(worlds):
        if (
            bool(w.get("held_out", False))
            or bool(w.get("dial_world", False))
            or float(w.get("share", 0.0) or 0.0) <= 0.0
            or str(w.get("selection", "incl")) != "incl"
        ):
            continue
        key = (str(w.get("name", "")), str(w.get("release", "")), str(w.get("tune", "")))
        if key not in seen:
            seen.add(key)
            reps.append(int(wi))
    return reps


def resolve_channel_has_abs_rate(
    registry: Mapping[str, Any],
    active_channels: Sequence[str],
    c_model: nn.Module | None = None,
) -> dict[str, bool]:
    """Return per-channel boolean indicating whether ``C.rate_head`` has real absolute-rate supervision."""
    has_head = (c_model is None) or (getattr(c_model, "rate_head", None) is not None)
    out = {ch: False for ch in active_channels}
    if not has_head:
        return out
    for w in registry.get("worlds", []):
        ch = w.get("channel")
        if ch in out and not out[ch]:
            if resolve_world_rate_spec(w)["has_abs_rate"]:
                out[ch] = True
    return out


def sample_theory_z_probes(
    zmap: nn.Module,
    vertex_world_ids: Sequence[int],
    *,
    n_interior: int,
    n_extrap: int,
    extrap_scale: float = 1.55,
    extrap_min_scale: float = 1.05,
    detach_anchors: bool = True,
    step: int = 0,
    seed: int = 20261206,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Construct batched z' probes + reproducible recipes spanning vertices, interior, and extrapolation."""
    dev = torch.device(device)
    v_ids = [int(x) for x in vertex_world_ids]
    if not v_ids:
        zdim = int(getattr(zmap, "zdim", 16))
        empty = torch.empty((0, zdim), dtype=torch.float32, device=dev)
        return dict(
            z_vertex=empty,
            z_interior=empty,
            z_extrap=empty,
            z_all=empty,
            recipes=[],
            slices=dict(vertex=slice(0, 0), interior=slice(0, 0), extrap=slice(0, 0)),
        )

    w_t = torch.as_tensor(v_ids, dtype=torch.long, device=dev)
    z_v = zmap.label_z(w_t)
    if detach_anchors:
        z_v = z_v.detach()
    n_v = int(z_v.shape[0])
    zdim = int(z_v.shape[1])

    recipes: list[ZProbeRecipe] = [ZProbeRecipe(wi, wi, 0.0, "vertex") for wi in v_ids]
    rng = np.random.default_rng(int(seed) + 1000003 * int(step))
    z_int = torch.empty((0, zdim), dtype=z_v.dtype, device=dev)
    z_ext = torch.empty((0, zdim), dtype=z_v.dtype, device=dev)

    if n_v >= 2 and int(n_interior) > 0:
        ni = int(n_interior)
        ia = rng.integers(0, n_v, size=ni)
        off = rng.integers(1, n_v, size=ni)
        ib = (ia + off) % n_v
        alpha = np.clip(rng.beta(0.7, 0.7, size=ni), 0.10, 0.90)
        ia_t = torch.as_tensor(ia, dtype=torch.long, device=dev)
        ib_t = torch.as_tensor(ib, dtype=torch.long, device=dev)
        a_t = torch.as_tensor(alpha, dtype=z_v.dtype, device=dev)[:, None]
        z_int = (1.0 - a_t) * z_v[ia_t] + a_t * z_v[ib_t]
        for k_i in range(ni):
            recipes.append(ZProbeRecipe(v_ids[int(ia[k_i])], v_ids[int(ib[k_i])], float(alpha[k_i]), "interior"))

    if n_v >= 2 and int(n_extrap) > 0:
        ne = int(n_extrap)
        ia = rng.integers(0, n_v, size=ne)
        off = rng.integers(1, n_v, size=ne)
        ib = (ia + off) % n_v
        delta_min = max(0.05, float(extrap_min_scale) - 1.0)
        delta_max = max(delta_min, float(extrap_scale) - 1.0)
        overshoot = rng.uniform(delta_min, delta_max + 1e-6, size=ne)
        sign = rng.choice([-1.0, 1.0], size=ne)
        alpha_ext = np.where(sign > 0.0, 1.0 + overshoot, -overshoot)
        ia_t = torch.as_tensor(ia, dtype=torch.long, device=dev)
        ib_t = torch.as_tensor(ib, dtype=torch.long, device=dev)
        a_t = torch.as_tensor(alpha_ext, dtype=z_v.dtype, device=dev)[:, None]
        z_ext = (1.0 - a_t) * z_v[ia_t] + a_t * z_v[ib_t]
        for k_i in range(ne):
            recipes.append(ZProbeRecipe(v_ids[int(ia[k_i])], v_ids[int(ib[k_i])], float(alpha_ext[k_i]), "extrap"))
    elif n_v == 1 and int(n_extrap) > 0:
        ne = int(n_extrap)
        scale = max(0.05, float(extrap_scale) - 1.0)
        noise = torch.as_tensor(rng.normal(0.0, scale, size=(ne, zdim)), dtype=z_v.dtype, device=dev)
        z_ext = z_v[0:1] + noise
        for _ in range(ne):
            recipes.append(ZProbeRecipe(v_ids[0], v_ids[0], 0.0, "extrap"))

    z_all = torch.cat((z_v, z_int, z_ext), dim=0)
    s_v = slice(0, n_v)
    s_i = slice(n_v, n_v + int(z_int.shape[0]))
    s_e = slice(s_i.stop, int(z_all.shape[0]))
    return dict(
        z_vertex=z_v,
        z_interior=z_int,
        z_extrap=z_ext,
        z_all=z_all,
        recipes=recipes,
        slices=dict(vertex=s_v, interior=s_i, extrap=s_e),
    )


def _huber_sq(x: torch.Tensor, delta: float) -> torch.Tensor:
    """Smooth quadratic-to-linear Huber penalty (exact x^2 for |x| <= delta)."""
    xd = x.double()
    if delta <= 0.0:
        return xd * xd
    ax = xd.abs()
    d = float(delta)
    return torch.where(ax <= d, xd * xd, d * (2.0 * ax - d))


# ---------------------------------------------------------------------------
# T1: Zero-Sampling Differentiable Rate-Head Structural Prior
# ---------------------------------------------------------------------------

def _call_log_sigma_without_rate_head(c_model: nn.Module, channel: str, h1: torch.Tensor, e_in: torch.Tensor):
    """Evaluate s-head log sigma without mutating ``c_model.rate_head`` (compat fallback for test stubs)."""
    fn = c_model._log_sigma_from_h1
    try:
        has_kw = "use_rate_head" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        has_kw = False
    if has_kw:
        return fn(channel, h1, e_in, use_rate_head=False)
    # Test mock without use_rate_head kwarg
    rh_saved = getattr(c_model, "rate_head", None)
    try:
        c_model.rate_head = None  # type: ignore[assignment]
        return fn(channel, h1, e_in)
    finally:
        c_model.rate_head = rh_saved  # type: ignore[assignment]


