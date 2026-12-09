"""Training-time and fine-tuning soft theory regularizers for M2 multi-channel models.

Implements four composable, strictly opt-in physics-grounded soft regularizers targeting
regions where discrete-vertex NLL has zero or weak physics supervision (the continuous-z'
convex-mixture interior, out-of-hull z' extrapolation, rate-head extrapolation, and
cross-flavor / cross-helicity consistency):

  - T1 (``rate_head_theory``): Zero-sampling differentiable structural prior directly on
    ``C.predict_log_sigma_tot(channel, E_grid, z')`` at both generator vertices and
    interpolated / extrapolated continuous-z' probes:
      (a) Born-compatible monotonicity + dead-zone curvature/smoothness in log E
          (100% scale-invariant; works identically on normalized and absolute-rate banks),
      (b) nu_mu <-> nu_e and nubar_mu <-> nubar_e Lepton Flavor Universality above
          E_min(m_mu) with exact O(m_mu^2 / (E - E_thr)^2) kinematic slack,
      (c) nu <-> nubar isoscalar (C12/O16; relaxed on Ar40) helicity rate bounds
          (1/3 <= sigma_nubar / sigma_nu <= 3 at high E when has_abs_rate=True) plus
          coupled high-E log-ratio smoothness.

  - T2 (``interior_born_cone``): Periodic auxiliary-pool Full-Born + Exact Finite-m_l
    Helicity Positivity Cone + LFU + Charge-Symmetry regularizer evaluated at sampled
    continuous-z' interior/extrapolated points using an unweighted EMA-drawn event pool
    (fixed anchor covariance at r_i = 1 eliminates both v_ref understatement and curvar
    denominator gaming). Uses exact two-pass chunked surrogate backward (constant O(chunk)
    VRAM!) and supports explicit parameter-decoupled gradient routing:
      * ``c_rate_only``: gradients only into C + C.s_head + C.rate_head,
      * ``c_z_rate``: gradients into ZMap + C + C.s_head + C.rate_head (zero K grad;
        protects K hadron NLL from within-cell flattening),
      * ``joint_zck``: gradients into (ZMap, C, K) with selectable ``within_cell_centered``,
        ``decoupled_rate_lepton``, or ``naive`` event-gradient routing.

  - T3 (``twin_stencil``): Binning-free 4-point Full-Born Twin Stencil on real CC
    training mini-batch events using exact lab-rotated + pi-mirror twins re-sorted by
    canonical ``rule_perm`` with exact LIPS -> (|q|, omega, phi) -log(E) Jacobian,
    scale-invariant normalized annihilator residual, Huber loss, and quantile tail
    gating to exclude K91's ~10% order-flip tail.

  - T4 (``az_n3``): Soft suppression of unphysical q-frame azimuthal n >= 3 harmonics
    (n = 3, 4) on continuous-z' interior pools.

Delegates cleanly to ``nutmeg.theory`` when available and provides
exact finite-m_l self-contained fallbacks for standalone testing. All energy supports
strictly enforce ``0 < e_lo < e_hi <= 9.0 GeV`` (excluding 9-10 GeV). When
``mode == "none"`` (the default), nothing is instantiated or executed and existing
training is bitwise unchanged.
"""
from __future__ import annotations

import contextlib
import inspect
import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .channels import (
    CHANNELS,
    DEFAULT_E_HI,
    DEFAULT_E_LO,
    ELECTRON_MASS_GEV,
    HIGH_E_MAX_E_HI,
    MAX_ALLOWED_E_HI,
    TARGET_INFO,
    cc_lepton_pdg,
    resolve_energy_support,
)
from .composition import RateHeadM2, resolve_world_rate_spec

MUON_MASS_GEV = 0.1056583755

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


def _try_import_theory_constraints():
    """Import ``nutmeg.theory`` (or top-level ``theory_constraints``) submodules when available."""
    for pkg_name in ("nutmeg.theory", "nutmeg.theory"):
        try:
            import importlib

            tc = importlib.import_module(pkg_name)
            born_basis = importlib.import_module(f"{pkg_name}.born_basis")
            positivity_cone = importlib.import_module(f"{pkg_name}.positivity_cone")
            multichan_priors = importlib.import_module(f"{pkg_name}.multichan_priors")
            penalties = importlib.import_module(f"{pkg_name}.penalties")
            twin_stencil = importlib.import_module(f"{pkg_name}.twin_stencil")
            return dict(
                root=tc,
                born_basis=born_basis,
                positivity_cone=positivity_cone,
                multichan_priors=multichan_priors,
                penalties=penalties,
                twin_stencil=twin_stencil,
            )
        except Exception:
            continue
    return None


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
class RateHeadTheoryRegularizer:
    """T1: Zero-sampling differentiable structural prior directly on ``C.predict_log_sigma_tot``.

    Evaluates the 2-token causal prefix + ``s_head`` + ``rate_head`` across vertices,
    continuous convex-mixture interior points, and slight out-of-hull extrapolations
    (default 1.2x), imposing:
      1. Scale-invariant monotonicity + bounded log-log curvature/smoothness in E_nu,
      2. nu_mu <-> nu_e LFU consistency above E_min(m_mu) with exact m_mu^2/(E-E_thr)^2 slack,
      3. nu <-> nubar isoscalar (C12/O16) helicity bounds 1/3 <= sigma_nubar/sigma_nu <= 3
         at high E (when has_abs_rate=True) plus coupled high-E log-ratio smoothness.
    """

    def __init__(
        self,
        cfg: TheoryRegularizerConfig,
        registry: Mapping[str, Any],
        active_channels: Sequence[str],
        c_model: nn.Module | None = None,
        device: torch.device | str = "cpu",
    ):
        self.cfg = cfg
        self.dev = torch.device(device)
        self.active_channels = list(active_channels)
        self.ch_has_abs_rate = resolve_channel_has_abs_rate(registry, self.active_channels, c_model=c_model)
        self.vertex_worlds = collect_born_eligible_worlds(
            registry, has_abs_rate=any(self.ch_has_abs_rate.values())
        )

        # Strictly inside [e_lo, e_hi): legacy banks lock to <= 8.95 GeV (strict 9-10 GeV exclusion),
        # while opt-in high-E banks (allow_high_e_beyond_9_gev=True, up to 50 GeV) extend cleanly to
        # min(e_hi - 1e-3, 49.5) GeV and preserve log-E grid spacing du!
        grid_lo = max(float(cfg.e_lo), 0.15)
        if bool(cfg.allow_high_e_beyond_9_gev) and float(cfg.e_hi) > MAX_ALLOWED_E_HI + 1e-12:
            grid_hi = min(float(cfg.e_hi) - 1e-3, HIGH_E_MAX_E_HI - 0.5)
            ref_span = math.log(8.95 / 0.15)
            hi_span = max(math.log(max(grid_hi, grid_lo + 0.05) / grid_lo), ref_span)
            n_grid = max(int(cfg.t1_n_e_grid), int(round(int(cfg.t1_n_e_grid) * hi_span / ref_span)))
        else:
            grid_hi = min(float(cfg.e_hi) - 1e-3, 8.95)
            n_grid = int(cfg.t1_n_e_grid)
        if grid_hi <= grid_lo + 0.05:
            grid_lo = float(cfg.e_lo) + 1e-3
            grid_hi = float(cfg.e_hi) - 1e-3
        u_grid = np.linspace(math.log(grid_lo), math.log(grid_hi), max(6, n_grid), dtype=np.float64)
        e_grid = np.exp(u_grid)
        self.e_grid = torch.as_tensor(e_grid, dtype=torch.float64, device=self.dev)
        self.du = float(u_grid[1] - u_grid[0])

        # Physically calibrated asymmetric curvature dead-zones in log(E):
        #   - E < 0.80 GeV: generous concave allowance (-18.0) & channel-opening knee (+8.0) so genuine
        #     QE/Pauli/Delta++ threshold turn-ons (incl. nu14_Ar40, nu-14_C12, nu14_p) incur exact 0.0 loss.
        #   - 0.80 <= E < 1.50 GeV: RES/DIS transition [-4.5, +2.8].
        #   - 1.50 <= E < 10.0 GeV: smooth linear-scaling regime [-1.5, +1.0].
        #   - E >= 10.0 GeV (opt-in high-E DIS regime): tight QCD Bjorken/DGLAP band [-0.45, +0.45],
        #     slope d(log sigma)/d(log E) in [0.80, 1.20], |d3| <= 0.65 (zero penalty on true DIS ~0.90-1.12;
        #     cures -40% to -55% upper-tail droop on unseen channels lacking 10-50 GeV banks).
        e_mid2 = self.e_grid[1:-1]
        self.kappa_lo = torch.where(
            e_mid2 < 0.80,
            torch.full_like(e_mid2, -18.0),
            torch.where(
                e_mid2 < 1.50,
                torch.full_like(e_mid2, -4.5),
                torch.where(e_mid2 < 10.0, torch.full_like(e_mid2, -1.50), torch.full_like(e_mid2, -0.45)),
            ),
        )
        self.kappa_hi = torch.where(
            e_mid2 < 0.80,
            torch.full_like(e_mid2, 8.0),
            torch.where(
                e_mid2 < 1.50,
                torch.full_like(e_mid2, 2.8),
                torch.where(e_mid2 < 10.0, torch.full_like(e_mid2, 1.00), torch.full_like(e_mid2, 0.45)),
            ),
        )
        # Retain symmetric alias for external diagnostics (upper magnitude envelope).
        self.kappa_max = self.kappa_hi
        self.high_e_mask = self.e_grid >= 1.50
        self.lfu_e_mask = self.e_grid >= 0.50
        self.lfu_thr_mask = (self.e_grid >= max(float(cfg.e_lo), 0.18)) & (self.e_grid <= 1.00)
        self.lfu_align_mask = self.e_grid >= 2.00

        # Exact O(m_mu^2 / (E - E_thr)^2) kinematic LFU slack envelope (in nats)
        e_eff = (self.e_grid - 0.11).clamp_min(0.15)
        self.lfu_slack = 0.02 + 2.5 * (MUON_MASS_GEV * MUON_MASS_GEV) / (e_eff * e_eff)

        ch_set = set(self.active_channels)
        self.lfu_pairs = [p for p in LFU_CHANNEL_PAIRS if p[0] in ch_set and p[1] in ch_set]
        self.nubar_pairs = [
            p
            for p in CHARGE_SYMMETRY_PAIRS
            if p[0] in ch_set
            and p[1] in ch_set
            and (p[2] in ("C12", "O16") or bool(cfg.t1_include_ar40_nubar))
        ]

        # Precompute per-(channel, vertex) calibrated upper energy ceiling E_cal_max for t1_vertex_mode="unsupervised_only"
        # so T1 never fights exact supervised generator data at vertex worlds inside their calibrated support,
        # while taking over seamlessly above E_cal_max and at ALL interior & extrapolated z' probes!
        cal_emax_by_gen: dict[tuple[str, str, str, str], float] = {}
        reg_worlds = list(registry.get("worlds", []))
        for w in reg_worlds:
            sp = resolve_world_rate_spec(w)
            if not sp.get("has_abs_rate", False):
                continue
            ch_w = str(w.get("channel") or "").strip()
            nm = str(w.get("name") or "").strip()
            rl = str(w.get("release") or "").strip()
            tn = str(w.get("tune") or "").strip()
            if not (ch_w and nm and tn):
                continue
            e_max_w = 0.0
            if sp.get("e_grid_gev") is not None and len(sp["e_grid_gev"]) > 0:
                e_max_w = float(np.max(sp["e_grid_gev"]))
            elif isinstance(sp.get("flux_rate_bins"), Mapping) and sp["flux_rate_bins"].get("edges"):
                e_max_w = float(max(sp["flux_rate_bins"]["edges"]))
            else:
                st_w = w.get("s_term") or {}
                sup_w = st_w.get("support") or (st_w.get("flux") or {}).get("support") or []
                e_max_w = max([float(x) for x in sup_w], default=float(w.get("e_hi_w", 0.0) or 0.0))
            gkey = (ch_w, nm, rl, tn)
            cal_emax_by_gen[gkey] = max(cal_emax_by_gen.get(gkey, 0.0), e_max_w)

        self._vertex_cal_e_max: dict[str, torch.Tensor] = {}
        self._vertex_unsup_mask: dict[str, torch.Tensor] = {}
        for ch in self.active_channels:
            vals = []
            for wi in self.vertex_worlds:
                if 0 <= int(wi) < len(reg_worlds):
                    w = reg_worlds[int(wi)]
                    gkey = (
                        ch,
                        str(w.get("name") or "").strip(),
                        str(w.get("release") or "").strip(),
                        str(w.get("tune") or "").strip(),
                    )
                    vals.append(float(cal_emax_by_gen.get(gkey, 0.0)))
                else:
                    vals.append(0.0)
            emax_t = torch.tensor(vals, dtype=torch.float64, device=self.dev)
            self._vertex_cal_e_max[ch] = emax_t
            self._vertex_unsup_mask[ch] = self.e_grid[None, :] > (emax_t[:, None] * 0.98)

        # Precompute static energy-grid masks & Python flags once (eliminates per-step recomputation & GPU-CPU syncs)
        n_e = int(self.e_grid.numel())
        e_mid1 = 0.5 * (self.e_grid[:-1] + self.e_grid[1:])
        self._log_e_grid = torch.log(self.e_grid.clamp_min(1e-12))
        self._dis_slope_mask = e_mid1 >= 10.0
        self._mid_slope_mask = (e_mid1 >= 1.50) & (e_mid1 < 10.0)
        self._has_d3 = n_e >= 4
        if self._has_d3:
            e_mid3 = 0.5 * (self.e_grid[1:-2] + self.e_grid[2:-1])
            self._d3_cap = torch.where(e_mid3 >= 10.0, torch.full_like(e_mid3, 0.65), torch.full_like(e_mid3, 2.00))
            self._d3_mask = e_mid3 >= 1.50
        else:
            self._d3_cap = torch.empty(0, dtype=torch.float64, device=self.dev)
            self._d3_mask = torch.empty(0, dtype=torch.bool, device=self.dev)
        self._dis_mask = self.e_grid >= 10.0
        self._has_lfu_thr = bool(self.lfu_thr_mask.any().item())
        self._has_lfu_align = bool(self.lfu_align_mask.any().item())
        self._n_high_e = int(self.high_e_mask.sum().item())
        self._n_dis = int(self._dis_mask.sum().item())
        self._n_lfu_e = int(self.lfu_e_mask.sum().item())

        self._b_perp_cache: dict[tuple[Any, ...], torch.Tensor] = {}
        self._dev_static_cache: dict[str, dict[str, torch.Tensor]] = {}
        self._eval_plan_cache: dict[tuple[Any, ...], dict[str, Any]] = {}

    def _get_dev_static(self, device: torch.device) -> dict[str, torch.Tensor]:
        """Return device-resident static energy grids & masks with zero redundant H2D transfers."""
        key = str(device)
        hit = self._dev_static_cache.get(key)
        if hit is not None:
            return hit
        e_g = self.e_grid.to(device=device)
        lfu_e = self.lfu_e_mask.to(device=device)
        lfu_sl = self.lfu_slack.to(device=device)
        hit = dict(
            e_grid=e_g,
            log_e_grid=self._log_e_grid.to(device=device),
            kappa_lo=self.kappa_lo.to(device=device),
            kappa_hi=self.kappa_hi.to(device=device),
            dis_slope_mask=self._dis_slope_mask.to(device=device),
            mid_slope_mask=self._mid_slope_mask.to(device=device),
            d3_cap=self._d3_cap.to(device=device),
            d3_mask=self._d3_mask.to(device=device),
            high_e_mask=self.high_e_mask.to(device=device),
            lfu_e_mask=lfu_e,
            lfu_thr_mask=self.lfu_thr_mask.to(device=device),
            lfu_align_mask=self.lfu_align_mask.to(device=device),
            dis_mask=self._dis_mask.to(device=device),
            lfu_slack=lfu_sl,
            lfu_slack_on_lfu=lfu_sl[lfu_e],
        )
        self._dev_static_cache[key] = hit
        return hit

    def _get_cached_b_perp(self, rate_head: RateHeadM2, device: torch.device) -> torch.Tensor:
        """Cache static ``B_perp(log E_grid)`` ``[1, N_E, K-1]`` keyed by spline contract & device."""
        key = (
            int(rate_head.rate_knots),
            round(float(rate_head.log_e_lo), 12),
            round(float(rate_head.log_e_span), 12),
            str(device),
        )
        hit = self._b_perp_cache.get(key)
        if hit is None:
            with torch.no_grad():
                e_2d = self._get_dev_static(device)["e_grid"][None, :]
                hit = rate_head.eval_b_perp(e_2d).detach()
            self._b_perp_cache[key] = hit
        return hit

    def _get_eval_plan(self, c_model: nn.Module, eval_ch: list[str], device: torch.device) -> dict[str, Any]:
        """Cache static channel indices, pair index tensors, and ``s_head`` geometry for ``eval_ch``."""
        use_native = bool(getattr(c_model, "_m2_native_rate_ops", False))
        rh = getattr(c_model, "rate_head", None)
        is_direct = isinstance(rh, RateHeadM2) and getattr(rh, "rate_mode", "s_head_residual") == "direct_log_sigma_over_e"
        need_s_geom = use_native and ((not is_direct) or any(not bool(self.ch_has_abs_rate.get(ch, False)) for ch in eval_ch))
        n_cls = int(c_model.cls.num_embeddings) if (use_native and hasattr(c_model, "cls")) else 0
        key = (
            tuple(eval_ch),
            use_native,
            need_s_geom,
            round(float(getattr(c_model, "e_lo", 0.0)), 9) if need_s_geom else 0.0,
            round(float(getattr(c_model, "e_hi", 0.0)), 9) if need_s_geom else 0.0,
            n_cls,
            str(device),
        )
        hit = self._eval_plan_cache.get(key)
        if hit is not None:
            return hit

        ch_to_idx = {ch: i for i, ch in enumerate(eval_ch)}
        abs_idx = [i for i, ch in enumerate(eval_ch) if bool(self.ch_has_abs_rate.get(ch, False))]
        norm_idx = [i for i, ch in enumerate(eval_ch) if not bool(self.ch_has_abs_rate.get(ch, False))]

        lfu_abs_mu, lfu_abs_e = [], []
        lfu_norm_mu, lfu_norm_e = [], []
        for ch_mu, ch_e, _ in self.lfu_pairs:
            if ch_mu in ch_to_idx and ch_e in ch_to_idx:
                both_abs = bool(self.ch_has_abs_rate.get(ch_mu, False) and self.ch_has_abs_rate.get(ch_e, False))
                if both_abs:
                    lfu_abs_mu.append(ch_to_idx[ch_mu])
                    lfu_abs_e.append(ch_to_idx[ch_e])
                else:
                    lfu_norm_mu.append(ch_to_idx[ch_mu])
                    lfu_norm_e.append(ch_to_idx[ch_e])

        nb_nu, nb_nb, nb_abs, nb_iso = [], [], [], []
        for ch_nu, ch_nb, _, iso_asym in self.nubar_pairs:
            if ch_nu in ch_to_idx and ch_nb in ch_to_idx:
                nb_nu.append(ch_to_idx[ch_nu])
                nb_nb.append(ch_to_idx[ch_nb])
                nb_abs.append(bool(self.ch_has_abs_rate.get(ch_nu, False) and self.ch_has_abs_rate.get(ch_nb, False)))
                nb_iso.append(float(iso_asym))

        v_unsup_ch = None
        if self.cfg.t1_vertex_mode == "unsupervised_only" and eval_ch and all(ch in self._vertex_unsup_mask for ch in eval_ch):
            v_unsup_ch = torch.stack([self._vertex_unsup_mask[ch] for ch in eval_ch], dim=0).to(device=device)

        cls_ch = None
        y_s_ch = None
        const_jac_ch = None
        if use_native and eval_ch:
            cls_ch = torch.stack([c_model.reactions[ch].initial_classes for ch in eval_ch], dim=0).to(
                device=device, dtype=torch.long
            )
            if need_s_geom:
                e_g = self._get_dev_static(device)["e_grid"]
                ys_l, cj_l = [], []
                for ch in eval_ch:
                    ys_i, cj_i = c_model._precompute_s_head_geom(ch, e_g)
                    ys_l.append(ys_i)
                    cj_l.append(cj_i)
                y_s_ch = torch.stack(ys_l, dim=0)
                const_jac_ch = torch.stack(cj_l, dim=0)

        plan = dict(
            eval_ch=list(eval_ch),
            ch_to_idx=ch_to_idx,
            abs_idx=abs_idx,
            norm_idx=norm_idx,
            abs_idx_t=torch.tensor(abs_idx, dtype=torch.long, device=device) if abs_idx else None,
            norm_idx_t=torch.tensor(norm_idx, dtype=torch.long, device=device) if norm_idx else None,
            lfu_abs_mu=torch.tensor(lfu_abs_mu, dtype=torch.long, device=device) if lfu_abs_mu else None,
            lfu_abs_e=torch.tensor(lfu_abs_e, dtype=torch.long, device=device) if lfu_abs_e else None,
            lfu_norm_mu=torch.tensor(lfu_norm_mu, dtype=torch.long, device=device) if lfu_norm_mu else None,
            lfu_norm_e=torch.tensor(lfu_norm_e, dtype=torch.long, device=device) if lfu_norm_e else None,
            n_lfu_total=len(lfu_abs_mu) + len(lfu_norm_mu),
            nb_nu=torch.tensor(nb_nu, dtype=torch.long, device=device) if nb_nu else None,
            nb_nb=torch.tensor(nb_nb, dtype=torch.long, device=device) if nb_nb else None,
            nb_abs_mask=torch.tensor(nb_abs, dtype=torch.bool, device=device) if nb_nu else None,
            nb_any_abs=any(nb_abs),
            nb_iso_t=torch.tensor(nb_iso, dtype=torch.float64, device=device) if nb_nu else None,
            v_unsup_ch=v_unsup_ch,
            cls_ch=cls_ch,
            y_s_ch=y_s_ch,
            const_jac_ch=const_jac_ch,
        )
        if len(self._eval_plan_cache) >= 16:
            self._eval_plan_cache.clear()
        self._eval_plan_cache[key] = plan
        return plan

    def _channel_unsupervised_mask(
        self,
        channel: str,
        n_total: int,
        v_slice: slice,
        device: torch.device,
    ) -> torch.Tensor | None:
        """Return ``[N_z, N_E]`` bool mask of unsupervised entries (None when ``t1_vertex_mode == 'all'``)."""
        if self.cfg.t1_vertex_mode != "unsupervised_only":
            return None
        n_e = int(self.e_grid.numel())
        mask = torch.ones((n_total, n_e), dtype=torch.bool, device=device)
        n_v = max(0, v_slice.stop - v_slice.start)
        if n_v > 0 and channel in self._vertex_cal_e_max:
            emax_all = self._vertex_cal_e_max[channel]
            m = min(n_v, int(emax_all.numel()))
            if m > 0:
                emax_v = emax_all[:m].to(device=device)
                # Active strictly above calibrated support E_cal_max (with tiny 2% overlap seam margin)
                mask[v_slice.start : v_slice.start + m] = (
                    self._get_dev_static(device)["e_grid"][None, :] > (emax_v[:, None] * 0.98)
                )
        return mask

    def _build_batched_unsupervised_mask(
        self,
        plan: dict[str, Any],
        n_total: int,
        v_slice: slice,
        device: torch.device,
    ) -> torch.Tensor | None:
        """Return ``[N_ch, N_z, N_E]`` bool mask for ``unsupervised_only`` (or None when ``t1_vertex_mode == 'all'``)."""
        if self.cfg.t1_vertex_mode != "unsupervised_only":
            return None
        eval_ch = plan["eval_ch"]
        n_ch = len(eval_ch)
        n_e = int(self.e_grid.numel())
        v_unsup = plan.get("v_unsup_ch")
        n_v = max(0, v_slice.stop - v_slice.start)
        if v_unsup is not None and v_slice.start == 0 and n_v == int(v_unsup.shape[1]):
            if n_total == n_v:
                return v_unsup
            tail = torch.ones((n_ch, n_total - n_v, n_e), dtype=torch.bool, device=device)
            return torch.cat((v_unsup, tail), dim=1)
        return torch.stack(
            [self._channel_unsupervised_mask(ch, n_total, v_slice, device) for ch in eval_ch],  # type: ignore[misc]
            dim=0,
        )

    def _eval_channel_log_sigma(
        self,
        c_model: nn.Module,
        channel: str,
        z_batch: torch.Tensor,
        *,
        use_rate_head: bool,
    ) -> torch.Tensor:
        """Evaluate ``log sigma_tot(E_grid | channel, z_batch)`` ``[N_z, N_E]`` in float64."""
        e_2d = self._get_dev_static(z_batch.device)["e_grid"][None, :]
        if use_rate_head or getattr(c_model, "rate_head", None) is None:
            log_sig, _ = c_model.predict_log_sigma_tot(channel, e_2d, z_batch)
            return log_sig.double()
        h1 = c_model.prefix_h1(channel, z_batch)
        rh_saved = c_model.rate_head
        try:
            c_model.rate_head = None
            log_sig, _ = c_model._log_sigma_from_h1(channel, h1, e_2d)
        finally:
            c_model.rate_head = rh_saved
        return log_sig.double()

    def _eval_channels_log_sigma_batched(
        self,
        c_model: nn.Module,
        plan: dict[str, Any],
        z_all: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        """Evaluate ``log sigma_tot(E_grid | ch, z_all)`` across ALL ``eval_ch`` -> ``[N_ch, N_z, N_E]`` in ONE batched pass."""
        eval_ch: list[str] = plan["eval_ch"]
        n_ch = len(eval_ch)
        n_z = int(z_all.shape[0])
        st = self._get_dev_static(device)
        e_grid = st["e_grid"]
        e_2d = e_grid[None, :]
        n_e = int(e_grid.numel())
        rh = getattr(c_model, "rate_head", None)
        has_rh_m2 = isinstance(rh, RateHeadM2)
        abs_idx: list[int] = plan["abs_idx"]
        norm_idx: list[int] = plan["norm_idx"]

        # Tier A: Real SharedC76Multi -> 1 zp_inj + 1 6-layer transformer + 1 rate_head MLP + cached B_perp!
        if bool(getattr(c_model, "_m2_native_rate_ops", False)):
            h1_3d = c_model.prefix_h1_channels_shared_z(plan["cls_ch"], z_all)  # [N_ch, N_z, d]
            d_emb = int(h1_3d.shape[-1])
            is_direct = has_rh_m2 and getattr(rh, "rate_mode", "s_head_residual") == "direct_log_sigma_over_e"

            if is_direct:
                assert isinstance(rh, RateHeadM2)
                b_perp = self._get_cached_b_perp(rh, device)
                if len(abs_idx) == n_ch:
                    h1_flat = h1_3d.reshape(n_ch * n_z, d_emb)
                    delta_all, theta_all = rh(h1_flat)
                    d_lsig = rh.delta_log_sigma(
                        h1_flat, e_2d, b_perp=b_perp, precomputed_head=(delta_all, theta_all)
                    ).view(n_ch, n_z, n_e)
                    return st["log_e_grid"][None, None, :] + d_lsig
                if len(abs_idx) == 0:
                    return c_model._s_head_log_2mt_ps_3d(h1_3d, plan["y_s_ch"], plan["const_jac_ch"])
                # Mixed abs + normalized channels: keep normalized channels strictly disconnected from rate_head!
                abs_idx_t = plan["abs_idx_t"]
                norm_idx_t = plan["norm_idx_t"]
                h1_abs = h1_3d[abs_idx_t].reshape(len(abs_idx) * n_z, d_emb)
                delta_a, theta_a = rh(h1_abs)
                lsig_abs = st["log_e_grid"][None, None, :] + rh.delta_log_sigma(
                    h1_abs, e_2d, b_perp=b_perp, precomputed_head=(delta_a, theta_a)
                ).view(len(abs_idx), n_z, n_e)
                lsig_norm = c_model._s_head_log_2mt_ps_3d(
                    h1_3d[norm_idx_t], plan["y_s_ch"][norm_idx_t], plan["const_jac_ch"][norm_idx_t]
                )
                abs_pos = {ci: k for k, ci in enumerate(abs_idx)}
                norm_pos = {ci: k for k, ci in enumerate(norm_idx)}
                return torch.stack(
                    [lsig_abs[abs_pos[i]] if i in abs_pos else lsig_norm[norm_pos[i]] for i in range(n_ch)],
                    dim=0,
                )

            # s_head_residual or no rate_head
            log_2mt = c_model._s_head_log_2mt_ps_3d(h1_3d, plan["y_s_ch"], plan["const_jac_ch"])
            if (not has_rh_m2) or (len(abs_idx) == 0):
                return log_2mt
            assert isinstance(rh, RateHeadM2)
            b_perp = self._get_cached_b_perp(rh, device)
            if len(abs_idx) == n_ch:
                h1_flat = h1_3d.reshape(n_ch * n_z, d_emb)
                delta_all, theta_all = rh(h1_flat)
                d_lsig = rh.delta_log_sigma(
                    h1_flat, e_2d, b_perp=b_perp, precomputed_head=(delta_all, theta_all)
                ).view(n_ch, n_z, n_e)
                return log_2mt + d_lsig
            abs_idx_t = plan["abs_idx_t"]
            h1_abs = h1_3d[abs_idx_t].reshape(len(abs_idx) * n_z, d_emb)
            delta_a, theta_a = rh(h1_abs)
            d_abs = rh.delta_log_sigma(
                h1_abs, e_2d, b_perp=b_perp, precomputed_head=(delta_a, theta_a)
            ).view(len(abs_idx), n_z, n_e)
            abs_pos = {ci: k for k, ci in enumerate(abs_idx)}
            return torch.stack(
                [log_2mt[i] + d_abs[abs_pos[i]] if i in abs_pos else log_2mt[i] for i in range(n_ch)],
                dim=0,
            )

        # Tier B: Structured mock/stub with RateHeadM2 + prefix_h1 + _log_sigma_from_h1 -> batch rate_head & cache B_perp!
        if has_rh_m2 and hasattr(c_model, "prefix_h1") and hasattr(c_model, "_log_sigma_from_h1"):
            assert isinstance(rh, RateHeadM2)
            h1_list = [c_model.prefix_h1(ch, z_all) for ch in eval_ch]
            b_perp = self._get_cached_b_perp(rh, device)
            d_head_by_i: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            if abs_idx:
                h1_abs_cat = torch.cat([h1_list[i] for i in abs_idx], dim=0)
                delta_a, theta_a = rh(h1_abs_cat)
                for k_pos, ci in enumerate(abs_idx):
                    sl = slice(k_pos * n_z, (k_pos + 1) * n_z)
                    d_head_by_i[ci] = (delta_a[sl], theta_a[sl])
            out_parts: list[torch.Tensor] = []
            for i, ch in enumerate(eval_ch):
                if i in d_head_by_i:
                    ls, _ = c_model._log_sigma_from_h1(
                        ch, h1_list[i], e_2d, b_perp=b_perp, precomputed_head=d_head_by_i[i]
                    )
                    out_parts.append(ls.double())
                else:
                    rh_saved = c_model.rate_head
                    try:
                        c_model.rate_head = None
                        ls, _ = c_model._log_sigma_from_h1(ch, h1_list[i], e_2d)
                    finally:
                        c_model.rate_head = rh_saved
                    out_parts.append(ls.double())
            return torch.stack(out_parts, dim=0)

        # Tier C: Minimal stub implementing only predict_log_sigma_tot
        return torch.stack(
            [
                self._eval_channel_log_sigma(
                    c_model, ch, z_all, use_rate_head=bool(self.ch_has_abs_rate.get(ch, False))
                )
                for ch in eval_ch
            ],
            dim=0,
        )

    @staticmethod
    def _masked_mean(val: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        """Sync-free masked mean returning exact ``0.0`` (with zero gradient) when mask sum is 0."""
        if mask is None:
            return val.mean()
        mf = mask.to(dtype=val.dtype, device=val.device)
        denom = mf.sum()
        has_any = denom > 0.0
        safe_denom = torch.where(has_any, denom, torch.ones_like(denom))
        return torch.where(has_any, (val * mf).sum() / safe_denom, torch.zeros_like(denom))

    @staticmethod
    def _masked_mean_per_item(val: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        """Sync-free per-channel/per-pair masked mean over dims ``(-2, -1)`` -> ``[C]``."""
        if mask is None:
            return val.mean(dim=(-2, -1))
        mf = mask.to(dtype=val.dtype, device=val.device)
        denom = mf.sum(dim=(-2, -1))
        has_any = denom > 0.0
        safe_denom = torch.where(has_any, denom, torch.ones_like(denom))
        return torch.where(has_any, (val * mf).sum(dim=(-2, -1)) / safe_denom, torch.zeros_like(denom))

    def _curvature_loss_batched(
        self,
        log_sig: torch.Tensor,
        *,
        e_mask: torch.Tensor | None = None,
        want_stats: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Vectorized curvature loss over ``[C, N_z, N_E]`` -> ``(mean_loss, max_neg_slope_t, max_abs_d2_t)``."""
        st = self._get_dev_static(log_sig.device)
        du = self.du
        d1 = (log_sig[..., 1:] - log_sig[..., :-1]) / du
        d2 = (log_sig[..., 2:] - 2.0 * log_sig[..., 1:-1] + log_sig[..., :-2]) / (du * du)

        mono_viol = F.relu(-d1 - 0.05)
        dis_slope_mask = st["dis_slope_mask"][None, None, :]
        mid_slope_mask = st["mid_slope_mask"][None, None, :]
        hi_slope_viol = torch.where(
            dis_slope_mask,
            F.relu(0.80 - d1) + F.relu(d1 - 1.12),
            torch.where(
                mid_slope_mask,
                F.relu(0.20 - d1) + F.relu(d1 - 2.50),
                torch.zeros_like(d1),
            ),
        )
        curv_viol = F.relu(st["kappa_lo"][None, None, :] - d2) + F.relu(d2 - st["kappa_hi"][None, None, :])

        if self._has_d3:
            d3 = (d2[..., 1:] - d2[..., :-1]) / du
            d3_viol = torch.where(st["d3_mask"][None, None, :], F.relu(d3.abs() - st["d3_cap"][None, None, :]), torch.zeros_like(d3))
        else:
            d3_viol = torch.zeros_like(d2[..., :1])

        m_d1 = (e_mask[..., :-1] | e_mask[..., 1:]) if e_mask is not None else None
        m_d2 = e_mask[..., 1:-1] if e_mask is not None else None
        m_d3 = (e_mask[..., 1:-2] | e_mask[..., 2:-1]) if (e_mask is not None and self._has_d3) else None

        delta = float(self.cfg.t1_huber_delta)
        loss_mono = self._masked_mean_per_item(_huber_sq(mono_viol, delta), m_d1) + 0.5 * self._masked_mean_per_item(
            _huber_sq(hi_slope_viol, delta), m_d1
        )
        loss_curv = self._masked_mean_per_item(_huber_sq(curv_viol, delta), m_d2) + 0.15 * self._masked_mean_per_item(
            _huber_sq(d3_viol, delta), m_d3
        )
        total = (loss_mono + loss_curv).mean()
        if not want_stats:
            return total, None, None
        return total, (-d1).amax().detach().clamp_min(0.0), d2.abs().amax().detach()

    def _lfu_loss_batched(
        self,
        log_sig_all: torch.Tensor,
        plan: dict[str, Any],
        *,
        e_mask_all: torch.Tensor | None = None,
        want_stats: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Vectorized LFU loss across all active pairs -> ``(mean_loss, lfu_max_exc_t)``."""
        dev = log_sig_all.device
        if int(plan["n_lfu_total"]) == 0:
            zero = torch.zeros((), dtype=torch.float64, device=dev)
            return zero, (zero if want_stats else None)
        st = self._get_dev_static(dev)
        m_lfu = st["lfu_e_mask"]
        slack_lfu = st["lfu_slack_on_lfu"][None, None, :]
        delta = float(self.cfg.t1_huber_delta)

        per_pair_losses: list[torch.Tensor] = []
        max_exc_parts: list[torch.Tensor] = []

        if plan["lfu_abs_mu"] is not None:
            ia, ib = plan["lfu_abs_mu"], plan["lfu_abs_e"]
            diff = log_sig_all[ia] - log_sig_all[ib]
            m_pair = (e_mask_all[ia] | e_mask_all[ib]) if e_mask_all is not None else None
            viol_hi = F.relu(diff[..., m_lfu].abs() - slack_lfu)
            m_hi_em = m_pair[..., m_lfu] if m_pair is not None else None
            loss_hi = self._masked_mean_per_item(_huber_sq(viol_hi, delta), m_hi_em)
            if self._has_lfu_thr:
                m_thr = st["lfu_thr_mask"]
                viol_thr = F.relu(diff[..., m_thr] - 0.03)
                m_thr_em = m_pair[..., m_thr] if m_pair is not None else None
                loss_thr = self._masked_mean_per_item(_huber_sq(viol_thr, delta), m_thr_em)
                per_pair_losses.append(loss_hi + 0.5 * loss_thr)
            else:
                per_pair_losses.append(loss_hi)
            if want_stats and self._n_lfu_e > 0:
                max_exc_parts.append(viol_hi.amax().detach())

        if plan["lfu_norm_mu"] is not None:
            ia, ib = plan["lfu_norm_mu"], plan["lfu_norm_e"]
            diff = log_sig_all[ia] - log_sig_all[ib]
            m_pair = (e_mask_all[ia] | e_mask_all[ib]) if e_mask_all is not None else None
            m_off = st["lfu_align_mask"] if self._has_lfu_align else m_lfu
            offset = diff[..., m_off].mean(dim=-1, keepdim=True)
            diff_aligned = diff - offset
            viol_hi = F.relu(diff_aligned[..., m_lfu].abs() - slack_lfu)
            m_hi_em = m_pair[..., m_lfu] if m_pair is not None else None
            per_pair_losses.append(self._masked_mean_per_item(_huber_sq(viol_hi, delta), m_hi_em))
            if want_stats and self._n_lfu_e > 0:
                max_exc_parts.append(viol_hi.amax().detach())

        loss_lfu = torch.cat(per_pair_losses, dim=0).mean()
        if not want_stats:
            return loss_lfu, None
        lfu_max_exc_t = (
            torch.stack(max_exc_parts).amax() if max_exc_parts else torch.zeros((), dtype=torch.float64, device=dev)
        )
        return loss_lfu, lfu_max_exc_t

    def _nubar_loss_batched(
        self,
        log_sig_all: torch.Tensor,
        plan: dict[str, Any],
        *,
        e_mask_all: torch.Tensor | None = None,
        want_stats: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Vectorized nu <-> nubar helicity & smoothness loss across all active pairs."""
        dev = log_sig_all.device
        if plan["nb_nu"] is None:
            zero = torch.zeros((), dtype=torch.float64, device=dev)
            return zero, (zero if want_stats else None)
        st = self._get_dev_static(dev)
        ia, ib = plan["nb_nu"], plan["nb_nb"]
        ratio_log = log_sig_all[ib] - log_sig_all[ia]  # [P_nb, N_z, N_E]
        m_pair = (e_mask_all[ia] | e_mask_all[ib]) if e_mask_all is not None else None
        m_hi = st["high_e_mask"]
        delta = float(self.cfg.t1_huber_delta)
        n_pairs = int(ia.numel())
        zeros_p = torch.zeros(n_pairs, dtype=torch.float64, device=dev)

        loss_bound = zeros_p
        max_exc_t = torch.zeros((), dtype=torch.float64, device=dev)
        if self._n_high_e > 0 and bool(plan["nb_any_abs"]):
            both_abs_m = plan["nb_abs_mask"]
            slack_iso = 0.05 + 1.5 * plan["nb_iso_t"][:, None, None]
            lo_b = math.log(1.0 / 3.0) - slack_iso
            hi_b = math.log(3.0) + slack_iso
            r_hi = ratio_log[..., m_hi]
            viol = F.relu(lo_b - r_hi) + F.relu(r_hi - hi_b)
            m_hi_em = m_pair[..., m_hi] if m_pair is not None else None
            lb_all = self._masked_mean_per_item(_huber_sq(viol, delta), m_hi_em)
            loss_bound = torch.where(both_abs_m, lb_all, zeros_p)
            if want_stats:
                max_exc_t = torch.where(both_abs_m[:, None, None], viol.detach(), torch.zeros_like(viol)).amax()

        loss_smooth = zeros_p
        if self._n_high_e >= 3:
            r_hi = ratio_log[..., m_hi]
            d2_r = (r_hi[..., 2:] - 2.0 * r_hi[..., 1:-1] + r_hi[..., :-2]) / (self.du * self.du)
            viol_s = F.relu(d2_r.abs() - 0.35)
            m_s_em = m_pair[..., m_hi][..., 1:-1] if m_pair is not None else None
            loss_smooth = self._masked_mean_per_item(_huber_sq(viol_s, delta), m_s_em)

        if self._n_dis >= 2:
            m_dis = st["dis_mask"]
            r_dis = ratio_log[..., m_dis]
            d1_r = (r_dis[..., 1:] - r_dis[..., :-1]) / self.du
            viol_d1r = F.relu(d1_r.abs() - 0.20)
            m_d1r_em = (m_pair[..., m_dis][..., :-1] | m_pair[..., m_dis][..., 1:]) if m_pair is not None else None
            loss_smooth = loss_smooth + 0.5 * self._masked_mean_per_item(_huber_sq(viol_d1r, delta), m_d1r_em)

        loss_nubar = (loss_bound + 0.5 * loss_smooth).mean()
        return loss_nubar, (max_exc_t if want_stats else None)

    def _curvature_loss(
        self,
        log_sig: torch.Tensor,
        *,
        e_mask: torch.Tensor | None = None,
        want_stats: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Scale-invariant monotonicity + dead-zone curvature + 3rd-diff smoothness in log E."""
        st = self._get_dev_static(log_sig.device)
        du = self.du
        d1 = (log_sig[:, 1:] - log_sig[:, :-1]) / du
        d2 = (log_sig[:, 2:] - 2.0 * log_sig[:, 1:-1] + log_sig[:, :-2]) / (du * du)

        mono_viol = F.relu(-d1 - 0.05)
        hi_slope_viol = torch.where(
            st["dis_slope_mask"][None, :],
            F.relu(0.80 - d1) + F.relu(d1 - 1.12),
            torch.where(
                st["mid_slope_mask"][None, :],
                F.relu(0.20 - d1) + F.relu(d1 - 2.50),
                torch.zeros_like(d1),
            ),
        )
        curv_viol = F.relu(st["kappa_lo"][None, :] - d2) + F.relu(d2 - st["kappa_hi"][None, :])
        if self._has_d3:
            d3 = (d2[:, 1:] - d2[:, :-1]) / du
            d3_viol = torch.where(st["d3_mask"][None, :], F.relu(d3.abs() - st["d3_cap"][None, :]), torch.zeros_like(d3))
        else:
            d3_viol = torch.zeros_like(d2[:, :1])

        m_d1 = (e_mask[:, :-1] | e_mask[:, 1:]) if e_mask is not None else None
        m_d2 = e_mask[:, 1:-1] if e_mask is not None else None
        m_d3 = (e_mask[:, 1:-2] | e_mask[:, 2:-1]) if (e_mask is not None and self._has_d3) else None

        delta = float(self.cfg.t1_huber_delta)
        loss_mono = self._masked_mean(_huber_sq(mono_viol, delta), m_d1) + 0.5 * self._masked_mean(
            _huber_sq(hi_slope_viol, delta), m_d1
        )
        loss_curv = self._masked_mean(_huber_sq(curv_viol, delta), m_d2) + 0.15 * self._masked_mean(
            _huber_sq(d3_viol, delta), m_d3
        )
        total = loss_mono + loss_curv
        if not want_stats:
            return total, {}
        vals = torch.stack((loss_mono.detach(), loss_curv.detach(), (-d1).amax().detach(), d2.abs().amax().detach())).tolist()
        stats = dict(
            mono=float(vals[0]),
            curv=float(vals[1]),
            max_neg_slope=float(vals[2]),
            max_abs_d2=float(vals[3]),
        )
        return total, stats

    def _lfu_loss(
        self,
        log_sig_mu: torch.Tensor,
        log_sig_e: torch.Tensor,
        *,
        has_abs: bool,
        e_mask: torch.Tensor | None = None,
        want_stats: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """nu_mu <-> nu_e LFU consistency above E_min(m_mu) with exact m_mu^2/(E-E_thr)^2 slack."""
        dev = log_sig_mu.device
        st = self._get_dev_static(dev)
        diff = log_sig_mu - log_sig_e
        slack_lfu = st["lfu_slack_on_lfu"][None, :]
        m_lfu = st["lfu_e_mask"]
        delta = float(self.cfg.t1_huber_delta)

        if has_abs:
            viol_hi = F.relu(diff[:, m_lfu].abs() - slack_lfu)
            m_hi_em = e_mask[:, m_lfu] if e_mask is not None else None
            loss_hi = self._masked_mean(_huber_sq(viol_hi, delta), m_hi_em)
            if self._has_lfu_thr:
                m_thr = st["lfu_thr_mask"]
                viol_thr = F.relu(diff[:, m_thr] - 0.03)
                m_thr_em = e_mask[:, m_thr] if e_mask is not None else None
                loss_thr = self._masked_mean(_huber_sq(viol_thr, delta), m_thr_em)
            else:
                loss_thr = torch.zeros((), dtype=torch.float64, device=dev)
            loss = loss_hi + 0.5 * loss_thr
        else:
            m_off = st["lfu_align_mask"] if self._has_lfu_align else m_lfu
            offset = diff[:, m_off].mean(dim=1, keepdim=True)
            diff_aligned = diff - offset
            viol_hi = F.relu(diff_aligned[:, m_lfu].abs() - slack_lfu)
            m_hi_em = e_mask[:, m_lfu] if e_mask is not None else None
            loss = self._masked_mean(_huber_sq(viol_hi, delta), m_hi_em)

        if not want_stats:
            return loss, {}
        max_exc_t = viol_hi.amax().detach() if self._n_lfu_e > 0 else torch.zeros((), dtype=torch.float64, device=dev)
        vals = torch.stack((loss.detach(), max_exc_t)).tolist()
        return loss, dict(lfu_loss=float(vals[0]), lfu_max_exc=float(vals[1]))

    def _nubar_loss(
        self,
        log_sig_nu: torch.Tensor,
        log_sig_nubar: torch.Tensor,
        *,
        isospin_asym: float,
        has_abs: bool,
        e_mask: torch.Tensor | None = None,
        want_stats: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """nu <-> nubar helicity rate bounds (1/3 <= sigma_nubar/sigma_nu <= 3) + high-E ratio smoothness."""
        dev = log_sig_nu.device
        st = self._get_dev_static(dev)
        ratio_log = log_sig_nubar - log_sig_nu
        m_hi = st["high_e_mask"]
        delta = float(self.cfg.t1_huber_delta)
        loss_bound = torch.zeros((), dtype=torch.float64, device=dev)
        max_exc_t = torch.zeros((), dtype=torch.float64, device=dev)

        if has_abs and self._n_high_e > 0:
            slack_iso = 0.05 + 1.5 * float(isospin_asym)
            lo_b = math.log(1.0 / 3.0) - slack_iso
            hi_b = math.log(3.0) + slack_iso
            r_hi = ratio_log[:, m_hi]
            viol = F.relu(lo_b - r_hi) + F.relu(r_hi - hi_b)
            m_hi_em = e_mask[:, m_hi] if e_mask is not None else None
            loss_bound = self._masked_mean(_huber_sq(viol, delta), m_hi_em)
            if want_stats:
                max_exc_t = viol.amax().detach()

        loss_smooth = torch.zeros((), dtype=torch.float64, device=dev)
        if self._n_high_e >= 3:
            r_hi = ratio_log[:, m_hi]
            d2_r = (r_hi[:, 2:] - 2.0 * r_hi[:, 1:-1] + r_hi[:, :-2]) / (self.du * self.du)
            viol_s = F.relu(d2_r.abs() - 0.35)
            m_s_em = e_mask[:, m_hi][:, 1:-1] if e_mask is not None else None
            loss_smooth = self._masked_mean(_huber_sq(viol_s, delta), m_s_em)
        # High-E DIS ratio drift bound strictly for E >= 10.0 GeV (true QCD sea-quark drift |d1_r| ~ 0.03-0.08 << 0.20)
        if self._n_dis >= 2:
            m_dis = st["dis_mask"]
            r_dis = ratio_log[:, m_dis]
            d1_r = (r_dis[:, 1:] - r_dis[:, :-1]) / self.du
            viol_d1r = F.relu(d1_r.abs() - 0.20)
            m_d1r_em = (e_mask[:, m_dis][:, :-1] | e_mask[:, m_dis][:, 1:]) if e_mask is not None else None
            loss_smooth = loss_smooth + 0.5 * self._masked_mean(_huber_sq(viol_d1r, delta), m_d1r_em)

        total = loss_bound + 0.5 * loss_smooth
        if not want_stats:
            return total, {}
        vals = torch.stack((loss_bound.detach(), loss_smooth.detach(), max_exc_t)).tolist()
        return total, dict(
            nubar_bound=float(vals[0]),
            nubar_smooth=float(vals[1]),
            nubar_max_exc=float(vals[2]),
        )

    def compute_loss(
        self,
        c_model: nn.Module,
        zmap: nn.Module,
        *,
        step: int,
        channels_subset: Sequence[str] | None = None,
        return_by_region: bool = False,
        want_stats: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Evaluate differentiable T1 structural loss across vertices, interior, and extrapolated z'.

        Vectorizes all active channels into ONE batched ``prefix_h1`` + ``rate_head`` forward pass with
        cached ``B_perp`` and emits ZERO ``.item()`` GPU-CPU syncs when ``want_stats=False``.
        """
        dev = next(c_model.parameters()).device
        probes = sample_theory_z_probes(
            zmap,
            self.vertex_worlds,
            n_interior=self.cfg.t1_n_z_interior,
            n_extrap=self.cfg.t1_n_z_extrap,
            extrap_scale=self.cfg.t1_extrap_scale,
            detach_anchors=self.cfg.t1_detach_z,
            step=step,
            seed=self.cfg.seed + 101,
            device=dev,
        )
        z_all = probes["z_all"]
        if int(z_all.shape[0]) == 0:
            zero = torch.zeros((), dtype=torch.float64, device=dev)
            return zero, (dict(t1_total=0.0, t1_curv=0.0, t1_lfu=0.0, t1_nubar=0.0) if want_stats else {})

        use_ch = list(self.active_channels if channels_subset is None else channels_subset)
        needed = set(use_ch)
        for ch_a, ch_b, _ in self.lfu_pairs:
            if ch_a in needed or ch_b in needed:
                needed.add(ch_a)
                needed.add(ch_b)
        for ch_a, ch_b, _, _ in self.nubar_pairs:
            if ch_a in needed or ch_b in needed:
                needed.add(ch_a)
                needed.add(ch_b)
        eval_ch = [ch for ch in self.active_channels if ch in needed]
        if not eval_ch:
            zero = torch.zeros((), dtype=torch.float64, device=dev)
            return zero, (dict(t1_total=0.0, t1_curv=0.0, t1_lfu=0.0, t1_nubar=0.0) if want_stats else {})

        plan = self._get_eval_plan(c_model, eval_ch, dev)
        log_sig_all = self._eval_channels_log_sigma_batched(c_model, plan, z_all, dev)  # [N_ch, N_z, N_E]

        n_z_tot = int(z_all.shape[0])
        v_slice = probes["slices"].get("vertex", slice(0, 0))
        unsup_all = self._build_batched_unsupervised_mask(plan, n_z_tot, v_slice, dev)

        want_s = bool(want_stats) or bool(return_by_region)
        zero_t = torch.zeros((), dtype=torch.float64, device=dev)

        # 1. Curvature / monotonicity ONLY on has_abs_rate=True channels
        abs_idx_t = plan["abs_idx_t"]
        if abs_idx_t is not None:
            ls_abs = log_sig_all if len(plan["abs_idx"]) == len(eval_ch) else log_sig_all[abs_idx_t]
            em_abs = (
                None
                if unsup_all is None
                else (unsup_all if len(plan["abs_idx"]) == len(eval_ch) else unsup_all[abs_idx_t])
            )
            loss_curv, max_neg_slope_t, max_abs_d2_t = self._curvature_loss_batched(
                ls_abs, e_mask=em_abs, want_stats=want_s
            )
        else:
            loss_curv = zero_t
            max_neg_slope_t = zero_t if want_s else None
            max_abs_d2_t = zero_t if want_s else None

        # 2. Vectorized LFU across all active pairs
        loss_lfu, lfu_max_exc_t = self._lfu_loss_batched(
            log_sig_all, plan, e_mask_all=unsup_all, want_stats=want_s
        )

        # 3. Vectorized nu <-> nubar helicity & smoothness across all active pairs
        loss_nubar, nubar_max_exc_t = self._nubar_loss_batched(
            log_sig_all, plan, e_mask_all=unsup_all, want_stats=want_s
        )

        total = (
            float(self.cfg.t1_curv_weight) * loss_curv
            + float(self.cfg.t1_lfu_weight) * loss_lfu
            + float(self.cfg.t1_nubar_weight) * loss_nubar
        )
        if not want_s:
            return total, {}

        assert max_neg_slope_t is not None and max_abs_d2_t is not None
        assert lfu_max_exc_t is not None and nubar_max_exc_t is not None
        vals = torch.stack(
            (
                total.detach(),
                loss_curv.detach(),
                loss_lfu.detach(),
                loss_nubar.detach(),
                max_neg_slope_t,
                max_abs_d2_t,
                lfu_max_exc_t,
                nubar_max_exc_t,
            )
        ).tolist()
        metrics: dict[str, float] = dict(
            t1_total=float(vals[0]),
            t1_curv=float(vals[1]),
            t1_lfu=float(vals[2]),
            t1_nubar=float(vals[3]),
            t1_max_neg_slope=float(vals[4]),
            t1_max_abs_d2=float(vals[5]),
            t1_lfu_max_exc=float(vals[6]),
            t1_nubar_max_exc=float(vals[7]),
        )

        if return_by_region:
            with torch.no_grad():
                reg_keys: list[str] = []
                reg_vals: list[torch.Tensor] = []
                for rname, rsl in probes["slices"].items():
                    if rsl.stop <= rsl.start:
                        continue
                    ls_reg = log_sig_all[:, rsl, :]
                    if abs_idx_t is not None:
                        ls_reg_abs = ls_reg if len(plan["abs_idx"]) == len(eval_ch) else ls_reg[abs_idx_t]
                        rc, _, _ = self._curvature_loss_batched(ls_reg_abs, e_mask=None, want_stats=False)
                    else:
                        rc = zero_t
                    rl, _ = self._lfu_loss_batched(ls_reg, plan, e_mask_all=None, want_stats=False)
                    rn, _ = self._nubar_loss_batched(ls_reg, plan, e_mask_all=None, want_stats=False)
                    reg_keys.extend((f"t1_curv_{rname}", f"t1_lfu_{rname}", f"t1_nubar_{rname}"))
                    reg_vals.extend((rc, rl, rn))
                if reg_vals:
                    for rk, rv in zip(reg_keys, torch.stack(reg_vals).tolist()):
                        metrics[rk] = float(rv)

        return total, metrics


# ---------------------------------------------------------------------------
# Kinematics & Exact Finite-m_l PSD Cone Helpers (delegating to theory_constraints)
# ---------------------------------------------------------------------------
def extract_lepton_q_kinematics(
    initial_p4: np.ndarray,
    final_p4: np.ndarray,
    final_pdg: np.ndarray,
    slot_mask: np.ndarray,
    channel: str,
) -> dict[str, np.ndarray]:
    """Extract exact lab-frame (E_nu, q_mag, omega, Q2, is_cc, lep_p4, had_p4, had_mask, phi_q)."""
    proj, _ = CHANNELS[channel]
    cc_pdg = cc_lepton_pdg(proj)
    init = np.asarray(initial_p4, dtype=np.float64)
    p4 = np.asarray(final_p4, dtype=np.float64)
    pdg = np.asarray(final_pdg, dtype=np.int64)
    msk = np.asarray(slot_mask, dtype=bool)
    n, m_slots = p4.shape[:2]

    e_nu = init[:, 0, 0].copy()
    k_vec = np.zeros((n, 4), dtype=np.float64)
    k_vec[:, 0] = e_nu
    k_vec[:, 3] = e_nu

    is_cc_lep = msk & (pdg == int(cc_pdg)) if cc_pdg is not None else np.zeros_like(msk)
    is_nc_lep = msk & (pdg == int(proj))
    is_cc = np.any(is_cc_lep, axis=1)
    pmag = np.sqrt(np.maximum(np.sum(p4[..., 1:4] ** 2, axis=-1), 0.0))

    cand_lep = np.where(is_cc[:, None], is_cc_lep, is_nc_lep)
    has_lep = np.any(cand_lep, axis=1)
    score_lep = np.where(cand_lep, pmag, -1.0)
    lep_idx = np.argmax(score_lep, axis=1)
    ar = np.arange(n)
    lep_p4 = np.where(has_lep[:, None], p4[ar, lep_idx], 0.0)

    q4 = k_vec - lep_p4
    omega = q4[:, 0]
    q_mag = np.sqrt(np.maximum(np.sum(q4[:, 1:4] ** 2, axis=-1), 0.0))
    q2 = np.maximum(q_mag * q_mag - omega * omega, 0.0)
    lep_p = np.sqrt(np.maximum(np.sum(lep_p4[:, 1:4] ** 2, axis=-1), 0.0))
    cos_lep = np.divide(lep_p4[:, 3], lep_p, out=np.zeros(n, dtype=np.float64), where=lep_p > 1e-12)

    # All non-lepton final-state particles (hadrons + nuclear remnant)
    not_lep = msk & (np.arange(m_slots)[None, :] != lep_idx[:, None])
    had_mask_vis = not_lep & (np.abs(pdg) < 1000000000)
    has_had = np.any(had_mask_vis, axis=1) & has_lep & (q_mag > 1e-9)
    had_score = np.where(had_mask_vis, pmag, -1.0)
    had_idx = np.argmax(had_score, axis=1)
    had_p3 = np.where(has_had[:, None], p4[ar, had_idx, 1:4], 0.0)
    had_p4 = np.where(had_mask_vis[..., None], p4, 0.0)

    zq = np.divide(q4[:, 1:4], q_mag[:, None], out=np.tile([0.0, 0.0, 1.0], (n, 1)), where=(q_mag > 1e-9)[:, None])
    zb = np.tile([0.0, 0.0, 1.0], (n, 1))
    xq_raw = zb - np.sum(zb * zq, axis=1, keepdims=True) * zq
    xq_norm = np.linalg.norm(xq_raw, axis=1, keepdims=True)
    xq = np.divide(xq_raw, xq_norm, out=np.tile([1.0, 0.0, 0.0], (n, 1)), where=xq_norm > 1e-9)
    yq = np.cross(zq, xq)
    hx = np.sum(had_p3 * xq, axis=1)
    hy = np.sum(had_p3 * yq, axis=1)
    h_perp = np.hypot(hx, hy)
    phi_q = np.arctan2(hy, hx)
    valid_phi = has_had & (xq_norm[:, 0] > 1e-9) & (h_perp > 1e-6)

    return dict(
        e_nu=e_nu,
        q_mag=q_mag,
        omega=omega,
        q2=q2,
        is_cc=is_cc,
        has_lep=has_lep,
        lep_idx=lep_idx,
        lep_p4=lep_p4,
        had_p4=had_p4,
        had_mask=had_mask_vis,
        cos_lep=cos_lep,
        phi_q=phi_q,
        valid_phi=valid_phi,
    )


def compute_exact_energy_floor_np(
    q_mag: np.ndarray,
    omega: np.ndarray,
    lepton_mass: float,
    e_bank_min: float,
) -> np.ndarray:
    """Exact kinematic threshold E_lo(|q|, omega, m_l) respecting bank floor."""
    tc = _try_import_theory_constraints()
    if tc is not None:
        return np.asarray(
            tc["born_basis"].energy_floor(q_mag, omega, float(lepton_mass), e_bank_min=float(e_bank_min)),
            dtype=np.float64,
        )
    q = np.asarray(q_mag, dtype=np.float64)
    w = np.asarray(omega, dtype=np.float64)
    m2 = float(lepton_mass) * float(lepton_mass)
    diff = q - w
    with np.errstate(divide="ignore", invalid="ignore"):
        e_kin = np.where(diff > 1e-9, 0.5 * (q + w) + 0.5 * m2 / diff, np.inf)
    return np.maximum(e_kin, float(e_bank_min))


def exact_finite_ml_cone_envelope_torch(
    u: torch.Tensor,
    q_mag: torch.Tensor,
    omega: torch.Tensor,
    m_l: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact C^1 convex lower envelope ``(h_exact(u), dh_exact/du)`` for finite-m_l PSD cone K_exact.

    For any PSD 4x4 hadronic tensor W_{mu nu} >= 0 (including W_4, W_5 pion-pole and longitudinal
    terms), (C, B, A) in K_exact iff C >= 0 and A >= C * h_exact(B/C - b_0), where b_0 = -2 w c / Q^2
    and c = (Q^2 + m_l^2)/2 (0 false positives across all PSD tensors!).
    """
    q = q_mag.double()
    w = omega.double()
    ml = m_l.double()
    q2 = (q * q - w * w).clamp_min(1e-12)
    m2 = ml * ml
    c = 0.5 * (q2 + m2)

    a_plus = (c * q * q - c * c + w * c * q) / q2
    a_minus = (c * q * q - c * c - w * c * q) / q2

    is_tiny_m = m2 <= 1e-10 * q2
    m2_safe = torch.where(is_tiny_m, 1e-10 * q2, m2)
    c_safe = 0.5 * (q2 + m2_safe)
    a0 = (w * w * c_safe * c_safe) / (q2 * q2) - 0.5 * c_safe * q * q / q2
    k1 = -(w * c_safe) / q2
    k2 = c_safe / (2.0 * m2_safe)
    a_parab = a0 + k1 * u + k2 * u * u
    da_parab = k1 + 2.0 * k2 * u

    d = q * (1.0 - m2_safe / q2).abs()
    u1 = -q - d
    u2 = -q + d
    u3 = q - d
    u4 = q + d

    s1 = k1 + 2.0 * k2 * u1
    s2 = k1 + 2.0 * k2 * u2
    s3 = k1 + 2.0 * k2 * u3
    s4 = k1 + 2.0 * k2 * u4

    # Regime 1: m_l^2 <= 2 Q^2 (inner parabola arc survives between u2 and u3)
    h_small_m = a_parab
    dh_small_m = da_parab
    h_small_m = torch.where((u > u1) & (u <= -q), a_plus + s1 * (u + q), h_small_m)
    dh_small_m = torch.where((u > u1) & (u <= -q), s1, dh_small_m)
    h_small_m = torch.where((u > -q) & (u < u2), a_plus + s2 * (u + q), h_small_m)
    dh_small_m = torch.where((u > -q) & (u < u2), s2, dh_small_m)
    h_small_m = torch.where((u > u3) & (u <= q), a_minus + s3 * (u - q), h_small_m)
    dh_small_m = torch.where((u > u3) & (u <= q), s3, dh_small_m)
    h_small_m = torch.where((u > q) & (u < u4), a_minus + s4 * (u - q), h_small_m)
    dh_small_m = torch.where((u > q) & (u < u4), s4, dh_small_m)

    # Regime 2: m_l^2 > 2 Q^2 (inner arc replaced by straight chord between -|q| and +|q|)
    chord_slope = (a_minus - a_plus) / (2.0 * q).clamp_min(1e-12)
    chord = a_plus + chord_slope * (u + q)
    h_large_m = a_parab
    dh_large_m = da_parab
    h_large_m = torch.where((u > u1) & (u <= -q), a_plus + s1 * (u + q), h_large_m)
    dh_large_m = torch.where((u > u1) & (u <= -q), s1, dh_large_m)
    h_large_m = torch.where((u > -q) & (u <= q), chord, h_large_m)
    dh_large_m = torch.where((u > -q) & (u <= q), chord_slope, dh_large_m)
    h_large_m = torch.where((u > q) & (u < u4), a_minus + s4 * (u - q), h_large_m)
    dh_large_m = torch.where((u > q) & (u < u4), s4, dh_large_m)

    h_finite = torch.where(m2_safe <= 2.0 * q2, h_small_m, h_large_m)
    dh_finite = torch.where(m2_safe <= 2.0 * q2, dh_small_m, dh_large_m)

    # Exact m_l -> 0 conserved triangle lower hull
    c0 = 0.5 * q2
    a0_0 = (w * w * c0 * c0) / (q2 * q2) - 0.5 * c0 * q * q / q2
    s_l0 = (a0_0 - a_plus) / q.clamp_min(1e-12)
    s_r0 = (a_minus - a0_0) / q.clamp_min(1e-12)
    h_zero = torch.where(u <= 0.0, a0_0 + s_l0 * u, a0_0 + s_r0 * u)
    dh_zero = torch.where(u <= 0.0, s_l0, s_r0)
    h_zero = torch.where(
        u < -q,
        a_plus + 1e3 * (u + q).square() - 10.0 * (u + q),
        torch.where(u > q, a_minus + 1e3 * (u - q).square() + 10.0 * (u - q), h_zero),
    )
    dh_zero = torch.where(
        u < -q,
        2e3 * (u + q) - 10.0,
        torch.where(u > q, 2e3 * (u - q) + 10.0, dh_zero),
    )
    return torch.where(is_tiny_m, h_zero, h_finite), torch.where(is_tiny_m, dh_zero, dh_finite)


def exact_finite_ml_cone_penalty_torch(
    cba: torch.Tensor,
    cov_cba: torch.Tensor,
    q_mag: torch.Tensor,
    omega: torch.Tensor,
    m_l: torch.Tensor,
    *,
    margin: float = 0.5,
    huber_delta: float = 3.0,
    detach_sig: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Exact differentiable finite-m_l PSD cone one-sided hinge penalty on ``(C, B, A)``.

    Detaches ``std_g`` by default (``detach_sig=True``) to eliminate parabolic-arc
    denominator gaming / gradient sign flips, and enforces the exact massless upper
    edge ``A + (omega/2) B - (Q^2/4) C <= 0`` + side walls whenever ``m_l^2 <= 1e-10 Q^2``.
    """
    dev = cba.device
    C = cba[:, 0].double()
    B = cba[:, 1].double()
    A = cba[:, 2].double()
    cov64 = cov_cba.detach().to(dev).double()
    q = q_mag.to(dev).double()
    w = omega.to(dev).double()
    ml = m_l.to(dev).double()
    q2 = (q * q - w * w).clamp_min(1e-12)
    m2 = ml * ml
    is_tiny_m = m2 <= 1e-10 * q2
    c_val = 0.5 * (q2 + m2)
    b0 = -(2.0 * w * c_val) / q2

    std_C = cov64[:, 0, 0].clamp_min(1e-18).sqrt().detach()
    std_B = cov64[:, 1, 1].clamp_min(1e-18).sqrt().detach()
    std_A = cov64[:, 2, 2].clamp_min(1e-18).sqrt().detach()
    z_C = (-C) / std_C

    has_pos_c = C > 1e-9
    C_safe = torch.where(has_pos_c, C, torch.ones_like(C))
    u = torch.where(has_pos_c, B / C_safe - b0, torch.zeros_like(B))
    h_u, dh_du = exact_finite_ml_cone_envelope_torch(u, q, w, ml)
    grad_g = torch.stack([-(h_u - (u + b0) * dh_du), -dh_du, torch.ones_like(C)], dim=-1)
    var_g = torch.einsum("mi,mij,mj->m", grad_g, cov64, grad_g).clamp_min(1e-18)
    std_g = var_g.sqrt().detach() if detach_sig else var_g.sqrt()

    g_slack = A - C_safe * h_u
    z_env_pos = (-g_slack) / std_g
    # Exact C == 0 limit (e.g. pure axial pion-pole ray): requires B == 0 and A >= 0!
    z_env_zero = torch.maximum((-A) / std_A, B.abs() / std_B)
    z_env = torch.where(has_pos_c, z_env_pos, z_env_zero)
    z_max = torch.maximum(z_C, z_env)

    # Exact massless (m_l == 0, e.g. NC) closed 3-ray triangle upper face & side walls:
    #   upper: A + (w/2) B - (Q^2/4) C <= 0  (inactive for finite m_l where W_4 allows A -> +inf)
    #   lo:    (-w - q) C - B <= 0
    #   hi:    B - (-w + q) C <= 0
    if bool(is_tiny_m.any()):
        u_viol = A + 0.5 * w * B - 0.25 * q2 * C
        grad_u = torch.stack([-0.25 * q2, 0.5 * w, torch.ones_like(C)], dim=-1)
        std_u = torch.einsum("mi,mij,mj->m", grad_u, cov64, grad_u).clamp_min(1e-18).sqrt().detach()
        z_upper = u_viol / std_u

        xm = -w - q
        grad_lo = torch.stack([xm, -torch.ones_like(C), torch.zeros_like(C)], dim=-1)
        std_lo = torch.einsum("mi,mij,mj->m", grad_lo, cov64, grad_lo).clamp_min(1e-18).sqrt().detach()
        z_lo = (xm * C - B) / std_lo

        xp = -w + q
        grad_hi = torch.stack([-xp, torch.ones_like(C), torch.zeros_like(C)], dim=-1)
        std_hi = torch.einsum("mi,mij,mj->m", grad_hi, cov64, grad_hi).clamp_min(1e-18).sqrt().detach()
        z_hi = (B - xp * C) / std_hi

        z_massless = torch.maximum(z_upper, torch.maximum(z_lo, z_hi))
        z_max = torch.where(is_tiny_m, torch.maximum(z_max, z_massless), z_max)

    hinge = F.relu(z_max - float(margin))
    loss = _huber_sq(hinge, float(huber_delta)).mean()
    return loss, dict(
        cone_loss=float(loss.detach().item()),
        cone_viol_frac=float((z_max.detach() > 3.0).double().mean().item()),
        cone_max_z=float(z_max.detach().amax().item()) if z_max.numel() else 0.0,
    )


def four_point_born_annihilator_weights(energies: torch.Tensor) -> torch.Tensor:
    """Exact 4-point Full-Born annihilator weights ``w [..., 4]`` with ``sum w E^{-t} = 0`` (t=0,1,2)."""
    tc = _try_import_theory_constraints()
    if tc is not None:
        return tc["twin_stencil"].four_point_born_weights(energies)
    e = energies.double().clamp_min(1e-9)
    x = 1.0 / e
    diff = x.unsqueeze(-1) - x.unsqueeze(-2)
    eye = torch.eye(x.shape[-1], dtype=torch.bool, device=x.device)
    diff_off = torch.where(eye, torch.ones_like(diff), diff)
    w_raw = 1.0 / diff_off.prod(dim=-1)
    w = w_raw / torch.linalg.vector_norm(w_raw, dim=-1, keepdim=True).clamp_min(1e-300)
    sign = torch.where(w[..., -1:] >= 0.0, torch.ones_like(w[..., -1:]), -torch.ones_like(w[..., -1:]))
    return w * sign


def canonical_rule_perm(rows: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """Training-canonical K91 order rule: independent slots sorted by descending CM |p|,
    then descending mass, then ascending class index; dependent closure slot (n - 1) last.
    """
    p = rows["p"].double()
    m = rows["slot_mask"].bool()
    n = m.sum(dim=1)
    bsz, m_slots = p.shape[:2]
    dev = p.device
    ar = torch.arange(bsz, device=dev)
    last = torch.zeros_like(m)
    has_any = n > 0
    last[ar[has_any], (n[has_any] - 1).clamp(0, m_slots - 1)] = True

    pm = torch.linalg.vector_norm(p[..., 1:4], dim=-1)
    mass = (p[..., 0].square() - pm.square()).clamp_min(0.0).sqrt()
    cls = rows["classes"].long().double()

    big = 1e6
    key = torch.where(m & ~last, -pm * 1e6, torch.full_like(pm, big * 1e6 + 1.0))
    key = torch.where(last, torch.full_like(pm, big * 1e6), key)

    order = torch.argsort(cls, dim=1, stable=True)
    order = order.gather(1, torch.argsort(-mass.gather(1, order), dim=1, stable=True))
    order = order.gather(1, torch.argsort(key.gather(1, order), dim=1, stable=True))
    return order


def apply_slot_perm(rows: Mapping[str, torch.Tensor], perm: torch.Tensor) -> dict[str, torch.Tensor]:
    """Gather all slot-indexed fields in ``rows`` according to ``perm [B, M]`` and update ``lep_slot``."""
    m_slots = int(perm.shape[1])
    bsz = int(perm.shape[0])
    out = dict(rows)
    slot_names = (
        "classes",
        "slot_mask",
        "modes",
        "variable",
        "fixed_mass",
        "fixed_mass64",
        "mass_lower",
        "reference",
        "p",
        "p_true",
    )
    for k_name in slot_names:
        v = rows.get(k_name)
        if torch.is_tensor(v) and v.ndim >= 2 and int(v.shape[0]) == bsz and int(v.shape[1]) == m_slots:
            idx = perm.view(*perm.shape, *([1] * (v.ndim - 2))).expand_as(v)
            out[k_name] = torch.gather(v, 1, idx)
    if "lep_slot" in rows and torch.is_tensor(rows["lep_slot"]):
        inv = torch.argsort(perm, dim=1)
        ls = rows["lep_slot"].long().clamp(0, m_slots - 1)
        out["lep_slot"] = inv[torch.arange(bsz, device=perm.device), ls].to(rows["lep_slot"].dtype)
        if "lead" in rows:
            out["lead"] = out["lep_slot"].long() == 0
    return out


# ---------------------------------------------------------------------------
# Fallback BornFree operator (used ONLY when nutmeg.theory
# is not yet on the branch; uses exact anchor covariance + exact finite-m_l cone)
# ---------------------------------------------------------------------------
def _legendre_basis_np(u: np.ndarray, k_max: int) -> np.ndarray:
    u_c = np.clip(np.asarray(u, dtype=np.float64), -1.0, 1.0)
    n = int(u_c.shape[0])
    p = np.zeros((n, k_max + 1), dtype=np.float64)
    p[:, 0] = 1.0
    if k_max >= 1:
        p[:, 1] = u_c
    for k in range(1, k_max):
        p[:, k + 1] = ((2 * k + 1) * u_c * p[:, k] - k * p[:, k - 1]) / float(k + 1)
    return p


@dataclass
class _FallbackCellSpec:
    cell_idx: np.ndarray
    cell_key: tuple[int, int, bool]
    e_lo: float
    e_hi: float
    q_mean: float
    omega_mean: float
    m_l: float
    eta: float
    is_cc: bool
    m0_cell: float
    p_mat: np.ndarray
    pi_perp: np.ndarray
    b_map: np.ndarray
    sigma_perp_inv: np.ndarray
    cov_cba: np.ndarray
    e_bins: np.ndarray


def build_fallback_born_cells(
    kin: Mapping[str, np.ndarray],
    w_anchor: np.ndarray,
    *,
    channel: str,
    e_lo: float,
    e_hi: float,
    k_max: int = 6,
    min_cell_events: int = 40,
    q_step: float = 0.25,
    w_step: float = 0.15,
    n_quad: int = 48,
) -> list[_FallbackCellSpec]:
    """Build anchor-fixed adaptive (|q|, omega, is_cc) Full-Born cells matching #15 exact math."""
    e_nu = np.asarray(kin["e_nu"], dtype=np.float64)
    q_mag = np.asarray(kin["q_mag"], dtype=np.float64)
    omega = np.asarray(kin["omega"], dtype=np.float64)
    is_cc = np.asarray(kin["is_cc"], dtype=bool)
    has_lep = np.asarray(kin["has_lep"], dtype=bool)
    w0 = np.asarray(w_anchor, dtype=np.float64)
    n_tot = max(int(len(e_nu)), 1)

    m_lep_cc = channel_lepton_mass(channel)
    eta = channel_eta(channel)
    gx, gw = np.polynomial.legendre.leggauss(int(n_quad))

    specs: list[_FallbackCellSpec] = []
    for cc_flag in (True, False):
        ml = m_lep_cc if cc_flag else 0.0
        elig = has_lep & (is_cc == cc_flag) & (q_mag > omega + 1e-4) & (e_nu >= e_lo) & (e_nu < e_hi)
        idx_all = np.flatnonzero(elig)
        if idx_all.size < min_cell_events:
            continue

        iq = np.floor(q_mag[idx_all] / float(q_step)).astype(np.int64)
        iw = np.floor(omega[idx_all] / float(w_step)).astype(np.int64)
        keys = iq * 100000 + iw
        uniq, inv = np.unique(keys, return_inverse=True)

        for ui_pos, _ in enumerate(uniq):
            loc = idx_all[inv == ui_pos]
            if loc.size < min_cell_events:
                continue
            iq_v = int(iq[inv == ui_pos][0])
            iw_v = int(iw[inv == ui_pos][0])
            q_lo_c, q_hi_c = iq_v * float(q_step), (iq_v + 1) * float(q_step)
            w_lo_c, w_hi_c = iw_v * float(w_step), (iw_v + 1) * float(w_step)

            corners_q = np.array([q_lo_c, q_hi_c, q_lo_c, q_hi_c], dtype=np.float64)
            corners_w = np.array([w_lo_c, w_lo_c, w_hi_c, w_hi_c], dtype=np.float64)
            valid_c = corners_q > corners_w + 1e-4
            if not np.any(valid_c):
                continue
            e_thr_c = compute_exact_energy_floor_np(corners_q[valid_c], corners_w[valid_c], ml, e_lo)
            e_cell_lo = max(float(e_lo), 1.05 * float(np.max(e_thr_c)))
            if not math.isfinite(e_cell_lo) or e_cell_lo >= float(e_hi) * 0.72:
                continue

            open_loc = loc[e_nu[loc] >= e_cell_lo]
            if open_loc.size < min_cell_events:
                continue

            lu_lo = math.log(e_cell_lo)
            lu_hi = math.log(float(e_hi))
            u_ev = 2.0 * (np.log(e_nu[open_loc]) - lu_lo) / (lu_hi - lu_lo) - 1.0
            p_mat = _legendre_basis_np(u_ev, k_max)

            # Exact analytic flat-flux Born span D_{kt} = int_{e_cell_lo}^{e_hi} E^{-t} P_k(u) dE / (e_hi - e_lo)
            e_q = 0.5 * (float(e_hi) - e_cell_lo) * gx + 0.5 * (float(e_hi) + e_cell_lo)
            w_q = 0.5 * (float(e_hi) - e_cell_lo) * gw / max(float(e_hi) - float(e_lo), 1e-12)
            u_q = 2.0 * (np.log(e_q) - lu_lo) / (lu_hi - lu_lo) - 1.0
            p_q = _legendre_basis_np(u_q, k_max)
            e_pow = np.stack([np.ones_like(e_q), 1.0 / e_q, 1.0 / (e_q * e_q)], axis=1)
            d_mat = p_q.T @ (w_q[:, None] * e_pow)

            q_full, r_full = np.linalg.qr(d_mat, mode="complete")
            if min(r_full.shape) < 3 or np.min(np.abs(np.diag(r_full[:3, :3]))) < 1e-12:
                continue
            pi_perp = q_full[:, 3:].T

            # Exact Bessel-corrected outer-anchor covariance Sigma_c = (sum Y_i Y_i^T - N M0 M0^T) / (N (N - 1)) (#15!)
            z_ev = (w0[open_loc, None] * p_mat) / float(n_tot)
            m0 = np.sum(z_ev, axis=0, keepdims=True)
            bessel = float(n_tot) / float(max(n_tot - 1, 1))
            cov_m = ((z_ev.T @ z_ev) - (m0.T @ m0) / float(n_tot)) * bessel
            tr_m = max(float(np.trace(cov_m)) / (k_max + 1), 1e-18)
            cov_m_reg = cov_m + 1e-3 * tr_m * np.eye(k_max + 1, dtype=np.float64)
            cov_m_inv = np.linalg.pinv(cov_m_reg, rcond=1e-7)

            # Exact block-diagonal orthogonal covariance Q_perp^T [bessel * (1/N^2) sum w0^2 P P^T] Q_perp (#15!)
            cov_perp = pi_perp @ ((z_ev.T @ z_ev) * bessel) @ pi_perp.T
            tr_p = max(float(np.trace(cov_perp)) / max(cov_perp.shape[0], 1), 1e-18)
            sigma_perp_inv = np.linalg.pinv(cov_perp + 1e-3 * tr_p * np.eye(cov_perp.shape[0]), rcond=1e-7)

            gram = d_mat.T @ cov_m_inv @ d_mat
            if np.linalg.cond(gram) > 1e10:
                continue
            cov_cba = np.linalg.inv(gram)
            b_map = cov_cba @ (d_mat.T @ cov_m_inv)

            # Event-weighted cell mean (bar_q, bar_omega) per #15 recommendation!
            w_sub = np.maximum(w0[open_loc], 0.0)
            w_sum = float(w_sub.sum())
            if w_sum <= 1e-18:
                continue
            q_mean = float(np.sum(w_sub * q_mag[open_loc]) / w_sum)
            w_mean = float(np.sum(w_sub * omega[open_loc]) / w_sum)
            if q_mean <= w_mean + 1e-4:
                continue

            e_bins = np.clip(((u_ev + 1.0) * 2.0).astype(np.int64), 0, 3)
            specs.append(
                _FallbackCellSpec(
                    cell_idx=open_loc,
                    cell_key=(iq_v, iw_v, cc_flag),
                    e_lo=e_cell_lo,
                    e_hi=float(e_hi),
                    q_mean=q_mean,
                    omega_mean=w_mean,
                    m_l=ml,
                    eta=eta,
                    is_cc=cc_flag,
                    m0_cell=w_sum / float(n_tot),
                    p_mat=p_mat,
                    pi_perp=pi_perp,
                    b_map=b_map,
                    sigma_perp_inv=sigma_perp_inv,
                    cov_cba=cov_cba,
                    e_bins=e_bins,
                )
            )
    return specs


def evaluate_born_and_cone_on_weights(
    weights: torch.Tensor,
    born_obj: Any,
    *,
    born_weight: float = 1.0,
    cone_weight: float = 1.0,
    cone_margin: float = 0.5,
    huber_delta: float = 3.0,
    normalize_cell_mass: bool = True,
) -> tuple[torch.Tensor, dict[str, float], dict[str, Any]]:
    """Differentiable Full-Born + Exact Finite-m_l Positivity Cone loss.

    Accepts EITHER a ``nutmeg.theory.born_basis.BornFreeMultiChannel``
    instance OR a fallback ``list[_FallbackCellSpec]``. Returns ``(loss, metrics, cba_bundle)``.

    When ``normalize_cell_mass=True`` (default), single-channel Born residuals and the
    single-channel Positivity Cone use cell-mass-normalized moments
    ``hat_M_c = m_{c,0} * (sum_{i in c} w_i P(u_i)) / (sum_{i in c} w_i)`` to eliminate
    fixed-covariance mass-shrinkage gaming, while ``cba_bundle["cba"]`` ALWAYS stores
    unnormalized ``(C, B, A)`` so cross-channel LFU and Charge-Symmetry penalties preserve
    true relative channel amplitudes.
    """
    dev = weights.device
    tc = _try_import_theory_constraints()

    # Path A: Primary nutmeg.theory.BornFreeMultiChannel
    if tc is not None and isinstance(born_obj, tc["born_basis"].BornFreeMultiChannel):
        if int(born_obj.n_cells) == 0:
            zero = torch.zeros((), dtype=torch.float64, device=dev)
            return zero, dict(born_chi2_dof=0.0, cone_loss=0.0, cone_viol_frac=0.0, n_cells=0), {}
        has_norm_kw = "normalize_cell_mass" in inspect.signature(born_obj.whitened_residual).parameters
        if has_norm_kw:
            res_w = born_obj.whitened_residual(
                weights, residual_mode="unpaired", normalize_cell_mass=bool(normalize_cell_mass)
            )
            cba_cone, cov_cba = born_obj.extract_cba(weights, normalize_cell_mass=bool(normalize_cell_mass))
            cba_raw, _ = (
                born_obj.extract_cba(weights, normalize_cell_mass=False)
                if normalize_cell_mass
                else (cba_cone, cov_cba)
            )
        else:
            if normalize_cell_mass and hasattr(born_obj, "idx") and hasattr(born_obj, "cell_of_idx"):
                w64 = weights.to(device=born_obj.device, dtype=torch.float64)
                cid = born_obj.cell_of_idx
                w_in = w64[born_obj.idx]
                w_cell = torch.zeros((born_obj.n_cells,), dtype=torch.float64, device=born_obj.device).index_add(
                    0, cid, w_in
                )
                m0_cell = (
                    born_obj.cell_mass_anchor
                    if hasattr(born_obj, "cell_mass_anchor")
                    else born_obj.M_anchor[:, 0]
                )
                scale_in = (m0_cell[cid] * float(born_obj.n_norm)) / w_cell[cid].clamp_min(1e-300)
                w_single = w64.clone()
                w_single[born_obj.idx] = w_in * scale_in
            else:
                w_single = weights
            res_w = born_obj.whitened_residual(w_single, residual_mode="unpaired")
            cba_cone, cov_cba = born_obj.extract_cba(w_single)
            cba_raw, _ = born_obj.extract_cba(weights) if normalize_cell_mass else (cba_cone, cov_cba)

        born_chi2_dof = res_w.square().mean()
        loss_born = _huber_sq(F.relu(born_chi2_dof - 1.0), float(huber_delta))

        loss_cone, cone_st = tc["positivity_cone"].positivity_cone_penalty(
            cba_cone,
            cov_cba,
            born_obj.cell_q,
            born_obj.cell_w,
            born_obj.cell_m_l,
            born_obj.cell_eta,
            margin=float(cone_margin),
            huber_delta=float(huber_delta),
            reduction="mean",
        )
        total = float(born_weight) * loss_born + float(cone_weight) * loss_cone
        metrics = dict(
            born_chi2_dof=float(born_chi2_dof.detach().item()),
            born_loss=float(loss_born.detach().item()),
            cone_loss=float(loss_cone.detach().item()),
            cone_viol_frac=float(cone_st.get("frac_viol_3sd", 0.0)),
            n_cells=int(born_obj.n_cells),
        )
        cba_bundle = dict(kind="tc", op=born_obj, cba=cba_raw, cba_cone=cba_cone, cov_cba=cov_cba)
        return total, metrics, cba_bundle

    # Path B: Exact self-contained fallback
    cells: Sequence[_FallbackCellSpec] = born_obj
    n_tot = float(max(int(weights.shape[0]), 1))
    if not cells:
        zero = torch.zeros((), dtype=torch.float64, device=dev)
        return zero, dict(born_chi2_dof=0.0, cone_loss=0.0, cone_viol_frac=0.0, n_cells=0), {}

    born_chi2_sum = torch.zeros((), dtype=torch.float64, device=dev)
    born_dof = 0
    cba_raw_list: list[torch.Tensor] = []
    cba_cone_list: list[torch.Tensor] = []
    cov_list: list[torch.Tensor] = []
    q_list, w_list, ml_list = [], [], []
    key_to_idx: dict[tuple[int, int, bool], int] = {}

    for ci, cell in enumerate(cells):
        idx_t = torch.as_tensor(cell.cell_idx, dtype=torch.long, device=dev)
        w_c = weights[idx_t].double()
        p_t = torch.as_tensor(cell.p_mat, dtype=torch.float64, device=dev)
        m_ck_raw = (w_c[:, None] * p_t).sum(dim=0) / n_tot
        if normalize_cell_mass:
            w_c_sum = w_c.sum().clamp_min(1e-300)
            m_ck_single = m_ck_raw * ((float(cell.m0_cell) * n_tot) / w_c_sum)
        else:
            m_ck_single = m_ck_raw

        pi_t = torch.as_tensor(cell.pi_perp, dtype=torch.float64, device=dev)
        sig_inv = torch.as_tensor(cell.sigma_perp_inv, dtype=torch.float64, device=dev)
        res_perp = pi_t @ m_ck_single
        born_chi2_sum = born_chi2_sum + (res_perp @ sig_inv) @ res_perp
        born_dof += int(res_perp.numel())

        b_t = torch.as_tensor(cell.b_map, dtype=torch.float64, device=dev)
        cba_raw_list.append(b_t @ m_ck_raw)
        cba_cone_list.append(b_t @ m_ck_single)
        cov_list.append(torch.as_tensor(cell.cov_cba, dtype=torch.float64, device=dev))
        q_list.append(cell.q_mean)
        w_list.append(cell.omega_mean)
        ml_list.append(cell.m_l)
        key_to_idx[cell.cell_key] = ci

    cba_raw_all = torch.stack(cba_raw_list, dim=0)
    cba_cone_all = torch.stack(cba_cone_list, dim=0)
    cov_all = torch.stack(cov_list, dim=0)
    q_t = torch.tensor(q_list, dtype=torch.float64, device=dev)
    w_t = torch.tensor(w_list, dtype=torch.float64, device=dev)
    ml_t = torch.tensor(ml_list, dtype=torch.float64, device=dev)

    born_per_dof = born_chi2_sum / float(max(born_dof, 1))
    loss_born = _huber_sq(F.relu(born_per_dof - 1.0), float(huber_delta))
    loss_cone, cone_st = exact_finite_ml_cone_penalty_torch(
        cba_cone_all, cov_all, q_t, w_t, ml_t, margin=float(cone_margin), huber_delta=float(huber_delta)
    )
    total = float(born_weight) * loss_born + float(cone_weight) * loss_cone
    metrics = dict(
        born_chi2_dof=float(born_per_dof.detach().item()),
        born_loss=float(loss_born.detach().item()),
        cone_loss=float(loss_cone.detach().item()),
        cone_viol_frac=float(cone_st["cone_viol_frac"]),
        n_cells=int(len(cells)),
    )
    cba_bundle = dict(
        kind="fallback",
        cba=cba_raw_all,
        cba_cone=cba_cone_all,
        cov_cba=cov_all,
        q_t=q_t,
        w_t=w_t,
        ml_t=ml_t,
        key_to_idx=key_to_idx,
    )
    return total, metrics, cba_bundle


def evaluate_az_n3_on_weights(
    weights: torch.Tensor,
    kin: Mapping[str, np.ndarray],
    *,
    anchor_weights: torch.Tensor | None = None,
    harmonics: Sequence[int] = (3, 4),
    huber_delta: float = 4.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """T4: Soft suppression of unphysical q-frame azimuthal n >= 3 harmonics (cos n phi, sin n phi).

    Uses strictly fixed ``anchor_weights`` (defaulting to uniform ``1/N``) for the variance
    denominator ``var0`` so gradients are exact and immune to ``curvar`` denominator gaming!
    """
    dev = weights.device
    tc = _try_import_theory_constraints()
    if tc is not None and "had_p4" in kin and "had_mask" in kin:
        loss, st = tc["multichan_priors"].azimuthal_harmonic_penalty(
            torch.as_tensor(kin["e_nu"], dtype=torch.float64, device=dev),
            torch.as_tensor(kin["lep_p4"], dtype=torch.float64, device=dev),
            torch.as_tensor(kin["had_p4"], dtype=torch.float64, device=dev),
            torch.as_tensor(kin["had_mask"], dtype=torch.bool, device=dev),
            event_weights=weights,
            orders=tuple(int(h) for h in harmonics),
            q_mag=torch.as_tensor(kin["q_mag"], dtype=torch.float64, device=dev),
            omega=torch.as_tensor(kin["omega"], dtype=torch.float64, device=dev),
            reduction="mean",
        )
        per_order = st.get("per_order") or {}
        chi2_sum = sum(float(v.get("chi2", 0.0)) for v in per_order.values())
        dof_sum = sum(int(v.get("dof", 0)) for v in per_order.values())
        n_cells = int(st.get("n_cells", 0))
        n_ev_valid = (
            int(np.asarray(kin["valid_phi"], dtype=bool).sum())
            if "valid_phi" in kin
            else int(len(kin["e_nu"]))
        )
        return loss.double(), dict(
            az_chi2_dof=(chi2_sum / float(dof_sum)) if dof_sum > 0 else 0.0,
            az_loss=float(loss.detach().item()),
            az_n_valid=n_ev_valid if n_cells > 0 else 0,
            az_n_cells=n_cells,
        )

    v_idx = np.flatnonzero(np.asarray(kin["valid_phi"], dtype=bool))
    if v_idx.size < 32:
        zero = torch.zeros((), dtype=torch.float64, device=dev)
        return zero, dict(az_chi2_dof=0.0, az_loss=0.0, az_n_valid=int(v_idx.size))

    idx_t = torch.as_tensor(v_idx, dtype=torch.long, device=dev)
    w_v = weights[idx_t].double()
    w_norm = w_v / w_v.sum().clamp_min(1e-300)
    if anchor_weights is not None:
        w0_v = anchor_weights[idx_t].detach().double().clamp_min(0.0)
        w0_norm = w0_v / w0_v.sum().clamp_min(1e-300)
    else:
        w0_norm = torch.full_like(w_v, 1.0 / float(v_idx.size))
    phi_t = torch.as_tensor(np.asarray(kin["phi_q"], dtype=np.float64)[v_idx], dtype=torch.float64, device=dev)

    z2_terms: list[torch.Tensor] = []
    for n_h in harmonics:
        ang = float(int(n_h)) * phi_t
        for trig in (torch.cos(ang), torch.sin(ang)):
            m_val = (w_norm * trig).sum()
            mu0 = (w0_norm * trig).sum()
            var0 = ((w0_norm * w0_norm) * (trig - mu0).square()).sum().clamp_min(1e-12)
            z2_terms.append((m_val * m_val) / var0)

    chi2_dof = torch.stack(z2_terms).mean()
    loss = _huber_sq(F.relu(chi2_dof - 1.0), float(huber_delta))
    return loss, dict(
        az_chi2_dof=float(chi2_dof.detach().item()),
        az_loss=float(loss.detach().item()),
        az_n_valid=int(v_idx.size),
    )


def _clip_event_leverage(g_lp: torch.Tensor, *, leverage_clip: float = 5.0) -> torch.Tensor:
    """Clip extreme per-event leverage tails WITHOUT within-cell averaging (preserves azimuthal gradients)."""
    g_out = g_lp.double()
    if g_out.numel() == 0 or float(leverage_clip) <= 0.0:
        return g_out
    nz = g_out.abs()
    pos = nz[nz > 0]
    if pos.numel() > 0:
        cap = float(leverage_clip) * torch.quantile(pos, 0.95).clamp_min(1e-12)
        g_out = g_out.clamp(-cap, cap)
    return g_out


def route_event_score_gradients(
    g_lp: torch.Tensor,
    born_obj: Any,
    *,
    routing: str,
    leverage_clip: float = 5.0,
) -> torch.Tensor:
    """Apply selectable gradient-routing / debiasing to per-event log-p backprop weights ``g_lp [N]``."""
    g = g_lp.double()
    if g.numel() == 0:
        return g
    if routing == "decoupled_rate_lepton":
        return torch.zeros_like(g)
    if routing == "naive":
        return g
    # "within_cell_centered": homogenize leverage within each (cell, E-bin) and clip extreme tails
    # so within-cell hadron weight spread is NEVER incentivized to collapse (cures WPN4_s0!).
    g_out = g.clone()
    if hasattr(born_obj, "idx") and hasattr(born_obj, "cell_of_idx") and hasattr(born_obj, "u_i"):
        idx_all = born_obj.idx.to(g.device)
        if int(idx_all.numel()) > 0:
            n_eb = 8
            eb = ((born_obj.u_i.to(g.device) + 1.0) * (0.5 * n_eb)).floor().long().clamp(0, n_eb - 1)
            key = born_obj.cell_of_idx.to(g.device) * n_eb + eb
            n_keys = int(born_obj.n_cells) * n_eb
            s_val = torch.zeros(n_keys, dtype=torch.float64, device=g.device)
            s_cnt = torch.zeros(n_keys, dtype=torch.float64, device=g.device)
            s_val.index_add_(0, key, g_out[idx_all])
            s_cnt.index_add_(0, key, torch.ones_like(g_out[idx_all]))
            mean_k = s_val / s_cnt.clamp_min(1.0)
            g_out[idx_all] = mean_k[key]
    elif isinstance(born_obj, list):
        for cell in born_obj:
            idx_t = torch.as_tensor(cell.cell_idx, dtype=torch.long, device=g.device)
            eb_t = torch.as_tensor(cell.e_bins, dtype=torch.long, device=g.device)
            for b_id in range(4):
                m = eb_t == b_id
                if int(m.sum().item()) > 1:
                    sub_idx = idx_t[m]
                    g_out[sub_idx] = g_out[sub_idx].mean()
    return _clip_event_leverage(g_out, leverage_clip=leverage_clip)


def _eval_log_sigma_respecting_abs_rate(
    c_model: nn.Module,
    channel: str,
    e_t: torch.Tensor,
    z_or_rows: Any,
    *,
    use_rate_head: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate ``(log_sigma_tot, sigma_tot)`` strictly bypassing ``c_model.rate_head`` when ``not use_rate_head``.

    Guarantees exact zero value contribution and exact zero gradient on ``C.rate_head`` for
    normalized-only banks (``has_abs_rate=False``, e.g. ``run_nogibuu``) across both single-z'
    pool queries (``z_p [zdim]``, ``e_t [N]``) and batched row dicts (``rows_d``, ``e_t [B]``).
    """
    is_single_z_1d_e = torch.is_tensor(z_or_rows) and z_or_rows.ndim == 1 and e_t.ndim == 1
    if use_rate_head or getattr(c_model, "rate_head", None) is None:
        if is_single_z_1d_e:
            lsig, sig = c_model.predict_log_sigma_tot(channel, e_t[None, :], z_or_rows.unsqueeze(0))
            return lsig[0].double(), sig[0].double()
        lsig, sig = c_model.predict_log_sigma_tot(channel, e_t, z_or_rows)
        return lsig.double(), sig.double()

    if is_single_z_1d_e:
        h1 = c_model.prefix_h1(channel, z_or_rows.unsqueeze(0))
        e_in = e_t[None, :]
    else:
        h1 = c_model.prefix_h1(channel, z_or_rows)
        e_in = e_t

    rh_sv = c_model.rate_head
    try:
        c_model.rate_head = None
        lsig, sig = c_model._log_sigma_from_h1(channel, h1, e_in)
    finally:
        c_model.rate_head = rh_sv

    if is_single_z_1d_e:
        return lsig[0].double(), sig[0].double()
    return lsig.double(), sig.double()


# ---------------------------------------------------------------------------
# Auxiliary EMA Pool Sampler & Exact Log-Density Evaluator (for T2 & T4)
# ---------------------------------------------------------------------------
@contextlib.contextmanager
def safe_cuda_multinomial_ctx():
    """Branchless guard for torch.multinomial during out-of-hull sampling.

    Valid rows (all finite, >=0, positive sum) are passed untouched (100% bitwise identical).
    Degenerate out-of-hull rows (e.g. lo >= hi -> mass=-inf -> softmax=NaN in mol_distances)
    substitute a [1, 0, ...] fallback instead of poisoning the CUDA context with an unrecoverable
    device-side assert; downstream finite/support/ledger filters still reject those events.
    """
    orig = torch.multinomial

    def _guarded(input_t, num_samples, replacement=False, *, generator=None, out=None):
        if input_t.is_cuda and input_t.ndim == 2 and num_samples == 1:
            bad = (~torch.isfinite(input_t)).any(dim=-1) | (input_t < 0).any(dim=-1) | (input_t.sum(dim=-1) <= 0)
            fallback = torch.zeros_like(input_t)
            fallback[:, 0] = 1.0
            safe_in = torch.where(bad.unsqueeze(-1), fallback, input_t)
            return orig(safe_in, num_samples, replacement=replacement, generator=generator, out=out)
        return orig(input_t, num_samples, replacement=replacement, generator=generator, out=out)

    torch.multinomial = _guarded
    try:
        yield
    finally:
        torch.multinomial = orig


class TheoryPoolCache:
    """Periodic EMA-drawn unweighted event pool cache for continuous-z' interior probes (T2/T4)."""

    def __init__(
        self,
        cfg: TheoryRegularizerConfig,
        registry: Mapping[str, Any],
        active_channels: Sequence[str],
        c_model: nn.Module | None = None,
    ):
        self.cfg = cfg
        self.registry = registry
        self.active_channels = list(active_channels)
        self.ch_has_abs_rate = resolve_channel_has_abs_rate(registry, self.active_channels, c_model=c_model)
        # T4-only (azimuthal harmonics) is 100% flux-independent; T2 Born/Cone requires flux-free worlds!
        if cfg.has_mode("interior_born_cone"):
            self.vertex_worlds = collect_born_eligible_worlds(
                registry, has_abs_rate=any(self.ch_has_abs_rate.values())
            )
        else:
            self.vertex_worlds = collect_trained_vertex_worlds(registry)
        self.channels = [ch for ch in cfg.t2_channels if ch in set(self.active_channels)]
        if not self.channels:
            self.channels = list(self.active_channels[: min(2, len(self.active_channels))])
        self.last_refresh_step: int = -10**9
        self.entries: list[dict[str, Any]] = []

    def needs_refresh(self, step: int) -> bool:
        return (not self.entries) or (int(step) - self.last_refresh_step >= int(self.cfg.t2_pool_refresh_every))

    @staticmethod
    def _make_initial_rows_for_energies(
        channel: str,
        tbl,
        e_draws: np.ndarray,
        z_vec_cpu: torch.Tensor,
        ndial: int,
    ) -> dict[str, torch.Tensor]:
        proj, tgt = CHANNELS[channel]
        spec = TARGET_INFO[tgt]
        mt = float(spec.mass)
        e_f64 = np.asarray(e_draws, dtype=np.float64)
        bsz = int(len(e_f64))

        ip4 = np.zeros((bsz, 2, 4), dtype=np.float32)
        ip4[:, 0, 0] = e_f64.astype(np.float32)
        ip4[:, 0, 3] = e_f64.astype(np.float32)
        ip4[:, 1, 0] = np.float32(mt)
        ip4_t = torch.from_numpy(ip4)
        pf64 = ip4_t.double()

        # Match topo76.rows_with_s exact initial-state contract (beam [B, 4], P [B, 4], kmag [B], scalars [B, 2]).
        beam64 = pf64[:, 0, :]
        p_tot64 = pf64.sum(dim=1)
        w64 = (p_tot64[:, 0].square() - p_tot64[:, 1:].square().sum(dim=-1)).clamp_min(1e-12).sqrt()
        basis = np.broadcast_to(np.eye(3, dtype=np.float64)[None, :, :], (bsz, 3, 3)).copy()

        from nutmeg._runtime._brc.full_event_cm_brc_stage_a import brc_kmag
        from nutmeg._runtime._brc.full_event_cm_invariants_first import scalar_context

        kmag_t = brc_kmag(beam64, p_tot64, w64).float()
        scal_t = scalar_context(pf64[:, 0, 0], w64).float()
        if scal_t.ndim != 2 or int(scal_t.shape[1]) != 2:
            raise ValueError(f"Expected 2-col scalar_context(E_beam, W), got shape {tuple(scal_t.shape)}")

        init_pdg = np.tile(np.array([int(proj), int(tgt)], dtype=np.int64), (bsz, 1))
        init_cls = tbl.initial_classes.detach().cpu().long().unsqueeze(0).expand(bsz, 2).clone()
        init_m = np.tile(np.array([0.0, mt], dtype=np.float32), (bsz, 1))
        init_mask = np.ones((bsz, 2), dtype=bool)
        mg = int(getattr(tbl, "slot_cap", 33))

        z_f = z_vec_cpu.detach().cpu().float().view(1, 1, -1).expand(bsz, 1, -1).clone()
        return dict(
            initial_p4=ip4_t,
            initial_pdg=torch.from_numpy(init_pdg),
            initial_species_id=init_cls,
            initial_masses=torch.from_numpy(init_m),
            initial_mask=torch.from_numpy(init_mask),
            W=w64.float(),
            P=p_tot64.float(),
            basis=torch.from_numpy(basis.astype(np.float32)),
            beam=beam64.float(),
            kmag=kmag_t,
            projectile_index=torch.zeros(bsz, dtype=torch.long),
            scalars=scal_t,
            classes=torch.zeros((bsz, mg), dtype=torch.long),
            modes=torch.zeros((bsz, mg), dtype=torch.long),
            slot_mask=torch.zeros((bsz, mg), dtype=torch.bool),
            variable=torch.zeros((bsz, mg), dtype=torch.bool),
            p=torch.zeros((bsz, mg, 4), dtype=torch.float32),
            zp_world=torch.full((bsz,), -1, dtype=torch.long),
            zp_dial=torch.zeros((bsz, 1, int(ndial)), dtype=torch.float32),
            zp_free=z_f,
            zp_sfac=torch.zeros(bsz, dtype=torch.float64),
        )

    @torch.no_grad()
    def sample_channel_pool(
        self,
        channel: str,
        z_vec: torch.Tensor,
        *,
        c_model,
        k_model,
        context,
        zmap,
        k_trainer,
        ucat: dict[str, Any],
        device: torch.device,
        n_events: int,
        seed: int,
        e_lo: float | None = None,
        e_hi: float | None = None,
    ) -> dict[str, Any] | None:
        """Draw ``n_events`` unweighted flat-E events at ``(channel, z_vec)`` preserving exact K91 tree."""
        import bld63
        import topo76
        from eval24 import to_lab
        from night_draws.support import signed_mass_margin

        from .kinematics import (
            build_sampled_rows_multichan,
            k_compile_policy,
            pack_k_encoded,
            set_lepton_chart,
        )

        tbl = c_model.reactions[channel]
        ndial = int(getattr(zmap, "ndial", 0))
        rng = np.random.default_rng(int(seed))
        eff_lo = float(self.cfg.e_lo if e_lo is None else e_lo)
        eff_hi = float(self.cfg.e_hi if e_hi is None else e_hi)
        e_draws = rng.uniform(eff_lo, eff_hi - 1e-4, size=int(n_events))
        # Decouple high-throughput no_grad sampling chunk (default 16384 -> ~10x faster on A100!)
        # from memory-safe backward scoring chunk (default 512)!
        sample_chunk = max(1, min(int(n_events), int(self.cfg.t2_sample_chunk)))
        score_chunk = max(1, int(self.cfg.t2_score_chunk))
        mg = int(getattr(tbl, "slot_cap", 33))

        proxy_tbl = ucat["proxy_class"].to(device).long()
        pdg_tbl = ucat["pdg"].to(device).long()
        q_tbl = ucat["q"].to(device).long()
        slot_keys = (
            "classes",
            "slot_mask",
            "modes",
            "variable",
            "fixed_mass",
            "fixed_mass64",
            "mass_lower",
            "reference",
            "p",
            "p_true",
        )
        keep_keys = (
            "P",
            "W",
            "basis",
            "beam",
            "initial_mask",
            "initial_masses",
            "initial_p4",
            "initial_pdg",
            "initial_species_id",
            "kmag",
            "lep_ok",
            "lep_slot",
            "projectile_index",
            "scalars",
            "classes",
            "slot_mask",
            "modes",
            "variable",
            "fixed_mass",
            "fixed_mass64",
            "mass_lower",
            "reference",
        )

        p4_parts, pdg_parts, mask_parts, init_parts = [], [], [], []
        packed_chunks: list[dict[str, torch.Tensor]] = []

        with k_compile_policy(k_model, eager=True), safe_cuda_multinomial_ctx():
            for off in range(0, int(n_events), sample_chunk):
                end = min(off + sample_chunk, int(n_events))
                rows_cpu = self._make_initial_rows_for_energies(channel, tbl, e_draws[off:end], z_vec, ndial)
                rows_d = _to_device(rows_cpu, device)
                bsz = int(len(rows_d["W"]))
                gen = torch.Generator(device=device).manual_seed(int(seed) + off * 17 + 3)

                init_d = topo76.init_features(rows_d)
                for kk in ("zp_world", "zp_dial", "zp_free"):
                    init_d[kk] = rows_d[kk]
                with c_model.reaction(channel):
                    top = c_model.sample(init_d, gen, free_s=False)

                live = (~top["dead"].bool()).nonzero().flatten()
                if len(live) == 0:
                    continue
                before = {kk: vv[live] for kk, vv in rows_d.items() if torch.is_tensor(vv) and vv.ndim and len(vv) == bsz}
                created = {kk: vv[live] for kk, vv in top.items() if torch.is_tensor(vv) and vv.ndim and len(vv) == bsz}
                phys_d = build_sampled_rows_multichan(tbl, ucat, channel, before, created, Mg=mg)

                n_slots = phys_d["slot_mask"].sum(1)
                mask_d = phys_d["slot_mask"].bool()
                min_m_d = torch.where(
                    phys_d["variable"].bool(), phys_d["mass_lower"].double(), phys_d["fixed_mass64"].double()
                )
                w_avail_d = phys_d["W"].double() - (min_m_d * mask_d.double()).sum(1)
                good_n = (n_slots >= 2) & (w_avail_d > 1e-5)
                if not bool(good_n.all()):
                    keep_g = good_n.nonzero().flatten()
                    if len(keep_g) == 0:
                        continue
                    phys_d = {
                        kk: vv[keep_g]
                        for kk, vv in phys_d.items()
                        if torch.is_tensor(vv) and vv.ndim and len(vv) == len(n_slots)
                    }
                    n_slots = n_slots[keep_g]

                m_max = int(n_slots.max().item())
                phys_m = dict(phys_d)
                for sk in slot_keys:
                    if sk in phys_m and phys_m[sk].ndim >= 2 and phys_m[sk].shape[1] >= m_max:
                        phys_m[sk] = phys_m[sk][:, :m_max].contiguous()

                set_lepton_chart(ucat, channel, device)
                physical_cls = phys_m["classes"].long()
                mask = phys_m["slot_mask"].bool()
                bt_proxy = dict(phys_m, classes=proxy_tbl[physical_cls].to(phys_m["classes"].dtype))
                enc = pack_k_encoded(context(channel, tbl, phys_m), phys_m, zmap)

                g_k = [torch.Generator(device=device).manual_seed(int(seed) + off * 31 + 100 + i) for i in range(3)]
                chart = k_trainer.C.chart(bt_proxy, m_max)
                p_cm, st = k_model.sample(enc, chart, g_k[0], g_k[1], gen_c63=g_k[2])

                b_cur = int(len(p_cm))
                n = mask.sum(1)
                ar = torch.arange(b_cur, device=device)
                perm = st["c63_perm"].long()
                safe = perm.clamp(0, m_max - 1)
                placed = torch.arange(m_max, device=device)[None].expand(b_cur, m_max)
                roster = (perm.sort(1).values == placed).all(1) & (perm[ar, n - 1] == n - 1)
                cls = physical_cls.gather(1, safe)
                pdg = pdg_tbl[cls].masked_fill(~mask, 0)
                remm = p_cm[ar, n - 1].double()
                var_last = phys_m["variable"].gather(1, safe).bool()[ar, n - 1]
                floor_last = phys_m["mass_lower"].gather(1, safe).double()[ar, n - 1]
                support = (~var_last | (signed_mass_margin(remm, floor_last) > 0)) & (remm[:, 0] > 0)
                finite = (torch.isfinite(p_cm).all(2) | ~mask).all(1)
                positive = ((p_cm[..., 0] > 0) | ~mask).all(1)
                ledger = (q_tbl[cls] * mask[..., None]).sum(1)
                ledger_ok = (ledger == tbl.init_tensor.to(device)[None]).all(1)
                p_lab = to_lab(p_cm.double(), phys_m["P"].double(), phys_m["basis"].double()).masked_fill(
                    ~mask[..., None], 0.0
                )
                lab_close = (p_lab.sum(1) - phys_m["initial_p4"].double().sum(1)).abs().amax(1) <= 1e-6
                valid = (
                    ~st["fail"].bool()
                    & finite
                    & positive
                    & roster
                    & support
                    & ledger_ok
                    & lab_close
                    & (st["vm_exhausted"] <= 0)
                ).nonzero().flatten()
                if len(valid) == 0:
                    continue

                p4_parts.append(p_lab[valid].cpu().numpy())
                pdg_parts.append(pdg[valid].cpu().numpy())
                mask_parts.append(mask[valid].cpu().numpy())
                init_parts.append(phys_m["initial_p4"][valid].double().cpu().numpy())

                p_cm_v = p_cm[valid].double()
                perm_v = safe[valid]
                p_canon = torch.zeros_like(p_cm_v)
                p_canon.scatter_(1, perm_v.unsqueeze(-1).expand_as(p_cm_v), p_cm_v)

                packed: dict[str, torch.Tensor] = {}
                for kk in keep_keys:
                    t = phys_m[kk][valid].detach().cpu()
                    if kk in slot_keys and t.ndim >= 2 and t.shape[1] < mg:
                        pad_shape = list(t.shape)
                        pad_shape[1] = mg - t.shape[1]
                        t = torch.cat((t, torch.zeros(pad_shape, dtype=t.dtype)), dim=1)
                    packed[kk] = t
                pc = p_canon.detach().cpu()
                p63 = p_cm_v.detach().cpu()
                pm = perm_v.detach().cpu().long()
                if pc.shape[1] < mg:
                    pad_p = torch.zeros((pc.shape[0], mg - pc.shape[1], 4), dtype=pc.dtype)
                    pc = torch.cat((pc, pad_p), dim=1)
                    p63 = torch.cat((p63, pad_p.clone()), dim=1)
                    tail_idx = torch.arange(pm.shape[1], mg, dtype=torch.long)[None, :].expand(pm.shape[0], -1)
                    pm = torch.cat((pm, tail_idx), dim=1)
                packed["p"] = pc
                packed["p_c63"] = p63
                packed["c63_perm"] = pm
                packed_chunks.append(packed)

        if not packed_chunks:
            return None

        rows_all = {kk: torch.cat([ch_d[kk] for ch_d in packed_chunks], dim=0) for kk in packed_chunks[0]}
        m_out = max(a.shape[1] for a in p4_parts)

        def _pad_cat(arrs, fill=0):
            res = []
            for arr in arrs:
                if arr.shape[1] < m_out:
                    pw = [(0, 0), (0, m_out - arr.shape[1])] + [(0, 0)] * (arr.ndim - 2)
                    arr = np.pad(arr, pw, constant_values=fill)
                res.append(arr)
            return np.concatenate(res, axis=0)

        p4_all = _pad_cat(p4_parts, 0.0)
        pdg_all = _pad_cat(pdg_parts, 0)
        mask_all = _pad_cat(mask_parts, False)
        init_all = np.concatenate(init_parts, axis=0)

        n_tot = int(rows_all["W"].shape[0])
        proxy_cpu = ucat["proxy_class"].long().cpu()
        geo_chunks = []
        chunk_slices: list[slice] = []
        for off in range(0, n_tot, score_chunk):
            end = min(off + score_chunk, n_tot)
            r_sub = {kk: vv[off:end] for kk, vv in rows_all.items()}
            b = end - off
            mb = int(r_sub["slot_mask"].sum(1).max())
            set_lepton_chart(ucat, channel, "cpu")
            physical = r_sub["classes"][:, :mb].long()
            perm = r_sub["c63_perm"][:, :mb].long().clamp(0, mb - 1)
            pr = {
                kk: (vv[:, :mb] if (kk in bld63.SLOT_KEYS and vv.ndim >= 2 and vv.shape[1] >= mb) else vv)
                for kk, vv in r_sub.items()
                if kk not in ("p_c63", "c63_perm")
            }
            pr["classes"] = proxy_cpu[physical].to(r_sub["classes"].dtype)
            for sk in bld63.SLOT_KEYS:
                if sk in pr and sk != "p":
                    v = pr[sk]
                    ix = perm.view(perm.shape + (1,) * (v.dim() - 2)).expand_as(v)
                    pr[sk] = v.gather(1, ix)
            pr["p"] = r_sub["p_c63"][:, :mb].double()
            if "lep_slot" in pr:
                inv = torch.argsort(perm, 1)
                ls = r_sub["lep_slot"].long().clamp(0, mb - 1)
                pr["lep_slot"] = inv.gather(1, ls[:, None])[:, 0].to(r_sub["lep_slot"].dtype)
            pr["g61_top"] = torch.zeros((b, 1), dtype=torch.int64)
            pr["g61_sub"] = torch.zeros((b, 1), dtype=torch.int64)
            pr["o63_perm"] = perm
            geo = k_trainer.GF.geometry(
                pr, mb, k_trainer.C.rule_of("O65B"), k_trainer.C.switch_of("O65B")
            )
            phys = dict(pr, classes=physical.gather(1, perm).to(r_sub["classes"].dtype))
            geo_chunks.append((r_sub, phys, geo))
            chunk_slices.append(slice(off, end))

        kin = extract_lepton_q_kinematics(init_all, p4_all, pdg_all, mask_all, channel)
        return dict(
            channel=channel,
            z_anchor=z_vec.detach().cpu().clone(),
            n_events=n_tot,
            geo_chunks=geo_chunks,
            chunk_slices=chunk_slices,
            kin=kin,
            e_nu=torch.from_numpy(kin["e_nu"].astype(np.float64)),
        )

    @staticmethod
    def eval_single_chunk_conditional_logp(
        channel: str,
        r_sub: Mapping[str, torch.Tensor],
        phys: Mapping[str, torch.Tensor],
        geo: Mapping[str, Any],
        z_vec: torch.Tensor,
        *,
        c_model,
        k_model,
        context,
        zmap,
        ucat: dict[str, Any],
        device: torch.device,
        include_k_grad: bool,
        include_c_grad: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Score exact conditional ``log p(x_i | E_i, channel, z') = -nll_{C,list} - nll_K`` (``zp_sfac = 0``) on 1 chunk."""
        from .kinematics import k_compile_policy, pack_k_encoded, set_lepton_chart

        tbl = c_model.reactions[channel]
        ndial = int(getattr(zmap, "ndial", 0))
        zdim = int(z_vec.numel())
        set_lepton_chart(ucat, channel, device)
        rows_d = _to_device(r_sub, device)
        phys_d = _to_device(phys, device)
        geo_d = _to_device(geo, device)
        bsz = int(rows_d["W"].shape[0])

        rows_d["zp_world"] = torch.full((bsz,), -1, dtype=torch.long, device=device)
        rows_d["zp_dial"] = torch.zeros((bsz, 1, ndial), dtype=torch.float32, device=device)
        rows_d["zp_free"] = z_vec.view(1, 1, zdim).expand(bsz, 1, zdim)
        rows_d["zp_sfac"] = torch.zeros((bsz,), dtype=torch.float64, device=device)

        with k_compile_policy(k_model, eager=True):
            if include_k_grad:
                enc = pack_k_encoded(context(channel, tbl, phys_d), rows_d, zmap)
                _, k_out = k_model.nll(enc, geo_d, aux=0.0)
                knll = (k_out["nll59"] if "nll59" in k_out else -k_out["lp_split"].sum(1)).double()
            else:
                with torch.no_grad():
                    enc = pack_k_encoded(context(channel, tbl, phys_d), rows_d, zmap)
                    _, k_out = k_model.nll(enc, geo_d, aux=0.0)
                    knll = (k_out["nll59"] if "nll59" in k_out else -k_out["lp_split"].sum(1)).double()

        if include_c_grad:
            cnll, c_info = c_model.fast_score_channel(channel, rows_d, node_worlds=None, want_mds_cache=False)
            cnll_d = cnll.double()
        else:
            with torch.no_grad():
                cnll, c_info = c_model.fast_score_channel(channel, rows_d, node_worlds=None, want_mds_cache=False)
                cnll_d = cnll.double()

        ok = geo_d["row_ok"].bool() & torch.isfinite(knll) & torch.isfinite(cnll_d) & ~c_info["masked_truth"]
        lp = torch.where(ok, -(knll + cnll_d), torch.zeros_like(knll))
        return lp, ok

    def eval_pool_conditional_logp_nograd(
        self,
        channel: str,
        geo_chunks: Sequence[tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor]]],
        z_vec: torch.Tensor,
        *,
        c_model,
        k_model,
        context,
        zmap,
        ucat: dict[str, Any],
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lp_parts, ok_parts = [], []
        with torch.no_grad():
            for r_sub, phys, geo in geo_chunks:
                lp, ok = self.eval_single_chunk_conditional_logp(
                    channel,
                    r_sub,
                    phys,
                    geo,
                    z_vec,
                    c_model=c_model,
                    k_model=k_model,
                    context=context,
                    zmap=zmap,
                    ucat=ucat,
                    device=device,
                    include_k_grad=False,
                    include_c_grad=False,
                )
                lp_parts.append(lp)
                ok_parts.append(ok)
        return torch.cat(lp_parts, dim=0), torch.cat(ok_parts, dim=0)

    def refresh(
        self,
        step: int,
        *,
        network: nn.ModuleDict,
        ema,
        k_trainer,
        ucat: dict[str, Any],
        device: torch.device,
        rank: int = 0,
    ) -> None:
        """Refresh EMA-drawn auxiliary continuous-z' pools and precompute anchor Born operators."""
        c_model = network["composition"]
        k_model = network["kinematics"]
        context = network["context"]
        zmap = network["zmap"]
        tc = _try_import_theory_constraints()

        was_train = network.training
        network.eval()
        backup = ema.swap_into(network) if ema is not None else None
        try:
            # Ensure >= t2_extrap_frac (default 50%) out-of-hull extrapolated z' probes in [t2_extrap_lo, t2_extrap_hi]!
            n_tot_p = max(1, int(self.cfg.t2_n_probes))
            n_ext = min(n_tot_p, int(math.ceil(float(self.cfg.t2_extrap_frac) * n_tot_p)))
            if float(self.cfg.t2_extrap_frac) > 0.0 and n_ext == 0:
                n_ext = 1
            n_int = max(0, n_tot_p - n_ext)
            probes = sample_theory_z_probes(
                zmap,
                self.vertex_worlds,
                n_interior=n_int,
                n_extrap=n_ext,
                extrap_min_scale=self.cfg.t2_extrap_lo,
                extrap_scale=self.cfg.t2_extrap_hi,
                detach_anchors=True,
                step=step,
                seed=self.cfg.seed + 503 + int(rank) * 1009,
                device=device,
            )
            # Keep interior + extrapolated recipes (fallback to vertex if only 1 world)
            non_vert_recipes = [r for r in probes["recipes"] if r.region != "vertex"]
            if not non_vert_recipes:
                non_vert_recipes = probes["recipes"][: max(1, int(self.cfg.t2_n_probes))]

            new_entries: list[dict[str, Any]] = []
            worlds_reg = list(self.registry.get("worlds", []))
            for p_i, rec in enumerate(non_vert_recipes):
                z_p = rec.eval_z(zmap, device, detach=True)
                for ch_i, ch in enumerate(self.channels):
                    use_rh = bool(self.ch_has_abs_rate.get(ch, False))
                    e_lo_p, e_hi_p = float(self.cfg.e_lo), float(self.cfg.e_hi)
                    if (not use_rh) and worlds_reg:
                        if 0 <= int(rec.world_a) < len(worlds_reg) and 0 <= int(rec.world_b) < len(worlds_reg):
                            lo_a, hi_a = world_born_energy_support(
                                worlds_reg[int(rec.world_a)],
                                default_e_lo=self.cfg.e_lo,
                                default_e_hi=self.cfg.e_hi,
                                has_abs_rate=False,
                            )
                            lo_b, hi_b = world_born_energy_support(
                                worlds_reg[int(rec.world_b)],
                                default_e_lo=self.cfg.e_lo,
                                default_e_hi=self.cfg.e_hi,
                                has_abs_rate=False,
                            )
                            cand_lo, cand_hi = max(lo_a, lo_b), min(hi_a, hi_b)
                            if cand_hi > cand_lo + 0.5:
                                e_lo_p, e_hi_p = cand_lo, cand_hi

                    pool = self.sample_channel_pool(
                        ch,
                        z_p,
                        c_model=c_model,
                        k_model=k_model,
                        context=context,
                        zmap=zmap,
                        k_trainer=k_trainer,
                        ucat=ucat,
                        device=device,
                        n_events=int(self.cfg.t2_pool_size),
                        seed=self.cfg.seed + step * 97 + p_i * 31 + ch_i * 13 + int(rank) * 7919,
                        e_lo=e_lo_p,
                        e_hi=e_hi_p,
                    )
                    if pool is None:
                        continue
                    lp0, ok0 = self.eval_pool_conditional_logp_nograd(
                        ch,
                        pool["geo_chunks"],
                        z_p,
                        c_model=c_model,
                        k_model=k_model,
                        context=context,
                        zmap=zmap,
                        ucat=ucat,
                        device=device,
                    )
                    e_t = pool["e_nu"].to(device)
                    with torch.no_grad():
                        _, sig0 = _eval_log_sigma_respecting_abs_rate(
                            c_model, ch, e_t, z_p, use_rate_head=use_rh
                        )
                        sig0_t = torch.where(ok0, sig0, torch.zeros_like(sig0))
                        # On normalized-only banks (has_abs_rate=False), C.s_head outputs PDF p_C(E) with mean ~0.11,
                        # so rescale by a fixed anchor constant to mean=1.0 (keeps BornFreeMultiChannel sum(bw) == N_cell
                        # while remaining 100% invariant under normalize_cell_mass=True and profile_scale=True!).
                        if (not use_rh) and bool(ok0.any()):
                            sig_scale = 1.0 / max(float(sig0_t[ok0].mean().item()), 1e-12)
                        else:
                            sig_scale = 1.0
                        sig0_t = sig0_t * float(sig_scale)
                        sig0_np = sig0_t.cpu().numpy()

                    proj, _ = CHANNELS[ch]
                    if tc is not None:
                        born_obj = tc["born_basis"].BornFreeMultiChannel(
                            pool["kin"]["e_nu"],
                            pool["kin"]["q_mag"],
                            pool["kin"]["omega"],
                            proj_pdg=int(proj),
                            target_A=channel_target_a(ch),
                            is_cc=pool["kin"]["is_cc"],
                            flux="flat",
                            base_weights=sig0_np,
                            k_max=int(self.cfg.t2_k_max),
                            dq_fine=float(self.cfg.t2_dq_fine),
                            dw_fine=float(self.cfg.t2_dw_fine),
                            parent_factor=int(self.cfg.t2_parent_factor),
                            n_min=float(self.cfg.t2_born_n_min),
                            e_min=float(e_lo_p),
                            e_max=float(e_hi_p),
                            mode="rate_coupled",
                            allow_high_e_beyond_9_gev=bool(self.cfg.allow_high_e_beyond_9_gev),
                            device=device,
                        )
                        n_cells_built = int(born_obj.n_cells)
                    else:
                        born_obj = build_fallback_born_cells(
                            pool["kin"],
                            sig0_np,
                            channel=ch,
                            e_lo=e_lo_p,
                            e_hi=e_hi_p,
                            k_max=int(self.cfg.t2_k_max),
                            min_cell_events=max(10, int(round(self.cfg.t2_born_n_min))),
                            q_step=float(self.cfg.t2_dq_fine),
                            w_step=float(self.cfg.t2_dw_fine),
                        )
                        n_cells_built = int(len(born_obj))

                    if n_cells_built == 0:
                        warnings.warn(
                            f"T2 BornFree operator built 0 active cells for ch={ch} region={rec.region} "
                            f"(n_events={pool['n_events']}, n_min={self.cfg.t2_born_n_min}, "
                            f"dq_fine={self.cfg.t2_dq_fine}, dw_fine={self.cfg.t2_dw_fine}); "
                            "increase t2_pool_size or relax t2_born_n_min / dq_fine / dw_fine.",
                            RuntimeWarning,
                            stacklevel=2,
                        )

                    pool["logp0_cond"] = lp0.detach().cpu()
                    pool["ok0"] = ok0.detach().cpu()
                    pool["sig0_anchor"] = sig0_t.detach().cpu()
                    pool["sig_scale"] = float(sig_scale)
                    pool["n_cells"] = n_cells_built
                    pool["born_obj"] = born_obj
                    pool["probe_idx"] = p_i
                    pool["recipe"] = rec
                    pool["is_extrap"] = rec.region == "extrap"
                    new_entries.append(pool)
            self.entries = new_entries
            self.last_refresh_step = int(step)
        finally:
            if backup is not None:
                ema.restore_from(network, backup)
            if was_train:
                network.train()


# ---------------------------------------------------------------------------
# T3: Binning-Free 4-Point Full-Born Twin Stencil on Real Mini-Batch Events
# ---------------------------------------------------------------------------
def _boost_z_torch(p: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    g = 1.0 / torch.sqrt((1.0 - beta * beta).clamp_min(1e-12))
    out = p.clone()
    out[..., 0] = g[:, None] * (p[..., 0] - beta[:, None] * p[..., 3])
    out[..., 3] = g[:, None] * (p[..., 3] - beta[:, None] * p[..., 0])
    return out


def _rodrigues_np(axis: np.ndarray, ang: np.ndarray) -> np.ndarray:
    a = axis / np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-15)
    k_mat = np.zeros((len(a), 3, 3), dtype=np.float64)
    k_mat[:, 0, 1], k_mat[:, 0, 2] = -a[:, 2], a[:, 1]
    k_mat[:, 1, 0], k_mat[:, 1, 2] = a[:, 2], -a[:, 0]
    k_mat[:, 2, 0], k_mat[:, 2, 1] = -a[:, 1], a[:, 0]
    s = np.sin(ang)[:, None, None]
    c = np.cos(ang)[:, None, None]
    return np.eye(3, dtype=np.float64)[None] + s * k_mat + (1.0 - c) * (k_mat @ k_mat)


def _make_lab_twin_np(
    e_old: np.ndarray,
    lep: np.ndarray,
    had: np.ndarray,
    e_new: np.ndarray,
    *,
    apply_pi_mirror: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact lab-frame twin rotation (+ optional pi-mirror about q_hat) preserving |q|, omega, Q2, W."""
    tc = _try_import_theory_constraints()
    if tc is not None:
        l2, h2, v = tc["twin_stencil"].rotate_event_to_energy(e_old, lep, had, e_new)
        if apply_pi_mirror:
            h2 = tc["twin_stencil"].mirror_event_about_q(e_new, l2, h2)
        return np.asarray(l2, dtype=np.float64), np.asarray(h2, dtype=np.float64), np.asarray(v, dtype=bool)

    e_old = np.asarray(e_old, dtype=np.float64)
    e_new = np.asarray(e_new, dtype=np.float64)
    n = len(e_old)
    k_old = np.zeros((n, 4), dtype=np.float64)
    k_old[:, 0] = e_old
    k_old[:, 3] = e_old
    q = k_old - lep
    qm = np.linalg.norm(q[:, 1:], axis=1)
    w = q[:, 0]
    q2 = qm * qm - w * w
    m2 = np.maximum(lep[:, 0] ** 2 - np.sum(lep[:, 1:] ** 2, axis=1), 0.0)

    cos_new = np.divide(w + 0.5 * (q2 + m2) / np.maximum(e_new, 1e-12), qm, out=np.full(n, 2.0), where=qm > 1e-9)
    qh = np.divide(q[:, 1:], qm[:, None], out=np.tile([0.0, 0.0, 1.0], (n, 1)), where=(qm > 1e-9)[:, None])
    cos_old = np.clip(qh[:, 2], -1.0, 1.0)
    axis = np.cross(np.tile([0.0, 0.0, 1.0], (n, 1)), qh)
    an = np.linalg.norm(axis, axis=1)
    valid = (cos_new <= 1.0 - 1e-12) & (cos_new >= -1.0 + 1e-12) & (an > 1e-10) & (e_new > w) & (qm > 1e-9)
    ang = np.arccos(np.clip(cos_new, -1.0, 1.0)) - np.arccos(cos_old)
    axis_safe = np.where(an[:, None] > 1e-10, axis, np.tile([1.0, 0.0, 0.0], (n, 1)))
    rot = _rodrigues_np(axis_safe, np.where(valid, ang, 0.0))

    had_rot = had.copy()
    had_rot[..., 1:] = np.einsum("nij,nmj->nmi", rot, had[..., 1:])
    q2_vec = np.einsum("nij,nj->ni", rot, q[:, 1:])

    if apply_pi_mirror:
        rot_pi = _rodrigues_np(q2_vec, np.full(n, math.pi, dtype=np.float64))
        had_rot[..., 1:] = np.einsum("nij,nmj->nmi", rot_pi, had_rot[..., 1:])

    lep2 = np.empty_like(lep)
    lep2[:, 0] = e_new - w
    lep2[:, 1:] = -q2_vec
    lep2[:, 3] += e_new
    lep2 = np.where(valid[:, None], lep2, lep)
    had_rot = np.where(valid[:, None, None], had_rot, had)
    return lep2, had_rot, valid


def compute_twin_stencil_loss_from_log_sigma(
    log_sigma_plus: torch.Tensor,
    log_sigma_minus: torch.Tensor | None,
    energies: torch.Tensor,
    *,
    density_measure: str = "d_q_omega",
    huber_delta: float = 0.5,
    tail_quantile: float = 0.85,
    extrap_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Scale-invariant normalized 4-point Full-Born Twin Stencil loss with Huber + quantile tail-gating.

    When ``density_measure == "lips"``, subtracts ``log(E_m)`` internally to apply the exact
    ``d^3 p_l / E_l = (|q|/E) d|q| d omega d phi`` Jacobian. When ``density_measure == "d_q_omega"``,
    assumes ``log_sigma_plus`` (and optional ``log_sigma_minus``) already include ``-log(E_m)``.
    Exact Full-Born cross sections ``0.5 * (sigma_+ + sigma_-) in span{1, 1/E, 1/E^2}`` yield
    identically ``0.0`` loss to machine precision.

    When ``extrap_mask`` (bool ``[N]``) is supplied, quantile tail-gating is applied independently
    on the vertex (``~extrap_mask``) and extrapolated (``extrap_mask``) subgroups so large out-of-hull
    residuals are never dropped by smaller in-hull vertex residuals, and separate
    ``t3_vertex_rms_res`` / ``t3_extrap_rms_res`` metrics are logged. When ``extrap_mask is None``,
    execution is bitwise identical to vertex-only T3.
    """
    dev = log_sigma_plus.device
    e_t = energies.to(dev).double()
    tc = _try_import_theory_constraints()

    def _eval_single_group(
        lp_g: torch.Tensor, lm_g: torch.Tensor | None, e_g: torch.Tensor
    ) -> tuple[torch.Tensor, float, int, int]:
        n_g = int(lp_g.shape[0])
        if n_g == 0:
            return torch.zeros((), dtype=torch.float64, device=dev), 0.0, 0, 0
        if tc is not None:
            w_ann = tc["twin_stencil"].four_point_born_weights(e_g)
            loss_g, st = tc["twin_stencil"].twin_stencil_penalty(
                lp_g.double(),
                w_ann,
                mirror_sigma_stencil=(lm_g.double() if lm_g is not None else None),
                E_stencil=e_g,
                density_measure=density_measure,
                is_log=True,
                huber_delta=float(huber_delta),
                trim_quantile=float(tail_quantile),
            )
            rms_g = float(st.get("rms_rel_resid", st.get("rms_residual", 0.0)))
            kept_g = int(st.get("n_kept", n_g))
            return loss_g.double(), rms_g, kept_g, n_g

        lp = lp_g.double()
        lm = lm_g.double() if lm_g is not None else None
        if density_measure == "lips":
            log_e = torch.log(e_g.clamp_min(1e-9))
            lp = lp - log_e
            if lm is not None:
                lm = lm - log_e
        elif density_measure != "d_q_omega":
            raise ValueError(f"Unsupported density_measure={density_measure!r}")

        log_bar = (torch.logaddexp(lp, lm) - math.log(2.0)) if lm is not None else lp

        w_ann = four_point_born_annihilator_weights(e_g)
        l_max = log_bar.amax(dim=-1, keepdim=True).detach()
        s_rel = torch.exp((log_bar - l_max).clamp(-60.0, 20.0))
        s_mean = s_rel.mean(dim=-1).clamp_min(1e-12)
        residual = (w_ann * s_rel).sum(dim=-1) / s_mean

        per_row_loss = _huber_sq(residual, float(huber_delta))
        q = float(tail_quantile)
        if q < 1.0 and n_g >= 4:
            thr = torch.quantile(residual.detach().abs(), q)
            keep = residual.detach().abs() <= thr + 1e-12
            if not bool(keep.any()):
                keep = torch.ones_like(keep)
        else:
            keep = torch.ones(n_g, dtype=torch.bool, device=dev)

        loss_g = per_row_loss[keep].mean()
        rms_g = float(residual[keep].detach().square().mean().sqrt().item())
        return loss_g, rms_g, int(keep.sum().item()), n_g

    if extrap_mask is None:
        loss, rms_res, n_kept, n_tot = _eval_single_group(log_sigma_plus, log_sigma_minus, e_t)
        return loss, dict(
            t3_loss=float(loss.detach().item()),
            t3_rms_res=rms_res,
            t3_vertex_rms_res=rms_res,
            t3_n_kept=n_kept,
            t3_n_total=n_tot,
        )

    em = extrap_mask.to(device=dev, dtype=torch.bool)
    v_idx = (~em).nonzero().flatten()
    e_idx = em.nonzero().flatten()
    n_tot = int(log_sigma_plus.shape[0])

    parts_loss: list[torch.Tensor] = []
    parts_w: list[int] = []
    parts_rms2: list[float] = []
    out_m: dict[str, float] = dict(t3_n_total=n_tot)

    if int(v_idx.numel()) > 0:
        lv, rv, kv, _ = _eval_single_group(
            log_sigma_plus[v_idx],
            (log_sigma_minus[v_idx] if log_sigma_minus is not None else None),
            e_t[v_idx],
        )
        if kv > 0:
            parts_loss.append(lv * float(kv))
            parts_w.append(kv)
            parts_rms2.append(float(kv) * rv * rv)
            out_m["t3_vertex_rms_res"] = rv

    n_ext_kept = 0
    if int(e_idx.numel()) > 0:
        le, re, ke, _ = _eval_single_group(
            log_sigma_plus[e_idx],
            (log_sigma_minus[e_idx] if log_sigma_minus is not None else None),
            e_t[e_idx],
        )
        n_ext_kept = ke
        if ke > 0:
            parts_loss.append(le * float(ke))
            parts_w.append(ke)
            parts_rms2.append(float(ke) * re * re)
            out_m["t3_extrap_rms_res"] = re

    tot_kept = int(sum(parts_w))
    if tot_kept == 0:
        zero = torch.zeros((), dtype=torch.float64, device=dev)
        out_m.update(t3_loss=0.0, t3_rms_res=0.0, t3_n_kept=0, t3_n_extrap_kept=0)
        return zero, out_m

    loss = torch.stack(parts_loss).sum() / float(tot_kept)
    rms_all = math.sqrt(sum(parts_rms2) / float(tot_kept))
    out_m.update(
        t3_loss=float(loss.detach().item()),
        t3_rms_res=rms_all,
        t3_n_kept=tot_kept,
        t3_n_extrap_kept=n_ext_kept,
    )
    return loss, out_m


class TwinStencilRegularizer:
    """T3: Binning-free 4-point Full-Born Twin Stencil operating directly on live training mini-batches."""

    def __init__(
        self,
        cfg: TheoryRegularizerConfig,
        registry: Mapping[str, Any],
        active_channels: Sequence[str] | None = None,
        c_model: nn.Module | None = None,
    ):
        self.cfg = cfg
        self.registry = registry
        chs = list(active_channels) if active_channels is not None else list(CHANNELS.keys())
        self.ch_has_abs_rate = resolve_channel_has_abs_rate(registry, chs, c_model=c_model)
        worlds = list(registry.get("worlds", []))
        ok_list, lo_list, hi_list = [], [], []
        ch_by_gen: dict[str, dict[tuple[str, str, str], tuple[int, int]]] = {}
        ch_order: dict[str, list[tuple[str, str, str]]] = {}
        for wi, w in enumerate(worlds):
            w_ch = str(w.get("channel", ""))
            ch_abs = bool(self.ch_has_abs_rate.get(w_ch, any(self.ch_has_abs_rate.values())))
            elig = is_world_born_eligible(w, has_abs_rate=ch_abs)
            ok_list.append(elig)
            lo_w, hi_w = world_born_energy_support(
                w, default_e_lo=cfg.e_lo, default_e_hi=cfg.e_hi, has_abs_rate=ch_abs
            )
            lo_list.append(lo_w)
            hi_list.append(hi_w)
            if elig and w_ch:
                st = w.get("s_term") or {}
                mode = str(st.get("mode", w.get("s_mode", "off")))
                prio = 0 if mode in ("stock", "weighted") else 1
                gkey = (str(w.get("name", "")), str(w.get("release", "")), str(w.get("tune", "")))
                d_ch = ch_by_gen.setdefault(w_ch, {})
                o_ch = ch_order.setdefault(w_ch, [])
                if gkey not in d_ch:
                    d_ch[gkey] = (prio, int(wi))
                    o_ch.append(gkey)
                elif prio < d_ch[gkey][0]:
                    d_ch[gkey] = (prio, int(wi))
        self.world_born_ok = torch.tensor(ok_list, dtype=torch.bool)
        self.world_e_lo = np.asarray(lo_list, dtype=np.float64)
        self.world_e_hi = np.asarray(hi_list, dtype=np.float64)
        self.channel_born_worlds: dict[str, list[int]] = {
            w_ch: [ch_by_gen[w_ch][gk][1] for gk in ch_order[w_ch]] for w_ch in ch_order
        }
        self.global_born_worlds: list[int] = collect_born_eligible_worlds(
            registry, has_abs_rate=any(self.ch_has_abs_rate.values())
        )

    def compute_loss_on_batch(
        self,
        channel: str,
        rows_cpu: Mapping[str, torch.Tensor],
        phys_cpu: Mapping[str, torch.Tensor],
        *,
        c_model,
        k_model,
        context,
        zmap,
        k_trainer,
        ucat: dict[str, Any],
        device: torch.device,
        step: int,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        import topo76

        from nutmeg._runtime._brc.full_event_cm_brc_stage_a import brc_kmag
        from nutmeg._runtime._brc.full_event_cm_invariants_first import scalar_context

        from .kinematics import (
            k_compile_policy,
            k_geometry_multichan,
            pack_k_encoded,
            set_lepton_chart,
        )

        zero = torch.zeros((), dtype=torch.float64, device=device)
        empty_metrics = dict(t3_loss=0.0, t3_rms_res=0.0, t3_n_kept=0, t3_n_total=0)

        # Prefer unstripped consistent-slot raw shard rows_cpu (sent via trainer t3_raw IPC when T3 is enabled).
        src_rows = rows_cpu if ("p" in rows_cpu and "slot_mask" in rows_cpu) else phys_cpu
        if "p" not in src_rows or "slot_mask" not in src_rows or "initial_p4" not in rows_cpu:
            return zero, empty_metrics

        proj, _ = CHANNELS[channel]
        cc_pdg = cc_lepton_pdg(proj)
        if cc_pdg is None:
            return zero, empty_metrics

        pdg_tbl = ucat["pdg"].long().cpu()
        cls_all = src_rows["classes"].long().cpu()
        sm_all = src_rows["slot_mask"].bool().cpu()
        pdg_all = pdg_tbl[cls_all.clamp(0, len(pdg_tbl) - 1)]
        is_cc_lep = (pdg_all == int(cc_pdg)) & sm_all
        has_cc = is_cc_lep.any(dim=1)
        g61_is_128 = False
        if "g61_top" in phys_cpu:
            g61 = phys_cpu["g61_top"]
            g61_is_128 = g61.ndim == 3 and int(g61.shape[-1]) == 2
            ungrouped = (g61 == 0).reshape(int(g61.shape[0]), -1).all(dim=1)
        elif "g61_top" in rows_cpu:
            g61 = rows_cpu["g61_top"]
            g61_is_128 = g61.ndim == 3 and int(g61.shape[-1]) == 2
            ungrouped = (g61 == 0).reshape(int(g61.shape[0]), -1).all(dim=1)
        else:
            ungrouped = torch.ones_like(has_cc)
        if "zp_world" in rows_cpu and int(self.world_born_ok.numel()) > 0:
            zw_all = rows_cpu["zp_world"].long().cpu()
            in_rng = (zw_all >= 0) & (zw_all < int(self.world_born_ok.numel()))
            born_ok = torch.where(
                in_rng,
                self.world_born_ok[zw_all.clamp(0, int(self.world_born_ok.numel()) - 1)],
                torch.zeros_like(in_rng),
            )
        else:
            born_ok = torch.ones_like(has_cc)
        cand = (has_cc & ungrouped & born_ok).nonzero().flatten()
        if len(cand) == 0:
            return zero, empty_metrics

        rng = np.random.default_rng(int(self.cfg.seed) + 31337 * int(step))
        n_pick = min(int(self.cfg.t3_n_rows), int(len(cand)))
        sel_idx = cand[torch.as_tensor(rng.choice(int(len(cand)), size=n_pick, replace=False), dtype=torch.long)]

        b_full = int(rows_cpu["W"].shape[0])
        par_rows = {
            kk: vv[sel_idx].clone()
            for kk, vv in rows_cpu.items()
            if (not kk.startswith("c65_")) and torch.is_tensor(vv) and vv.ndim and int(vv.shape[0]) == b_full
        }
        if src_rows is not rows_cpu:
            for kk, vv in phys_cpu.items():
                if kk not in par_rows and torch.is_tensor(vv) and vv.ndim and int(vv.shape[0]) == b_full:
                    par_rows[kk] = vv[sel_idx].clone()

        p_cm = par_rows["p"].double()
        ip4 = par_rows["initial_p4"].double()
        e_par = ip4[:, 0, 0]
        m_tgt = ip4[:, 1, 0]
        if "P" in par_rows and "basis" in par_rows:
            try:
                from eval24 import to_lab

                lab = to_lab(p_cm, par_rows["P"].double(), par_rows["basis"].double())
            except Exception:
                lab = _boost_z_torch(p_cm, -e_par / (e_par + m_tgt))
        else:
            lab = _boost_z_torch(p_cm, -e_par / (e_par + m_tgt))
        mask = par_rows["slot_mask"].bool()
        lep_mask = (pdg_tbl[par_rows["classes"].long().clamp(0, len(pdg_tbl) - 1)] == int(cc_pdg)) & mask
        lep_slot = lep_mask.long().argmax(dim=1)
        par_rows["lep_slot"] = lep_slot
        ar = torch.arange(n_pick)
        lep_lab = lab[ar, lep_slot].numpy()
        had_mask = mask.clone()
        had_mask[ar, lep_slot] = False
        had_lab = torch.where(had_mask[..., None], lab, torch.zeros_like(lab)).numpy()

        k_old = np.zeros((n_pick, 4), dtype=np.float64)
        k_old[:, 0] = e_par.numpy()
        k_old[:, 3] = e_par.numpy()
        q4 = k_old - lep_lab
        qm = np.linalg.norm(q4[:, 1:], axis=1)
        w_tr = q4[:, 0]
        e_floor = compute_exact_energy_floor_np(qm, w_tr, channel_lepton_mass(channel), self.cfg.e_lo)
        if "zp_world" in par_rows and len(self.world_e_lo) > 0:
            zw_sel = par_rows["zp_world"].long().cpu().numpy().clip(0, len(self.world_e_lo) - 1)
            row_e_lo = self.world_e_lo[zw_sel]
            row_e_hi = self.world_e_hi[zw_sel]
        else:
            row_e_lo = np.full(n_pick, float(self.cfg.e_lo), dtype=np.float64)
            row_e_hi = np.full(n_pick, float(self.cfg.e_hi), dtype=np.float64)
        e_min_row = np.maximum(row_e_lo + 1e-3, 1.06 * e_floor)
        e_max_row = row_e_hi - 1e-3
        z_beam_ok = (ip4[:, 0, 1:3].abs().amax(dim=1) <= 1e-6).numpy()
        span_ok = np.isfinite(e_min_row) & (e_max_row > e_min_row * 1.35) & z_beam_ok
        keep_np = np.flatnonzero(span_ok)
        if keep_np.size < 4:
            return zero, empty_metrics

        keep_t = torch.as_tensor(keep_np, dtype=torch.long)
        par_rows = {kk: vv[keep_t] for kk, vv in par_rows.items() if torch.is_tensor(vv)}
        e_par_k = e_par[keep_t].numpy()
        m_tgt_k = m_tgt[keep_t]
        lep_k = lep_lab[keep_np]
        had_k = had_lab[keep_np]
        mask_k = par_rows["slot_mask"].bool()
        lep_slot_k = par_rows["lep_slot"].long()
        n_k = int(keep_np.size)

        lo_log = np.log(e_min_row[keep_np])
        hi_log = np.log(e_max_row[keep_np])

        # Optional zero-cost out-of-hull T3-Extrap: substitute detached extrapolated z'
        # between same-channel Born-eligible vertices on t3_extrap_frac of rows!
        # Strictly bypassed when t3_extrap_frac == 0.0 -> bitwise identical to stock T3.
        extrap_mask_k: torch.Tensor | None = None
        if float(self.cfg.t3_extrap_frac) > 0.0:
            ch_pool = self.channel_born_worlds.get(channel, [])
            z_pool = ch_pool if len(ch_pool) >= 2 else self.global_born_worlds
            if len(z_pool) >= 2:
                rng_ext = np.random.default_rng(int(self.cfg.seed) + 91813 * int(step))
                frac = float(self.cfg.t3_extrap_frac)
                if frac >= 1.0:
                    n_ext = n_k
                elif n_k >= 2:
                    n_ext = min(n_k - 1, max(1, int(round(frac * n_k))))
                else:
                    n_ext = 1
                ext_rows_np = np.sort(rng_ext.choice(n_k, size=n_ext, replace=False))
                pool_set = set(z_pool)
                zw_orig = (
                    par_rows["zp_world"].long().cpu().numpy()
                    if "zp_world" in par_rows
                    else np.full(n_k, z_pool[0], dtype=np.int64)
                )
                wa_list, wb_list, al_list = [], [], []
                for ri in ext_rows_np:
                    own_w = int(zw_orig[ri])
                    wa = own_w if own_w in pool_set else int(z_pool[int(rng_ext.integers(0, len(z_pool)))])
                    others = [w_j for w_j in z_pool if w_j != wa]
                    wb = int(others[int(rng_ext.integers(0, len(others)))])
                    if float(rng_ext.random()) < 0.5:
                        wa, wb = wb, wa
                    alpha = float(rng_ext.uniform(float(self.cfg.t3_extrap_lo), float(self.cfg.t3_extrap_hi)))
                    wa_list.append(wa)
                    wb_list.append(wb)
                    al_list.append(alpha)
                    # Tighten energy bounds to intersection of parent worlds' Born support if valid
                    if len(self.world_e_lo) > max(wa, wb):
                        lo_pair = math.log(
                            max(float(self.world_e_lo[wa]), float(self.world_e_lo[wb]), float(self.cfg.e_lo)) + 1e-3
                        )
                        hi_pair = math.log(
                            min(float(self.world_e_hi[wa]), float(self.world_e_hi[wb]), float(self.cfg.e_hi)) - 1e-3
                        )
                        lo_cand = max(float(lo_log[ri]), lo_pair)
                        hi_cand = min(float(hi_log[ri]), hi_pair)
                        if hi_cand > lo_cand + math.log(1.35):
                            lo_log[ri] = lo_cand
                            hi_log[ri] = hi_cand

                with torch.no_grad():
                    wa_t = torch.as_tensor(wa_list, dtype=torch.long, device=device)
                    wb_t = torch.as_tensor(wb_list, dtype=torch.long, device=device)
                    za = zmap.label_z(wa_t).detach()
                    zb = zmap.label_z(wb_t).detach()
                    al_t = torch.as_tensor(al_list, dtype=za.dtype, device=device)[:, None]
                    z_ext = ((1.0 - al_t) * za + al_t * zb).detach().cpu()

                ext_t = torch.as_tensor(ext_rows_np, dtype=torch.long)
                zw_new = (
                    par_rows["zp_world"].clone()
                    if "zp_world" in par_rows
                    else torch.full((n_k,), z_pool[0], dtype=torch.long)
                )
                zw_new[ext_t] = -1
                par_rows["zp_world"] = zw_new

                ndial = int(getattr(zmap, "ndial", 0))
                if "zp_dial" in par_rows and par_rows["zp_dial"] is not None:
                    zd_new = par_rows["zp_dial"].clone()
                    zd_new[ext_t] = 0.0
                    par_rows["zp_dial"] = zd_new
                else:
                    par_rows["zp_dial"] = torch.zeros((n_k, 1, ndial), dtype=torch.float32)

                zdim = int(z_ext.shape[-1])
                if "zp_free" in par_rows and par_rows["zp_free"] is not None:
                    zf_new = par_rows["zp_free"].clone().to(dtype=z_ext.dtype)
                else:
                    zf_new = torch.zeros((n_k, 1, zdim), dtype=z_ext.dtype)
                zf_new[ext_t, 0, :] = z_ext
                par_rows["zp_free"] = zf_new

                extrap_mask_k = torch.zeros(n_k, dtype=torch.bool, device=device)
                extrap_mask_k[ext_t.to(device)] = True

        c_log = np.clip(np.log(e_par_k), lo_log + 0.15, hi_log - 0.15)
        half_w = np.minimum(float(self.cfg.t3_log_e_span), 0.5 * (hi_log - lo_log))
        c_log = np.clip(c_log, lo_log + half_w, hi_log - half_w)
        offsets = np.linspace(-1.0, 1.0, 4, dtype=np.float64)[None, :]
        e_grid_np = np.exp(c_log[:, None] + half_w[:, None] * offsets).astype(np.float32).astype(np.float64)

        include_k_grad = self.cfg.t3_grad_scope in ("joint_zck", "k_only")
        include_c_grad = self.cfg.t3_grad_scope in ("joint_zck", "c_z_rate")
        use_rh = bool(self.ch_has_abs_rate.get(channel, False))
        tbl = c_model.reactions[channel]

        def _score_twins_for_branch(apply_mirror: bool) -> tuple[torch.Tensor, torch.Tensor]:
            log_sigs_m: list[torch.Tensor] = []
            ok_m: list[torch.Tensor] = []
            for m_i in range(4):
                en_np = e_grid_np[:, m_i]
                l2, h2, v_kin = _make_lab_twin_np(e_par_k, lep_k, had_k, en_np, apply_pi_mirror=apply_mirror)
                lab2 = torch.from_numpy(h2)
                lab2[torch.arange(n_k), lep_slot_k] = torch.from_numpy(l2)
                lab2 = torch.where(mask_k[..., None], lab2, torch.zeros_like(lab2))
                en_t = torch.from_numpy(en_np)
                p2_cm = _boost_z_torch(lab2, en_t / (en_t + m_tgt_k))
                p2_cm = torch.where(mask_k[..., None], p2_cm, torch.zeros_like(p2_cm))

                r_tw = dict(par_rows)
                r_tw["p"] = p2_cm.to(par_rows["p"].dtype)
                if "basis" in r_tw:
                    r_tw["basis"] = (
                        torch.eye(3, dtype=par_rows["basis"].dtype).unsqueeze(0).expand(n_k, 3, 3).clone()
                    )
                s_new = m_tgt_k * m_tgt_k + 2.0 * m_tgt_k * en_t
                r_tw = topo76.rows_with_s(r_tw, s_new, brc_kmag, scalar_context)
                perm = canonical_rule_perm(r_tw)
                r_tw = apply_slot_perm(r_tw, perm)
                r_tw["zp_sfac"] = torch.zeros(n_k, dtype=torch.float64)

                # Selected T3 events are strictly ungrouped (g61_top == 0), so pass explicit zero-group
                # parsed_proxy to bypass c65_* sidecar lookups after slot permutation.
                proxy_cpu = ucat["proxy_class"].long().cpu()
                parsed_proxy = {kk: vv for kk, vv in r_tw.items() if not kk.startswith("c65_")}
                parsed_proxy["classes"] = proxy_cpu[r_tw["classes"].long()].to(r_tw["classes"].dtype)
                if g61_is_128:
                    parsed_proxy["g61_top"] = torch.zeros((n_k, 1, 2), dtype=torch.int64)
                    parsed_proxy["g61_sub"] = torch.zeros((n_k, 1, 1, 2), dtype=torch.int64)
                else:
                    parsed_proxy["g61_top"] = torch.zeros_like(r_tw["classes"], dtype=torch.int64)
                    parsed_proxy["g61_sub"] = torch.zeros_like(r_tw["classes"], dtype=torch.int64)
                phys_tw, geo_tw = k_geometry_multichan(
                    k_trainer, ucat, channel, r_tw, 0, parsed_proxy=parsed_proxy
                )
                rows_d = _to_device(r_tw, device)
                phys_d = _to_device(phys_tw, device)
                geo_d = _to_device(geo_tw, device)
                set_lepton_chart(ucat, channel, device)

                with k_compile_policy(k_model, eager=True):
                    if include_k_grad:
                        enc = pack_k_encoded(context(channel, tbl, phys_d), rows_d, zmap)
                        _, k_out = k_model.nll(enc, geo_d, aux=0.0)
                        knll = (k_out["nll59"] if "nll59" in k_out else -k_out["lp_split"].sum(1)).double()
                    else:
                        with torch.no_grad():
                            enc = pack_k_encoded(context(channel, tbl, phys_d), rows_d, zmap)
                            _, k_out = k_model.nll(enc, geo_d, aux=0.0)
                            knll = (k_out["nll59"] if "nll59" in k_out else -k_out["lp_split"].sum(1)).double()

                def _call_fast_score(ch_name, r_in):
                    try:
                        return c_model.fast_score_channel(ch_name, r_in, node_worlds=None, want_mds_cache=False, eager=True)
                    except TypeError:
                        return c_model.fast_score_channel(ch_name, r_in, node_worlds=None, want_mds_cache=False)

                if include_c_grad:
                    cnll, c_info = _call_fast_score(channel, rows_d)
                    lsig_tot, _ = _eval_log_sigma_respecting_abs_rate(
                        c_model, channel, en_t.to(device), rows_d, use_rate_head=use_rh
                    )
                else:
                    with torch.no_grad():
                        cnll, c_info = _call_fast_score(channel, rows_d)
                        lsig_tot, _ = _eval_log_sigma_respecting_abs_rate(
                            c_model, channel, en_t.to(device), rows_d, use_rate_head=use_rh
                        )

                # EXACT LIPS -> (|q|, omega, phi) Jacobian: -log(E_m)!
                log_sig = lsig_tot.double() - cnll.double() - knll - torch.log(en_t.to(device).double())
                ok_step = (
                    torch.from_numpy(v_kin).to(device)
                    & geo_d["row_ok"].bool()
                    & torch.isfinite(log_sig)
                    & ~c_info["masked_truth"]
                )
                log_sigs_m.append(torch.where(ok_step, log_sig, torch.zeros_like(log_sig)))
                ok_m.append(ok_step)

            return torch.stack(log_sigs_m, dim=1), torch.stack(ok_m, dim=1).all(dim=1)

        lp_plus, ok_plus = _score_twins_for_branch(apply_mirror=False)
        if self.cfg.t3_use_mirror:
            lp_minus, ok_minus = _score_twins_for_branch(apply_mirror=True)
            ok_all = ok_plus & ok_minus
        else:
            lp_minus = None
            ok_all = ok_plus

        valid_idx = ok_all.nonzero().flatten()
        if int(valid_idx.numel()) < 4:
            return zero, empty_metrics

        e_grid_t = torch.from_numpy(e_grid_np).to(device)[valid_idx]
        em_valid = extrap_mask_k[valid_idx] if extrap_mask_k is not None else None
        return compute_twin_stencil_loss_from_log_sigma(
            lp_plus[valid_idx],
            lp_minus[valid_idx] if lp_minus is not None else None,
            e_grid_t,
            huber_delta=float(self.cfg.t3_huber_delta),
            tail_quantile=float(self.cfg.t3_tail_quantile),
            extrap_mask=em_valid,
        )


# ---------------------------------------------------------------------------
# Unified Training Manager (strictly opt-in hook for m2_multichan/trainer.py)
# ---------------------------------------------------------------------------
class M2TheoryRegularizerManager:
    """Coordinates T1-T4 soft theory penalties cleanly inside ``m2_multichan/trainer.py``."""

    def __init__(
        self,
        cfg: TheoryRegularizerConfig,
        registry: Mapping[str, Any],
        active_channels: Sequence[str],
        c_model: nn.Module | None = None,
        device: torch.device | str = "cpu",
    ):
        self.cfg = cfg
        self.registry = registry
        self.active_channels = list(active_channels)
        self.dev = torch.device(device)

        self.t1 = (
            RateHeadTheoryRegularizer(cfg, registry, active_channels, c_model=c_model, device=device)
            if cfg.has_mode("rate_head_theory")
            else None
        )
        self.pool_cache = (
            TheoryPoolCache(cfg, registry, active_channels, c_model=c_model)
            if (cfg.has_mode("interior_born_cone") or cfg.has_mode("az_n3"))
            else None
        )
        self.t3 = (
            TwinStencilRegularizer(cfg, registry, active_channels=active_channels, c_model=c_model)
            if cfg.has_mode("twin_stencil")
            else None
        )

    @property
    def enabled(self) -> bool:
        return self.cfg.enabled

    def is_t1_step(self, step: int) -> bool:
        return (self.t1 is not None) and (int(step) % int(self.cfg.t1_every) == 0)

    def is_periodic_step(self, step: int) -> bool:
        return (
            (self.pool_cache is not None or self.t3 is not None)
            and (int(step) % int(self.cfg.every) == 0)
        )

    def needs_k_grad_on_step(self, step: int) -> bool:
        """True iff any active penalty on ``step`` backpropagates into ``K`` / ``context`` weights."""
        if not self.is_periodic_step(step):
            return False
        if self.cfg.has_mode("interior_born_cone") and self.cfg.t2_grad_scope == "joint_zck":
            return True
        if self.cfg.has_mode("az_n3") and self.cfg.t4_grad_scope in ("joint_zck", "k_only"):
            return True
        if self.cfg.has_mode("twin_stencil") and self.cfg.t3_grad_scope in ("joint_zck", "k_only"):
            return True
        return False

    def needs_c_grad_on_step(self, step: int) -> bool:
        """True iff any active penalty on ``step`` backpropagates into ``C`` / ``C.rate_head`` weights."""
        if self.is_t1_step(step):
            return True
        if not self.is_periodic_step(step):
            return False
        if self.cfg.has_mode("interior_born_cone"):
            return True
        if self.cfg.has_mode("twin_stencil") and self.cfg.t3_grad_scope in ("joint_zck", "c_z_rate"):
            return True
        return False

    @staticmethod
    def _eval_entry_log_sigma(
        c_model: nn.Module,
        channel: str,
        e_t: torch.Tensor,
        z_p: torch.Tensor,
        *,
        use_rate_head: bool,
    ) -> torch.Tensor:
        lsig, _ = _eval_log_sigma_respecting_abs_rate(c_model, channel, e_t, z_p, use_rate_head=use_rate_head)
        return lsig

    def _matched_lfu_cba_loss(self, b_mu: Mapping[str, Any], b_e: Mapping[str, Any], *, has_abs: bool) -> torch.Tensor:
        """Exact matched-cell (C, B, A) LFU penalty between nu_mu and nu_e."""
        tc = _try_import_theory_constraints()
        dev = b_mu["cba"].device
        if tc is not None and b_mu.get("kind") == "tc" and b_e.get("kind") == "tc":
            ia, ib = tc["multichan_priors"].match_born_cells(b_mu["op"], b_e["op"])
            if int(ia.numel()) == 0:
                return torch.zeros((), dtype=torch.float64, device=dev)
            loss, _ = tc["multichan_priors"].lfu_cba_penalty(
                b_mu["cba"][ia],
                b_mu["cov_cba"][ia],
                b_e["cba"][ib],
                b_e["cov_cba"][ib],
                b_mu["op"].cell_q[ia],
                b_mu["op"].cell_w[ia],
                profile_scale=(not has_abs),
                huber_delta=float(self.cfg.t2_huber_delta),
                reduction="mean",
            )
            return loss.double()

        k_mu = b_mu.get("key_to_idx", {})
        k_e = b_e.get("key_to_idx", {})
        shared = sorted(set(k_mu.keys()) & set(k_e.keys()))
        if not shared:
            return torch.zeros((), dtype=torch.float64, device=dev)
        ia = torch.tensor([k_mu[k] for k in shared], dtype=torch.long, device=dev)
        ib = torch.tensor([k_e[k] for k in shared], dtype=torch.long, device=dev)
        cba_mu, cov_mu = b_mu["cba"][ia], b_mu["cov_cba"][ia]
        cba_e, cov_e = b_e["cba"][ib], b_e["cov_cba"][ib]
        if not has_abs:
            s = (cba_e[:, 0].detach().sum() / cba_mu[:, 0].detach().sum().clamp_min(1e-12)).clamp(0.5, 2.0)
            cba_mu = cba_mu * s
            cov_mu = cov_mu * (s * s)
        # Exact C equality + O(m_mu^2 / (Q^2 + m_mu^2)) slack on B, A
        q = b_mu["q_t"][ia]
        w = b_mu["w_t"][ia]
        q2 = (q * q - w * w).clamp_min(0.05)
        m2 = MUON_MASS_GEV * MUON_MASS_GEV
        sl_ba = m2 / (q2 + m2)
        diff = cba_mu - cba_e
        std = (cov_mu[:, [0, 1, 2], [0, 1, 2]] + cov_e[:, [0, 1, 2], [0, 1, 2]]).clamp_min(1e-18).sqrt()
        scale = 0.5 * (cba_mu.detach().abs() + cba_e.detach().abs())
        margin = torch.stack([0.02 * scale[:, 0], sl_ba * scale[:, 1], sl_ba * scale[:, 2]], dim=-1)
        z = F.relu(diff.abs() - margin) / std
        return _huber_sq(z, float(self.cfg.t2_huber_delta)).mean()

    def _matched_csym_cba_loss(
        self,
        b_nu: Mapping[str, Any],
        b_nb: Mapping[str, Any],
        *,
        isospin_asym: float,
        has_abs: bool,
    ) -> torch.Tensor:
        """Exact finite-m_l Charge Symmetry penalty on (C, B, A) between nu and nubar.

        Enforces exact finite-m_l identities:
          1. C_nu == alpha * C_nubar
          2. (A_nu - alpha * A_nubar) + [w (Q^2 + m_l^2) / (2 Q^2)] * (B_nu - alpha * B_nubar) == 0
          3. |B_nu - alpha * B_nubar| <= 2 |q| C_avg
        with alpha = 1.0 when ``has_abs=True`` and a single profiled global ratio ``alpha in [1/3, 3]``
        on normalized-only banks!
        """
        tc = _try_import_theory_constraints()
        dev = b_nu["cba"].device
        if tc is not None and b_nu.get("kind") == "tc" and b_nb.get("kind") == "tc":
            ia, ib = tc["multichan_priors"].match_born_cells(b_nu["op"], b_nb["op"])
            if int(ia.numel()) == 0:
                return torch.zeros((), dtype=torch.float64, device=dev)
            # Group by scalar lepton mass m_l (CC vs NC) since charge_symmetry_cba_penalty takes scalar m_l
            ml_vec = b_nu["op"].cell_m_l[ia]
            uniq_ml = torch.unique(ml_vec)
            sub_losses = []
            for m_u in uniq_ml:
                sel = (ml_vec - m_u).abs() <= 1e-9
                ia_s, ib_s = ia[sel], ib[sel]
                if int(ia_s.numel()) == 0:
                    continue
                l_s, _ = tc["multichan_priors"].charge_symmetry_cba_penalty(
                    b_nu["cba"][ia_s],
                    b_nu["cov_cba"][ia_s],
                    b_nb["cba"][ib_s],
                    b_nb["cov_cba"][ib_s],
                    b_nu["op"].cell_q[ia_s],
                    b_nu["op"].cell_w[ia_s],
                    m_l=float(m_u.item()),
                    isospin_asym=float(isospin_asym),
                    profile_scale=(not has_abs),
                    huber_delta=float(self.cfg.t2_huber_delta),
                    reduction="mean",
                )
                sub_losses.append(l_s.double())
            return torch.stack(sub_losses).mean() if sub_losses else torch.zeros((), dtype=torch.float64, device=dev)

        k_nu = b_nu.get("key_to_idx", {})
        k_nb = b_nb.get("key_to_idx", {})
        shared = sorted(set(k_nu.keys()) & set(k_nb.keys()))
        if not shared:
            return torch.zeros((), dtype=torch.float64, device=dev)
        ia = torch.tensor([k_nu[k] for k in shared], dtype=torch.long, device=dev)
        ib = torch.tensor([k_nb[k] for k in shared], dtype=torch.long, device=dev)
        cba_nu, cov_nu = b_nu["cba"][ia], b_nu["cov_cba"][ia]
        cba_nb, cov_nb = b_nb["cba"][ib], b_nb["cov_cba"][ib]
        if not has_abs:
            alpha = (cba_nu[:, 0].detach().sum() / cba_nb[:, 0].detach().sum().clamp_min(1e-12)).clamp(1.0 / 3.0, 3.0)
            cba_nb = cba_nb * alpha
            cov_nb = cov_nb * (alpha * alpha)

        q = b_nu["q_t"][ia]
        w = b_nu["w_t"][ia]
        ml = b_nu["ml_t"][ia]
        q2 = (q * q - w * w).clamp_min(1e-6)
        coeff = w * (q2 + ml * ml) / (2.0 * q2)

        d_cba = cba_nu - cba_nb
        cov_d = cov_nu + cov_nb
        # Identity 1: C_nu == C_nubar
        r1 = d_cba[:, 0]
        s1 = cov_d[:, 0, 0].clamp_min(1e-18).sqrt()
        sl1 = float(isospin_asym) * 0.5 * (cba_nu[:, 0].detach().abs() + cba_nb[:, 0].detach().abs())
        z1 = F.relu(r1.abs() - sl1) / s1

        # Identity 2: dA + coeff * dB == 0
        r2 = d_cba[:, 2] + coeff * d_cba[:, 1]
        v2 = (
            cov_d[:, 2, 2]
            + 2.0 * coeff * cov_d[:, 1, 2]
            + coeff * coeff * cov_d[:, 1, 1]
        ).clamp_min(1e-18)
        sl2 = float(isospin_asym) * 0.5 * (
            (cba_nu[:, 2] + coeff * cba_nu[:, 1]).detach().abs()
            + (cba_nb[:, 2] + coeff * cba_nb[:, 1]).detach().abs()
        )
        z2 = F.relu(r2.abs() - sl2) / v2.sqrt()

        # Identity 3: |B_nu - B_nubar| <= 2 |q| C_avg
        c_avg = 0.5 * (cba_nu[:, 0] + cba_nb[:, 0]).clamp_min(0.0)
        r3 = F.relu(d_cba[:, 1].abs() - (2.0 * q + 2.0 * float(isospin_asym) * q) * c_avg)
        s3 = cov_d[:, 1, 1].clamp_min(1e-18).sqrt()
        z3 = r3 / s3

        d = float(self.cfg.t2_huber_delta)
        return (_huber_sq(z1, d).mean() + _huber_sq(z2, d).mean() + _huber_sq(z3, d).mean()) / 3.0

    def _run_t2_t4(
        self,
        step: int,
        *,
        network: nn.ModuleDict,
        ema,
        k_trainer,
        ucat: dict[str, Any],
        device: torch.device,
        backward_scale: float = 0.0,
        rank: int = 0,
    ) -> tuple[float, dict[str, float]]:
        """Two-pass chunked T2/T4 evaluation (+ optional memory-safe surrogate backward).

        Pass 1: ``no_grad`` forward over chunks -> leaf-tensor autograd over pool weights -> exact
                per-event multipliers ``(g_lp [N], g_lsig [N])`` with selectable gradient routing!
        Pass 2 (only if ``backward_scale > 0``): chunk-by-chunk backward holding only 1 chunk of
                K/C activations in VRAM at a time!
        """
        assert self.pool_cache is not None
        if self.pool_cache.needs_refresh(step) and backward_scale > 0.0:
            self.pool_cache.refresh(
                step, network=network, ema=ema, k_trainer=k_trainer, ucat=ucat, device=device, rank=rank
            )
        if not self.pool_cache.entries:
            return 0.0, {}

        c_model = network["composition"]
        k_model = network["kinematics"]
        context = network["context"]
        zmap = network["zmap"]

        do_t2 = self.cfg.has_mode("interior_born_cone")
        do_t4 = self.cfg.has_mode("az_n3")
        t2_inc_k = do_t2 and (self.cfg.t2_grad_scope == "joint_zck")
        t4_inc_k = do_t4 and (self.cfg.t4_grad_scope in ("joint_zck", "k_only"))
        t2_detach_z = self.cfg.t2_grad_scope == "c_rate_only"
        t4_detach_z = self.cfg.t4_grad_scope != "joint_zck"

        # Pass 1: Collect detached pool values & create leaf tensors for exact weight differentiation
        lp_leaves: list[torch.Tensor] = []
        lsig_leaves: list[torch.Tensor] = []
        ok_list: list[torch.Tensor] = []
        z_detached_list: list[torch.Tensor] = []

        for entry in self.pool_cache.entries:
            ch = entry["channel"]
            rec: ZProbeRecipe = entry["recipe"]
            z_det = rec.eval_z(zmap, device, detach=True)
            z_detached_list.append(z_det)

            lp_val, ok_val = self.pool_cache.eval_pool_conditional_logp_nograd(
                ch,
                entry["geo_chunks"],
                z_det,
                c_model=c_model,
                k_model=k_model,
                context=context,
                zmap=zmap,
                ucat=ucat,
                device=device,
            )
            e_t = entry["e_nu"].to(device)
            use_rh = bool(self.pool_cache.ch_has_abs_rate.get(ch, False))
            with torch.no_grad():
                lsig_val = self._eval_entry_log_sigma(c_model, ch, e_t, z_det, use_rate_head=use_rh)

            ok_both = ok_val & entry["ok0"].to(device)
            ok_list.append(ok_both)
            lp_leaves.append(lp_val.detach().clone().requires_grad_(backward_scale > 0.0))
            lsig_leaves.append(lsig_val.detach().clone().requires_grad_(backward_scale > 0.0))

        # Build scalar loss L(lp_leaves, lsig_leaves) with torch.enable_grad()
        t2_losses: list[torch.Tensor] = []
        t4_losses: list[torch.Tensor] = []
        born_chi2_vals, cone_vals, cone_vf_vals, n_cells_vals, az_chi2_vals = [], [], [], [], []
        int_born_vals, ext_born_vals, ext_cone_vf_vals = [], [], []
        probe_ch_cba: dict[tuple[int, str], dict[str, Any]] = {}

        with torch.enable_grad() if backward_scale > 0.0 else torch.no_grad():
            for ei, entry in enumerate(self.pool_cache.entries):
                ch = entry["channel"]
                ok_both = ok_list[ei]
                lp0 = entry["logp0_cond"].to(device)
                log_r = torch.where(ok_both, (lp_leaves[ei] - lp0).clamp(-4.0, 4.0), torch.zeros_like(lp_leaves[ei]))
                sig_scale = float(entry.get("sig_scale", 1.0))
                # Exact Case C rate-coupled event weight: w_i = sig_scale * sigma_tot(E_i; theta) * r_i^{cond}(theta)
                w_ev = torch.where(
                    ok_both,
                    sig_scale * torch.exp((lsig_leaves[ei] + log_r).clamp(-60.0, 40.0)),
                    torch.zeros_like(log_r),
                )

                if do_t2:
                    lt2, st2, cba_b = evaluate_born_and_cone_on_weights(
                        w_ev,
                        entry["born_obj"],
                        born_weight=float(self.cfg.t2_born_weight),
                        cone_weight=float(self.cfg.t2_cone_weight),
                        cone_margin=float(self.cfg.t2_cone_margin),
                        huber_delta=float(self.cfg.t2_huber_delta),
                    )
                    nc_e = int(st2.get("n_cells", 0))
                    n_cells_vals.append(nc_e)
                    if nc_e > 0:
                        t2_losses.append(lt2)
                        born_chi2_vals.append(st2["born_chi2_dof"])
                        cone_vals.append(st2["cone_loss"])
                        cone_vf_vals.append(st2["cone_viol_frac"])
                        if bool(entry.get("is_extrap", False)):
                            ext_born_vals.append(st2["born_chi2_dof"])
                            ext_cone_vf_vals.append(st2["cone_viol_frac"])
                        else:
                            int_born_vals.append(st2["born_chi2_dof"])
                        cba_b["has_abs"] = bool(self.pool_cache.ch_has_abs_rate.get(ch, False))
                        probe_ch_cba[(int(entry["probe_idx"]), ch)] = cba_b

                if do_t4:
                    w0_az = entry.get("sig0_anchor")
                    lt4, st4 = evaluate_az_n3_on_weights(
                        w_ev,
                        entry["kin"],
                        anchor_weights=(w0_az.to(device) if torch.is_tensor(w0_az) else None),
                        harmonics=self.cfg.t4_harmonics,
                        huber_delta=float(self.cfg.t2_huber_delta),
                    )
                    t4_losses.append(lt4)
                    az_chi2_vals.append(st4["az_chi2_dof"])

            lfu_diff_terms: list[torch.Tensor] = []
            csym_diff_terms: list[torch.Tensor] = []
            if do_t2 and (float(self.cfg.t2_lfu_weight) > 0.0 or float(self.cfg.t2_csym_weight) > 0.0):
                probe_ids = sorted({k[0] for k in probe_ch_cba})
                for pid in probe_ids:
                    if float(self.cfg.t2_lfu_weight) > 0.0:
                        for ch_mu, ch_e, _ in LFU_CHANNEL_PAIRS:
                            a = probe_ch_cba.get((pid, ch_mu))
                            b = probe_ch_cba.get((pid, ch_e))
                            if a is not None and b is not None:
                                both_abs = bool(a["has_abs"] and b["has_abs"])
                                lfu_diff_terms.append(self._matched_lfu_cba_loss(a, b, has_abs=both_abs))
                    if float(self.cfg.t2_csym_weight) > 0.0:
                        for ch_nu, ch_nb, _, iso_asym in CHARGE_SYMMETRY_PAIRS:
                            a = probe_ch_cba.get((pid, ch_nu))
                            b = probe_ch_cba.get((pid, ch_nb))
                            if a is not None and b is not None:
                                both_abs = bool(a["has_abs"] and b["has_abs"])
                                csym_diff_terms.append(
                                    self._matched_csym_cba_loss(a, b, isospin_asym=iso_asym, has_abs=both_abs)
                                )

            loss_t2_base = (
                torch.stack(t2_losses).mean() if t2_losses else torch.zeros((), dtype=torch.float64, device=device)
            )
            loss_t2_lfu = (
                torch.stack(lfu_diff_terms).mean()
                if lfu_diff_terms
                else torch.zeros((), dtype=torch.float64, device=device)
            )
            loss_t2_csym = (
                torch.stack(csym_diff_terms).mean()
                if csym_diff_terms
                else torch.zeros((), dtype=torch.float64, device=device)
            )
            loss_t2 = (
                loss_t2_base
                + float(self.cfg.t2_lfu_weight) * loss_t2_lfu
                + float(self.cfg.t2_csym_weight) * loss_t2_csym
            )
            loss_t4 = torch.stack(t4_losses).mean() if t4_losses else torch.zeros((), dtype=torch.float64, device=device)
            total_loss = (float(self.cfg.t2_weight) * loss_t2 if do_t2 else 0.0) + (
                float(self.cfg.t4_weight) * loss_t4 if do_t4 else 0.0
            )
            if not torch.is_tensor(total_loss):
                total_loss = torch.zeros((), dtype=torch.float64, device=device)

            # Pass 2: Chunk-by-chunk surrogate backward with STRICT T2/T4 stream separation!
            # Differentiating T2 and T4 separately guarantees:
            #   (a) T4 azimuthal cos(n phi)/sin(n phi) gradients are NEVER averaged out by T2's within_cell_centered,
            #   (b) T2's grad_scope (e.g. c_z_rate) NEVER leaks T2 gradients into K even when T4 is active,
            #   (c) T4 NEVER leaks gradients into C / C.rate_head.
            if backward_scale > 0.0:
                n_ent = len(self.pool_cache.entries)
                run_t2_bwd = (
                    do_t2
                    and float(self.cfg.t2_weight) > 0.0
                    and torch.isfinite(loss_t2)
                    and loss_t2.requires_grad
                )
                run_t4_bwd = (
                    do_t4
                    and t4_inc_k
                    and float(self.cfg.t4_weight) > 0.0
                    and torch.isfinite(loss_t4)
                    and loss_t4.requires_grad
                )

                if run_t2_bwd:
                    grads_t2 = torch.autograd.grad(
                        float(backward_scale) * float(self.cfg.t2_weight) * loss_t2,
                        (*lp_leaves, *lsig_leaves),
                        retain_graph=run_t4_bwd,
                        allow_unused=True,
                    )
                    g_lp_t2_list = grads_t2[:n_ent]
                    g_lsig_t2_list = grads_t2[n_ent:]

                    for ei, entry in enumerate(self.pool_cache.entries):
                        ch = entry["channel"]
                        rec = entry["recipe"]
                        use_rh = bool(self.pool_cache.ch_has_abs_rate.get(ch, False))

                        # 2a (T2). Rate-head / s_head / prefix gradient (tiny 2-token prefix!)
                        g_lsig = g_lsig_t2_list[ei]
                        if g_lsig is not None and bool((g_lsig != 0).any()):
                            z_live = rec.eval_z(zmap, device, detach=t2_detach_z)
                            e_t = entry["e_nu"].to(device)
                            lsig_live = self._eval_entry_log_sigma(c_model, ch, e_t, z_live, use_rate_head=use_rh)
                            surr_sig = (g_lsig.detach() * lsig_live).sum()
                            if surr_sig.requires_grad and torch.isfinite(surr_sig):
                                surr_sig.backward()

                        # 2b (T2). Chunked event conditional log-p gradient (C, and K iff t2_grad_scope == joint_zck)
                        g_lp_raw = g_lp_t2_list[ei]
                        if g_lp_raw is not None and bool((g_lp_raw != 0).any()):
                            g_lp = route_event_score_gradients(
                                g_lp_raw.detach(),
                                entry["born_obj"],
                                routing=self.cfg.t2_grad_routing,
                                leverage_clip=float(self.cfg.t2_leverage_clip),
                            )
                            if bool((g_lp != 0).any()):
                                for sl_c, (r_sub, phys, geo) in zip(entry["chunk_slices"], entry["geo_chunks"]):
                                    g_c = g_lp[sl_c]
                                    if not bool((g_c != 0).any()):
                                        continue
                                    z_live = rec.eval_z(zmap, device, detach=t2_detach_z)
                                    lp_live, _ = self.pool_cache.eval_single_chunk_conditional_logp(
                                        ch,
                                        r_sub,
                                        phys,
                                        geo,
                                        z_live,
                                        c_model=c_model,
                                        k_model=k_model,
                                        context=context,
                                        zmap=zmap,
                                        ucat=ucat,
                                        device=device,
                                        include_k_grad=t2_inc_k,
                                        include_c_grad=True,
                                    )
                                    surr_lp = (g_c.detach() * lp_live).sum()
                                    if surr_lp.requires_grad and torch.isfinite(surr_lp):
                                        surr_lp.backward()

                if run_t4_bwd:
                    g_lp_t4_list = torch.autograd.grad(
                        float(backward_scale) * float(self.cfg.t4_weight) * loss_t4,
                        lp_leaves,
                        allow_unused=True,
                    )
                    for ei, entry in enumerate(self.pool_cache.entries):
                        ch = entry["channel"]
                        rec = entry["recipe"]
                        g_lp_raw = g_lp_t4_list[ei]
                        if g_lp_raw is None or not bool((g_lp_raw != 0).any()):
                            continue
                        # Preserve within-cell azimuthal cos(n phi)/sin(n phi) signal (NO cell averaging!)
                        g_lp_t4 = _clip_event_leverage(
                            g_lp_raw.detach(), leverage_clip=float(self.cfg.t2_leverage_clip)
                        )
                        if not bool((g_lp_t4 != 0).any()):
                            continue
                        for sl_c, (r_sub, phys, geo) in zip(entry["chunk_slices"], entry["geo_chunks"]):
                            g_c = g_lp_t4[sl_c]
                            if not bool((g_c != 0).any()):
                                continue
                            z_live = rec.eval_z(zmap, device, detach=t4_detach_z)
                            lp_live, _ = self.pool_cache.eval_single_chunk_conditional_logp(
                                ch,
                                r_sub,
                                phys,
                                geo,
                                z_live,
                                c_model=c_model,
                                k_model=k_model,
                                context=context,
                                zmap=zmap,
                                ucat=ucat,
                                device=device,
                                include_k_grad=t4_inc_k,
                                include_c_grad=False,
                            )
                            surr_lp = (g_c.detach() * lp_live).sum()
                            if surr_lp.requires_grad and torch.isfinite(surr_lp):
                                surr_lp.backward()

        metrics: dict[str, float] = {}
        if do_t2:
            metrics.update(
                t2_total=float(loss_t2.detach().item()),
                t2_n_cells=float(np.mean(n_cells_vals)) if n_cells_vals else 0.0,
                t2_born_chi2_dof=float(np.mean(born_chi2_vals)) if born_chi2_vals else 0.0,
                t2_cone_loss=float(np.mean(cone_vals)) if cone_vals else 0.0,
                t2_cone_viol_frac=float(np.mean(cone_vf_vals)) if cone_vf_vals else 0.0,
                t2_lfu_diff=float(loss_t2_lfu.detach().item()),
                t2_csym_diff=float(loss_t2_csym.detach().item()),
            )
            if ext_born_vals:
                metrics["t2_extrap_born_chi2_dof"] = float(np.mean(ext_born_vals))
                metrics["t2_extrap_cone_viol_frac"] = float(np.mean(ext_cone_vf_vals))
            if int_born_vals:
                metrics["t2_interior_born_chi2_dof"] = float(np.mean(int_born_vals))
        if do_t4:
            metrics.update(
                t4_az_loss=float(loss_t4.detach().item()),
                t4_az_chi2_dof=float(np.mean(az_chi2_vals)) if az_chi2_vals else 0.0,
            )
        return float(total_loss.detach().item()), metrics

    @staticmethod
    def _apply_grad_ratio_cap_and_audit(
        buf_slice: torch.Tensor,
        pre_slice: torch.Tensor,
        *,
        cap_grad: bool,
        max_ratio: float,
        want_audit: bool,
    ) -> torch.Tensor | None:
        """GPU-resident sync-free gradient-ratio cap + NaN/Inf revert; returns scalar tensor iff ``want_audit``."""
        delta = buf_slice - pre_slice
        g_nll_t = torch.linalg.vector_norm(pre_slice)
        g_th_t = torch.linalg.vector_norm(delta)
        if cap_grad:
            limit = float(max_ratio) * g_nll_t
            nonfin_th = ~torch.isfinite(g_th_t)
            need_cap = (g_nll_t > 1e-8) & (g_th_t > limit) & (~nonfin_th)
            scale_t = torch.where(need_cap, limit / g_th_t.clamp_min(1e-12), torch.ones_like(g_th_t))
            capped = pre_slice + scale_t * delta
            buf_slice.copy_(torch.where(nonfin_th, pre_slice, torch.where(need_cap, capped, buf_slice)))
            eff_g_th_t = torch.where(
                nonfin_th,
                torch.zeros_like(g_th_t),
                torch.where(need_cap, g_th_t * scale_t, g_th_t),
            )
        else:
            eff_g_th_t = g_th_t
        if want_audit:
            return eff_g_th_t / g_nll_t.clamp_min(1e-12)
        return None

    def step_backward(
        self,
        step: int,
        *,
        network: nn.ModuleDict,
        ema,
        k_trainer,
        ucat: dict[str, Any],
        device: torch.device,
        world_size: int = 1,
        rank: int = 0,
        last_batch: tuple[str, dict[str, torch.Tensor], dict[str, torch.Tensor]] | None = None,
        k_flat=None,
        c_flat=None,
        want_stats: bool = True,
    ) -> dict[str, float]:
        """Execute active theory penalty backwards on ``step`` and return scalar telemetry dict.

        When ``want_stats=False`` on a T1-only step, executes with ZERO ``.item()`` GPU-CPU syncs
        (keeping protective gradient-norm capping and NaN/Inf revert fully active on-device).
        """
        if not self.enabled:
            return {}
        w_scale = self.cfg.warmup_scale(step)
        if w_scale <= 0.0:
            return {}

        do_t1 = self.is_t1_step(step)
        do_periodic = self.is_periodic_step(step)
        audit_grad = (
            (step % 100 == 0)
            or (step in (1, 10, 50))
            or (do_t1 and self.cfg.t1_every > 1 and (step == self.cfg.t1_every or (step % 100) < self.cfg.t1_every))
        )
        want_audit = bool(want_stats) and audit_grad
        if (not do_t1) and (not do_periodic) and (not want_audit):
            return {}

        c_model = network["composition"]
        k_model = network["kinematics"]
        context = network["context"]
        zmap = network["zmap"]

        metrics: dict[str, float] = {}
        total_loss_val = 0.0

        cap_grad = float(self.cfg.t2_max_grad_ratio) > 0.0

        # Guard every flat gradient buffer slice against in-flight async NCCL all_reduce!
        # FastFlatGrad places K+context in k_flat.flat[:k_only_end] (reduced by start_async_k_only)
        # and ZMap in k_flat.flat[k_only_end:] (never reduced until k_flat() wait).
        k_async_work = getattr(k_flat, "_async_work", None) if k_flat is not None else None
        k_async_mode = getattr(k_flat, "_async_mode", None) if k_flat is not None else None
        k_only_end = int(getattr(k_flat, "k_only_end", k_flat.flat.numel())) if k_flat is not None else 0
        c_async_work = getattr(c_flat, "_async_work", None) if c_flat is not None else None

        k_only_safe = (k_flat is not None) and (k_async_work is None) and (k_only_end > 0)
        z_only_safe = (
            (k_flat is not None)
            and (k_only_end < int(k_flat.flat.numel()))
            and ((k_async_work is None) or (k_async_mode != "full"))
        )
        c_safe = (c_flat is not None) and (c_async_work is None) and (int(c_flat.flat.numel()) > 0)

        active_k = self.needs_k_grad_on_step(step)
        active_c = self.needs_c_grad_on_step(step)
        active_z = (do_t1 and (not bool(self.cfg.t1_detach_z))) or (
            do_periodic
            and (
                (self.cfg.has_mode("interior_born_cone") and self.cfg.t2_grad_scope != "c_rate_only")
                or (self.cfg.has_mode("az_n3") and self.cfg.t4_grad_scope == "joint_zck")
                or (self.cfg.has_mode("twin_stencil") and self.cfg.t3_grad_scope != "k_only")
            )
        )

        # Only clone slices that are either audited on this step OR can actually receive theory gradients!
        snap_k = k_only_safe and (want_audit or (cap_grad and active_k))
        snap_z = z_only_safe and (want_audit or (cap_grad and active_z))
        snap_c = c_safe and (want_audit or (cap_grad and active_c))

        pre_k_only = k_flat.flat[:k_only_end].detach().clone() if snap_k else None
        pre_z_only = k_flat.flat[k_only_end:].detach().clone() if snap_z else None
        pre_c = c_flat.flat.detach().clone() if snap_c else None

        # 1. T1: Zero-sampling differentiable rate-head structural prior (rank-diverse probes under DDP!)
        want_t1_stats = bool(want_stats)
        if do_t1:
            assert self.t1 is not None
            ht_t1 = float(self.cfg.t1_every)
            loss_t1, m_t1 = self.t1.compute_loss(
                c_model, zmap, step=step + int(rank) * 7919, want_stats=want_t1_stats
            )
            if loss_t1.requires_grad:
                c_guarded = (pre_c is not None) and cap_grad
                z_guarded = (not active_z) or ((pre_z_only is not None) and cap_grad)
                if want_t1_stats:
                    t1_fin = math.isfinite(float(m_t1.get("t1_total", float("nan"))))
                elif c_guarded and z_guarded:
                    t1_fin = True
                else:
                    t1_fin = bool(torch.isfinite(loss_t1).item())
                if t1_fin:
                    scaled_t1 = (w_scale * float(self.cfg.t1_weight) * ht_t1 / float(max(world_size, 1))) * loss_t1
                    scaled_t1.backward()
            if want_t1_stats:
                total_loss_val += float(self.cfg.t1_weight) * float(m_t1.get("t1_total", 0.0))
                metrics.update(m_t1)

        # 2. Periodic T2 / T4 (chunked auxiliary EMA continuous-z' pool) & T3 (4-point twin stencil)
        if do_periodic:
            ht_per = float(self.cfg.every)
            if self.pool_cache is not None:
                val_t24, m_t24 = self._run_t2_t4(
                    step,
                    network=network,
                    ema=ema,
                    k_trainer=k_trainer,
                    ucat=ucat,
                    device=device,
                    backward_scale=w_scale * ht_per / float(max(world_size, 1)),
                    rank=rank,
                )
                total_loss_val += val_t24
                metrics.update(m_t24)

            if self.t3 is not None and last_batch is not None:
                ch_b, rows_cpu_b, phys_cpu_b = last_batch
                loss_t3, m_t3 = self.t3.compute_loss_on_batch(
                    ch_b,
                    rows_cpu_b,
                    phys_cpu_b,
                    c_model=c_model,
                    k_model=k_model,
                    context=context,
                    zmap=zmap,
                    k_trainer=k_trainer,
                    ucat=ucat,
                    device=device,
                    step=step + rank * 7919,
                )
                if torch.isfinite(loss_t3) and loss_t3.requires_grad:
                    scaled_t3 = (w_scale * float(self.cfg.t3_weight) * ht_per / float(max(world_size, 1))) * loss_t3
                    scaled_t3.backward()
                total_loss_val += float(self.cfg.t3_weight) * float(m_t3.get("t3_loss", 0.0))
                metrics.update(m_t3)

        # Optional protective gradient-norm cap (keeps ||grad_theory|| <= max_ratio * ||grad_nll||!)
        # Strictly touches ONLY slices not owned by an in-flight async NCCL all_reduce, with ZERO host syncs
        # when want_audit=False!
        with torch.no_grad():
            audit_keys: list[str] = []
            audit_vals: list[torch.Tensor] = []
            max_r = float(self.cfg.t2_max_grad_ratio)
            if pre_k_only is not None and k_flat is not None:
                rk_t = self._apply_grad_ratio_cap_and_audit(
                    k_flat.flat[:k_only_end], pre_k_only, cap_grad=cap_grad, max_ratio=max_r, want_audit=want_audit
                )
                if rk_t is not None:
                    audit_keys.append("grad_ratio_k")
                    audit_vals.append(rk_t)

            if pre_z_only is not None and k_flat is not None:
                rz_t = self._apply_grad_ratio_cap_and_audit(
                    k_flat.flat[k_only_end:], pre_z_only, cap_grad=cap_grad, max_ratio=max_r, want_audit=want_audit
                )
                if rz_t is not None:
                    audit_keys.append("grad_ratio_z")
                    audit_vals.append(rz_t)

            if pre_c is not None and c_flat is not None:
                rc_t = self._apply_grad_ratio_cap_and_audit(
                    c_flat.flat, pre_c, cap_grad=cap_grad, max_ratio=max_r, want_audit=want_audit
                )
                if rc_t is not None:
                    audit_keys.append("grad_ratio_c")
                    audit_vals.append(rc_t)

            if audit_vals:
                for ak, av in zip(audit_keys, torch.stack(audit_vals).tolist()):
                    metrics[ak] = float(av)

        # Emit 'total' only when active theory penalties reported complete stats (avoids 0.0 dilution when t1_every > 1)
        if (do_t1 or do_periodic) and (not do_t1 or want_t1_stats):
            metrics["total"] = total_loss_val
        return metrics

    @torch.no_grad()
    def evaluate_validation_diagnostics(
        self,
        *,
        network: nn.ModuleDict,
        k_trainer,
        ucat: dict[str, Any],
        device: torch.device,
        step: int,
    ) -> dict[str, float]:
        """Compute EMA validation theory diagnostics (vertex / interior / extrap) for ``val_ema/theory_*``."""
        c_model = network["composition"]
        zmap = network["zmap"]
        out: dict[str, float] = {}

        t1_eval = self.t1 or RateHeadTheoryRegularizer(
            self.cfg, self.registry, self.active_channels, c_model=c_model, device=device
        )
        _, m_t1 = t1_eval.compute_loss(c_model, zmap, step=step + 7777, return_by_region=True)
        out.update(m_t1)

        if self.pool_cache is not None and self.pool_cache.entries:
            _, m_t24 = self._run_t2_t4(
                step,
                network=network,
                ema=None,
                k_trainer=k_trainer,
                ucat=ucat,
                device=device,
                backward_scale=0.0,
            )
            out.update(m_t24)

        return out
