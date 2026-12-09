"""Soft Theory-Penalty Adaptation Layer for ``m2_multichan`` & ``uq_fast``.

Wires soft scattering-theory penalties (Rate-Coupled Full Born, Fixed-Flux Helicity
Positivity Cone, ``nu_mu <-> nu_e`` Lepton Flavor Universality, ``nu <-> nubar``
Charge Symmetry / V-A Helicity Swap, and optional ``n >= 3`` Azimuthal Suppression)
cleanly into:

  1. **Fast 112-D Tangent / Exponential-Tilt Lab** (``TheoryConstrained112DSolver``):
     Jointly optimizes ``eta = (alpha [K_tan], theta_rate [K_rate])`` under Woodbury
     experimental likelihoods, KL regularization, rate-spline priors, and any of the
     9 canonical theory-penalty recipes ``R0..R8`` in < 1-3 s/recipe on CPU.
  2. **Stage-2 ``(z', theta_rate)`` Fisher-Gauss-Newton & Stage-3 LoRA / Full-Weight
     Natural-Gradient Hooks** (``Stage23TheoryAdapter``):
     Provides exact PSD Gauss-Newton curvature ``(g_th, H_th)`` for IP-1 Block A and
     exact zero-sum event backprop weights ``(c_events, c_log_sigma)`` with selectable
     gradient routing (``full``, ``decoupled_z_rate``, ``decoupled_z_c_rate``,
     ``hadron_orth``) for IP-2 Block B.
  3. **Within-Cell Hadron Orthogonalization** (``HadronOrthogonalizer``):
     Solves the November 2026 ``WPN4_s0`` within-bin hadron flattening pathology by
     both (a) using fresh-draw outer-anchor covariance ``Sigma_Born`` (never ``curvar``!)
     and (b) removing within-``(q_mag, omega, E_bin)`` hadron directions from ``K``
     theory gradients (112-D Fisher-split projection) and uniformizing per-event
     backprop weights inside kinematic cells (Stage-3 LoRA).
  4. **Multi-Axis Evaluation & Hadron Preservation Scorecard**:
     Extracts exact multi-channel relativistic invariants and evaluates hadron
     preservation (``p_p, cos_p, dpt, dalpha_t, dphi_t, E_avail`` plus within-cell
     ``sd(log w)`` flattening ratio) alongside Born/Cone/LFU/Charge-Symmetry metrics.

All routines enforce the strict ``[e_lo, 9.0) GeV`` incoming-energy support contract
(9-10 GeV is always excluded) and delegate to ``nutmeg.theory``
whenever available, with an exact reference fallback for isolated unit testing.
"""
from __future__ import annotations

import argparse
import inspect
import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import scipy.linalg as sla
from scipy.optimize import minimize

# ---------------------------------------------------------------------------
# Physical constants & strict energy-support contract
# ---------------------------------------------------------------------------
ENERGY_SUPPORT_HARD_MAX_GEV: float = 9.0
M_MUON_GEV: float = 0.1056583755
M_ELECTRON_GEV: float = 0.00051099895
M_NUCLEON_GEV: float = 0.93891875
M_PROTON_GEV: float = 0.938272088
M_NEUTRON_GEV: float = 0.939565420
M_PION_CH_GEV: float = 0.13957039
M_PION_0_GEV: float = 0.1349768


@dataclass(frozen=True)
class ChannelPhysicsSpec:
    """Per-channel physics metadata for multi-channel Born / LFU / Charge-Symmetry checks."""

    channel: str
    proj_name: str
    tgt_name: str
    proj_pdg: int
    cc_lepton_pdg: int
    lepton_mass_gev: float
    target_A: int
    target_Z: int
    is_antineutrino: bool
    is_electron_beam: bool
    lfu_partner: Optional[str]
    charge_partner: Optional[str]

    @property
    def target_N(self) -> int:
        return int(self.target_A - self.target_Z)

    @property
    def isospin_asym(self) -> float:
        return float(self.target_N - self.target_Z) / float(max(self.target_A, 1))

    @property
    def is_isoscalar(self) -> bool:
        return self.target_A >= 2 and self.target_N == self.target_Z


_TARGET_TABLE: Dict[str, Tuple[int, int]] = {
    "Ar40": (40, 18),
    "C12": (12, 6),
    "O16": (16, 8),
    "p": (1, 1),
    "n": (1, 0),
}

_PROJ_TABLE: Dict[str, Tuple[int, int, float, bool, bool, Optional[str], Optional[str]]] = {
    # proj: (proj_pdg, cc_lep_pdg, m_l_gev, is_anti, is_e_beam, lfu_partner_proj, charge_partner_proj)
    "nu14": (14, 13, M_MUON_GEV, False, False, "nu12", "nu-14"),
    "nu-14": (-14, -13, M_MUON_GEV, True, False, "nu-12", "nu14"),
    "nu12": (12, 11, M_ELECTRON_GEV, False, False, "nu14", "nu-12"),
    "nu-12": (-12, -11, M_ELECTRON_GEV, True, False, "nu-14", "nu12"),
    "e11": (11, 11, M_ELECTRON_GEV, False, True, None, None),
}


def get_channel_physics_spec(channel: str) -> ChannelPhysicsSpec:
    """Resolve exact projectile/target metadata for any ``m2_multichan`` channel name."""
    parts = str(channel).split("_", 1)
    if len(parts) != 2:
        raise ValueError(f"Expected channel '<proj>_<tgt>', got {channel!r}")
    proj_name, tgt_name = parts
    if proj_name not in _PROJ_TABLE:
        raise ValueError(f"Unknown projectile {proj_name!r} in channel {channel!r}")
    if tgt_name not in _TARGET_TABLE:
        raise ValueError(f"Unknown target {tgt_name!r} in channel {channel!r}")
    proj_pdg, cc_lep_pdg, m_l, is_anti, is_e_beam, lfu_p, chg_p = _PROJ_TABLE[proj_name]
    tgt_A, tgt_Z = _TARGET_TABLE[tgt_name]
    lfu_partner = None if lfu_p is None else f"{lfu_p}_{tgt_name}"
    charge_partner = None if chg_p is None else f"{chg_p}_{tgt_name}"
    if tgt_name == "n" and lfu_partner in ("nu12_n", "nu-12_n"):
        lfu_partner = None
    return ChannelPhysicsSpec(
        channel=str(channel),
        proj_name=proj_name,
        tgt_name=tgt_name,
        proj_pdg=proj_pdg,
        cc_lepton_pdg=cc_lep_pdg,
        lepton_mass_gev=m_l,
        target_A=tgt_A,
        target_Z=tgt_Z,
        is_antineutrino=is_anti,
        is_electron_beam=is_e_beam,
        lfu_partner=lfu_partner,
        charge_partner=charge_partner,
    )


def enforce_energy_support(
    e_nu_gev: np.ndarray,
    *,
    e_lo: float = 0.11,
    e_hi: float = ENERGY_SUPPORT_HARD_MAX_GEV,
    allow_high_e: bool = False,
) -> np.ndarray:
    """Return strict boolean mask for ``[e_lo, e_hi) GeV``, enforcing 9-10 GeV exclusion."""
    e_lo_f = float(e_lo)
    e_hi_f = float(e_hi)
    if not allow_high_e and e_hi_f > ENERGY_SUPPORT_HARD_MAX_GEV + 1e-9:
        raise ValueError(
            f"Requested e_hi={e_hi_f:.4f} GeV violates strict 9-10 GeV exclusion "
            f"(max allowed {ENERGY_SUPPORT_HARD_MAX_GEV:.1f} GeV)."
        )
    if e_hi_f <= e_lo_f:
        raise ValueError(f"Invalid energy window [{e_lo_f}, {e_hi_f})")
    e = np.asarray(e_nu_gev, dtype=np.float64)
    return np.isfinite(e) & (e >= e_lo_f) & (e < e_hi_f)


# ---------------------------------------------------------------------------
# Flux Wrapper (Flat, Tabulated Experimental, Discrete Stratified)
# ---------------------------------------------------------------------------
@dataclass
class FluxSpec:
    """Known neutrino flux ``Phi(E)`` on ``[e_lo, e_hi) GeV`` (strictly <= 9.0 GeV unless ``allow_high_e=True``)."""

    name: str
    kind: str  # "flat" | "tabulated" | "discrete"
    e_lo: float
    e_hi: float
    e_edges: Optional[np.ndarray] = None
    phi_vals: Optional[np.ndarray] = None  # density per GeV in each bin
    discrete_energies: Optional[np.ndarray] = None
    discrete_weights: Optional[np.ndarray] = None
    allow_high_e: bool = False

    def __post_init__(self) -> None:
        if (not self.allow_high_e) and self.e_hi > ENERGY_SUPPORT_HARD_MAX_GEV + 1e-9:
            raise ValueError(f"FluxSpec {self.name!r} has e_hi={self.e_hi} > 9.0 GeV")
        if self.e_hi <= self.e_lo:
            raise ValueError(f"FluxSpec {self.name!r} has invalid range [{self.e_lo}, {self.e_hi})")

    @classmethod
    def flat(
        cls,
        e_lo: float = 0.11,
        e_hi: float = ENERGY_SUPPORT_HARD_MAX_GEV,
        name: str = "flat",
        *,
        allow_high_e: bool = False,
    ) -> "FluxSpec":
        return cls(name=name, kind="flat", e_lo=float(e_lo), e_hi=float(e_hi), allow_high_e=bool(allow_high_e))

    @classmethod
    def from_tabulated(
        cls,
        e_edges: np.ndarray,
        phi_vals: np.ndarray,
        *,
        name: str,
        e_lo: float = 0.11,
        e_hi: float = ENERGY_SUPPORT_HARD_MAX_GEV,
        allow_high_e: bool = False,
    ) -> "FluxSpec":
        edges = np.asarray(e_edges, dtype=np.float64).reshape(-1)
        vals = np.maximum(np.asarray(phi_vals, dtype=np.float64).reshape(-1), 0.0)
        if edges.size != vals.size + 1:
            raise ValueError(f"Expected len(e_edges)==len(phi_vals)+1, got {edges.size} vs {vals.size}")
        lo = max(float(e_lo), float(edges[0]))
        hi_cap = float(e_hi) if allow_high_e else min(float(e_hi), ENERGY_SUPPORT_HARD_MAX_GEV)
        hi = min(hi_cap, float(edges[-1]))
        # Clip bins to [lo, hi]
        keep_edges = [lo]
        keep_vals = []
        for i in range(vals.size):
            a = max(float(edges[i]), lo)
            b = min(float(edges[i + 1]), hi)
            if b > a + 1e-12:
                keep_edges.append(b)
                keep_vals.append(float(vals[i]))
        if not keep_vals:
            raise ValueError(f"Tabulated flux {name!r} has no support inside [{lo}, {hi})")
        return cls(
            name=name,
            kind="tabulated",
            e_lo=lo,
            e_hi=hi,
            e_edges=np.asarray(keep_edges, dtype=np.float64),
            phi_vals=np.asarray(keep_vals, dtype=np.float64),
            allow_high_e=bool(allow_high_e),
        )

    @classmethod
    def from_discrete(
        cls,
        energies: Sequence[float],
        weights: Optional[Sequence[float]] = None,
        *,
        name: str = "discrete",
        e_lo: Optional[float] = None,
        e_hi: Optional[float] = None,
        allow_high_e: bool = False,
    ) -> "FluxSpec":
        e_arr = np.asarray(energies, dtype=np.float64).reshape(-1)
        if e_arr.size == 0 or ((not allow_high_e) and np.any(e_arr >= ENERGY_SUPPORT_HARD_MAX_GEV)):
            raise ValueError(f"Discrete energies must be non-empty and < {ENERGY_SUPPORT_HARD_MAX_GEV} GeV")
        w_arr = np.ones_like(e_arr) if weights is None else np.maximum(np.asarray(weights, dtype=np.float64).reshape(-1), 0.0)
        w_arr = w_arr / max(float(np.sum(w_arr)), 1e-300)
        lo = float(np.min(e_arr) - 1e-3) if e_lo is None else float(e_lo)
        hi_raw = float(np.max(e_arr) + 1e-3) if e_hi is None else float(e_hi)
        hi = hi_raw if allow_high_e else min(ENERGY_SUPPORT_HARD_MAX_GEV, hi_raw)
        return cls(
            name=name,
            kind="discrete",
            e_lo=max(lo, 1e-3),
            e_hi=hi,
            discrete_energies=e_arr,
            discrete_weights=w_arr,
            allow_high_e=bool(allow_high_e),
        )

    @classmethod
    def from_bnb(cls, path: str | Path, *, e_lo: float = 0.11, e_hi: float = ENERGY_SUPPORT_HARD_MAX_GEV) -> "FluxSpec":
        from nutmeg.uq.microboone_2609_40237 import BNBFluxSpectrum

        fl = BNBFluxSpectrum.from_txt(path)
        edges = np.concatenate([fl.e_lo, fl.e_hi[-1:]])
        return cls.from_tabulated(edges, fl.flux_density, name="bnb", e_lo=e_lo, e_hi=e_hi)

    @classmethod
    def from_minerva_le(cls, path: str | Path, *, e_lo: float = 0.11, e_hi: float = ENERGY_SUPPORT_HARD_MAX_GEV) -> "FluxSpec":
        from nutmeg.uq.external_ch_experiments import ExternalFluxSpectrum

        p = Path(path)
        data_dir = p.parent if p.is_file() else p
        fl = ExternalFluxSpectrum.load_minerva_le_2016(data_dir, e_min_support=float(e_lo), e_max_support=float(e_hi))
        edges = np.concatenate([fl.e_lo, fl.e_hi[-1:]])
        density = fl.phi_bin / np.maximum(fl.de, 1e-12)
        return cls.from_tabulated(edges, density, name="minerva_le", e_lo=e_lo, e_hi=e_hi)

    @classmethod
    def from_t2k_nd280(cls, path: str | Path, *, e_lo: float = 0.11, e_hi: float = ENERGY_SUPPORT_HARD_MAX_GEV) -> "FluxSpec":
        from nutmeg.uq.external_ch_experiments import ExternalFluxSpectrum

        p = Path(path)
        data_dir = p.parent if p.is_file() else p
        fl = ExternalFluxSpectrum.load_t2k_2016(data_dir, e_min_support=float(e_lo), e_max_support=float(e_hi))
        edges = np.concatenate([fl.e_lo, fl.e_hi[-1:]])
        density = fl.phi_bin / np.maximum(fl.de, 1e-12)
        return cls.from_tabulated(edges, density, name="t2k_nd280", e_lo=e_lo, e_hi=e_hi)

    def eval(self, e_gev: np.ndarray) -> np.ndarray:
        """Evaluate flux density ``Phi(E)`` at energies ``e_gev``."""
        e = np.asarray(e_gev, dtype=np.float64)
        inside = (e >= self.e_lo) & (e < self.e_hi)
        if self.kind == "flat":
            return np.where(inside, 1.0, 0.0)
        if self.kind == "tabulated":
            assert self.e_edges is not None and self.phi_vals is not None
            idx = np.searchsorted(self.e_edges, e, side="right") - 1
            ok = inside & (idx >= 0) & (idx < self.phi_vals.size)
            out = np.zeros_like(e, dtype=np.float64)
            out[ok] = self.phi_vals[idx[ok]]
            return out
        if self.kind == "discrete":
            assert self.discrete_energies is not None and self.discrete_weights is not None
            # Snap to nearest discrete line within tolerance
            out = np.zeros_like(e, dtype=np.float64)
            d = np.abs(e[..., None] - self.discrete_energies)
            nearest = np.argmin(d, axis=-1)
            min_d = np.take_along_axis(d, nearest[..., None], axis=-1)[..., 0]
            ok = min_d < 5e-3
            out[ok] = self.discrete_weights[nearest[ok]]
            return out
        raise ValueError(f"Unknown FluxSpec kind={self.kind!r}")

    def integral(self, lo: Optional[float] = None, hi: Optional[float] = None) -> float:
        a = self.e_lo if lo is None else max(float(lo), self.e_lo)
        b = self.e_hi if hi is None else min(float(hi), self.e_hi)
        if b <= a:
            return 0.0
        if self.kind == "flat":
            return float(b - a)
        if self.kind == "tabulated":
            assert self.e_edges is not None and self.phi_vals is not None
            lo_b = np.maximum(self.e_edges[:-1], a)
            hi_b = np.minimum(self.e_edges[1:], b)
            de = np.maximum(hi_b - lo_b, 0.0)
            return float(np.sum(self.phi_vals * de))
        if self.kind == "discrete":
            assert self.discrete_energies is not None and self.discrete_weights is not None
            m = (self.discrete_energies >= a) & (self.discrete_energies <= b)
            return float(np.sum(self.discrete_weights[m]))
        raise ValueError(f"Unknown FluxSpec kind={self.kind!r}")

    def pdf(self, e_gev: np.ndarray) -> np.ndarray:
        z = max(self.integral(), 1e-300)
        return self.eval(e_gev) / z

    def __call__(self, e_gev: np.ndarray) -> np.ndarray:
        return self.eval(e_gev)

    def quadrature_nodes(self, lo: float, hi: float, n_quad: int = 96) -> Tuple[np.ndarray, np.ndarray]:
        """Return ``(E_nodes, w_nodes)`` integrating ``int_{lo}^{hi} f(E) Phi(E) dE``."""
        a = max(float(lo), self.e_lo)
        b = min(float(hi), self.e_hi)
        if b <= a:
            return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
        if self.kind == "discrete":
            assert self.discrete_energies is not None and self.discrete_weights is not None
            m = (self.discrete_energies >= a - 1e-9) & (self.discrete_energies <= b + 1e-9)
            return self.discrete_energies[m].copy(), self.discrete_weights[m].copy()
        if self.kind == "tabulated":
            assert self.e_edges is not None and self.phi_vals is not None
            # 2-point Gauss-Legendre inside each active tabulated bin (exact for piecewise-const Phi * cubic)
            gl_x = np.array([-1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0)], dtype=np.float64)
            lo_b = np.maximum(self.e_edges[:-1], a)
            hi_b = np.minimum(self.e_edges[1:], b)
            de = hi_b - lo_b
            keep = (de > 1e-12) & (self.phi_vals > 0.0)
            if not np.any(keep):
                return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
            mid = 0.5 * (lo_b[keep] + hi_b[keep])
            half = 0.5 * de[keep]
            nodes = (mid[:, None] + half[:, None] * gl_x[None, :]).reshape(-1)
            weights = np.repeat(half * self.phi_vals[keep], 2)
            return nodes, weights
        # Flat flux: Gauss-Legendre in log-E space for high accuracy near threshold
        x, w = np.polynomial.legendre.leggauss(int(n_quad))
        la, lb = math.log(a), math.log(b)
        ln_e = 0.5 * (lb - la) * x + 0.5 * (lb + la)
        e_nodes = np.exp(ln_e)
        w_nodes = 0.5 * (lb - la) * w * e_nodes  # dE = E d(ln E), Phi(E)=1
        return e_nodes, w_nodes

    def sample_energies(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Draw ``n`` energies from normalized ``Phi(E) / int Phi dE``."""
        if self.kind == "flat":
            return rng.uniform(self.e_lo, self.e_hi, size=int(n))
        if self.kind == "tabulated":
            assert self.e_edges is not None and self.phi_vals is not None
            de = self.e_edges[1:] - self.e_edges[:-1]
            probs = self.phi_vals * de
            probs = probs / max(float(np.sum(probs)), 1e-300)
            b_idx = rng.choice(self.phi_vals.size, size=int(n), p=probs)
            u = rng.uniform(0.0, 1.0, size=int(n))
            return self.e_edges[b_idx] + u * de[b_idx]
        if self.kind == "discrete":
            assert self.discrete_energies is not None and self.discrete_weights is not None
            return rng.choice(self.discrete_energies, size=int(n), p=self.discrete_weights)
        raise ValueError(f"Unknown FluxSpec kind={self.kind!r}")


# ---------------------------------------------------------------------------
# Unified Multi-Channel Event Kinematics & Hadron Preservation Scorecard
# ---------------------------------------------------------------------------
def extract_multichan_kinematics(
    pdg: np.ndarray,
    p4_lab: np.ndarray,
    slot_mask: np.ndarray,
    e_nu_gev: np.ndarray,
    channel: str,
    *,
    beam_dir: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Extract exact multi-channel lepton, transfer ``(|q|, omega, Q^2, y, W, phi_q)``,
    and CC0pi hadron kinematics (``p_p1, cos_p1, dpt, dalpha_t, dphi_t, e_avail``).

    Works identically for all 18 trained neutrino channels (``nu14, nu-14, nu12, nu-12``)
    with beam along ``+z`` (or custom ``beam_dir [N, 3]``).
    """
    spec = get_channel_physics_spec(channel)
    pdg_a = np.asarray(pdg, dtype=np.int64)
    p4 = np.asarray(p4_lab, dtype=np.float64)
    mask = np.asarray(slot_mask, dtype=bool)
    e_nu = np.asarray(e_nu_gev, dtype=np.float64).reshape(-1)
    n_ev, m_max = pdg_a.shape

    if beam_dir is None:
        b_hat = np.zeros((n_ev, 3), dtype=np.float64)
        b_hat[:, 2] = 1.0
    else:
        b_hat = np.asarray(beam_dir, dtype=np.float64)
        if b_hat.ndim == 1:
            b_hat = np.broadcast_to(b_hat[None, :], (n_ev, 3)).copy()
        b_hat = b_hat / np.maximum(np.linalg.norm(b_hat, axis=1, keepdims=True), 1e-12)

    p_nu_vec = e_nu[:, None] * b_hat  # [N, 3]
    p3 = p4[:, :, 1:4]
    p_mag = np.linalg.norm(p3, axis=2)

    # Identify outgoing primary lepton (CC charged lepton OR NC scattered neutrino)
    is_cc_lep = mask & (pdg_a == spec.cc_lepton_pdg)
    has_cc = np.any(is_cc_lep, axis=1)
    is_nc_lep = mask & (pdg_a == spec.proj_pdg) & (~has_cc[:, None])
    lep_cand = is_cc_lep | is_nc_lep
    lep_score = np.where(lep_cand, p_mag, -1.0)
    lep_idx = np.argmax(lep_score, axis=1)
    has_lep = np.any(lep_cand, axis=1)

    ar = np.arange(n_ev)
    lep_p4 = np.where(has_lep[:, None], p4[ar, lep_idx], np.nan)
    lep_p3 = lep_p4[:, 1:4]
    e_lep = lep_p4[:, 0]
    p_lep = np.linalg.norm(lep_p3, axis=1)
    cos_lep = np.where(
        has_lep & (p_lep > 1e-12),
        np.clip(np.sum(lep_p3 * b_hat, axis=1) / np.maximum(p_lep, 1e-12), -1.0, 1.0),
        np.nan,
    )

    omega = e_nu - e_lep
    q_vec = p_nu_vec - lep_p3
    q_mag = np.linalg.norm(q_vec, axis=1)
    q2 = np.maximum(q_mag ** 2 - omega ** 2, 0.0)
    y = np.where(e_nu > 1e-12, omega / np.maximum(e_nu, 1e-12), np.nan)
    w2 = M_NUCLEON_GEV ** 2 + 2.0 * M_NUCLEON_GEV * omega - q2
    w_rec = np.where(np.isfinite(w2), np.sqrt(np.maximum(w2, 0.0)), np.nan)
    domega = omega - (np.sqrt(M_NUCLEON_GEV ** 2 + q_mag ** 2) - M_NUCLEON_GEV)

    # Hadron multiplicities & leading proton / pion kinematics
    is_p = mask & (pdg_a == 2212)
    is_n = mask & (pdg_a == 2112)
    is_pi_ch = mask & (np.abs(pdg_a) == 211)
    is_pi_0 = mask & (pdg_a == 111)
    is_pi = is_pi_ch | is_pi_0
    is_gamma = mask & (pdg_a == 22)
    is_had = mask & (np.abs(pdg_a) > 20) & (pdg_a < 1000000000)

    n_p = is_p.sum(axis=1).astype(np.int32)
    n_n = is_n.sum(axis=1).astype(np.int32)
    n_pi = is_pi.sum(axis=1).astype(np.int32)

    # Leading proton
    p_p_score = np.where(is_p, p_mag, -1.0)
    p1_idx = np.argmax(p_p_score, axis=1)
    has_p = n_p >= 1
    p1_p4 = np.where(has_p[:, None], p4[ar, p1_idx], np.nan)
    p1_p3 = p1_p4[:, 1:4]
    p_p1 = np.where(has_p, np.linalg.norm(p1_p3, axis=1), np.nan)
    t_p1 = np.where(has_p, np.maximum(p1_p4[:, 0] - M_PROTON_GEV, 0.0), np.nan)
    cos_p1 = np.where(
        has_p & (p_p1 > 1e-12),
        np.clip(np.sum(p1_p3 * b_hat, axis=1) / np.maximum(p_p1, 1e-12), -1.0, 1.0),
        np.nan,
    )

    # Single Transverse Variables (CC + >=1p)
    lep_pt_vec = lep_p3 - np.sum(lep_p3 * b_hat, axis=1, keepdims=True) * b_hat
    p1_pt_vec = p1_p3 - np.sum(p1_p3 * b_hat, axis=1, keepdims=True) * b_hat
    dpt_vec = lep_pt_vec + p1_pt_vec
    lep_pt = np.linalg.norm(lep_pt_vec, axis=1)
    p1_pt = np.linalg.norm(p1_pt_vec, axis=1)
    dpt = np.where(has_cc & has_p, np.linalg.norm(dpt_vec, axis=1), np.nan)
    cos_alpha = np.clip(
        -np.sum(lep_pt_vec * dpt_vec, axis=1) / np.maximum(lep_pt * np.linalg.norm(dpt_vec, axis=1), 1e-12),
        -1.0,
        1.0,
    )
    cos_phi = np.clip(
        -np.sum(lep_pt_vec * p1_pt_vec, axis=1) / np.maximum(lep_pt * p1_pt, 1e-12),
        -1.0,
        1.0,
    )
    dalpha_t = np.where(has_cc & has_p, np.degrees(np.arccos(cos_alpha)), np.nan)
    dphi_t = np.where(has_cc & has_p, np.degrees(np.arccos(cos_phi)), np.nan)

    # Available hadronic energy E_avail = sum(KE_p) + sum(KE_pi+-) + sum(E_pi0) + sum(E_gamma)
    e_all = p4[:, :, 0]
    ke_p = np.where(is_p, np.maximum(e_all - M_PROTON_GEV, 0.0), 0.0)
    ke_pic = np.where(is_pi_ch, np.maximum(e_all - M_PION_CH_GEV, 0.0), 0.0)
    e_pi0 = np.where(is_pi_0, np.maximum(e_all, 0.0), 0.0)
    e_gam = np.where(is_gamma, np.maximum(e_all, 0.0), 0.0)
    e_avail = (ke_p + ke_pic + e_pi0 + e_gam).sum(axis=1)

    # q-frame azimuth phi_q of leading visible hadron (proton > charged pion > any hadron)
    had_score = np.where(is_p, p_mag + 100.0, np.where(is_had, p_mag, -1.0))
    h1_idx = np.argmax(had_score, axis=1)
    has_h1 = np.any(is_had, axis=1)
    h1_p3 = np.where(has_h1[:, None], p3[ar, h1_idx], np.nan)

    q_hat = q_vec / np.maximum(q_mag[:, None], 1e-12)
    # Lepton scattering plane normal: y_q = (p_nu x p_lep) / |p_nu x p_lep|
    n_plane = np.cross(p_nu_vec, lep_p3)
    n_plane_norm = np.linalg.norm(n_plane, axis=1, keepdims=True)
    y_q = n_plane / np.maximum(n_plane_norm, 1e-12)
    x_q = np.cross(y_q, q_hat)
    hx = np.sum(h1_p3 * x_q, axis=1)
    hy = np.sum(h1_p3 * y_q, axis=1)
    phi_q = np.where(has_lep & has_h1 & (n_plane_norm[:, 0] > 1e-10) & (q_mag > 1e-10), np.arctan2(hy, hx), np.nan)

    return {
        "e_nu": e_nu,
        "has_cc": has_cc,
        "is_nc": has_lep & (~has_cc),
        "has_lep": has_lep,
        "e_lep": e_lep,
        "p_lep": p_lep,
        "cos_lep": cos_lep,
        "omega": omega,
        "q_mag": q_mag,
        "q2": q2,
        "y": y,
        "w_rec": w_rec,
        "domega": domega,
        "phi_q": phi_q,
        "n_p": n_p,
        "n_n": n_n,
        "n_pi": n_pi,
        "p_p1": p_p1,
        "t_p1": t_p1,
        "cos_p1": cos_p1,
        "dpt": dpt,
        "dalpha_t": dalpha_t,
        "dphi_t": dphi_t,
        "e_avail": e_avail,
    }


def _weighted_hist_l1(x: np.ndarray, w_a: np.ndarray, w_b: np.ndarray, mask: np.ndarray, n_bins: int = 20) -> Dict[str, float]:
    m = mask & np.isfinite(x) & (w_a >= 0.0) & (w_b >= 0.0)
    if int(np.sum(m)) < 30:
        return {"l1": float("nan"), "mean_a": float("nan"), "mean_b": float("nan"), "delta_mean": float("nan")}
    xv = x[m]
    wa = w_a[m]
    wb = w_b[m]
    sa = float(np.sum(wa))
    sb = float(np.sum(wb))
    if sa <= 1e-300 or sb <= 1e-300:
        return {"l1": float("nan"), "mean_a": float("nan"), "mean_b": float("nan"), "delta_mean": float("nan")}
    wa = wa / sa
    wb = wb / sb
    q_lo, q_hi = np.quantile(xv, [0.01, 0.99])
    if q_hi <= q_lo + 1e-9:
        return {"l1": 0.0, "mean_a": float(np.sum(wa * xv)), "mean_b": float(np.sum(wb * xv)), "delta_mean": 0.0}
    edges = np.linspace(q_lo, q_hi, int(n_bins) + 1)
    ha, _ = np.histogram(xv, bins=edges, weights=wa)
    hb, _ = np.histogram(xv, bins=edges, weights=wb)
    ha = ha / max(float(np.sum(ha)), 1e-300)
    hb = hb / max(float(np.sum(hb)), 1e-300)
    ma = float(np.sum(wa * xv))
    mb = float(np.sum(wb * xv))
    return {
        "l1": float(0.5 * np.sum(np.abs(ha - hb))),
        "mean_a": ma,
        "mean_b": mb,
        "delta_mean": ma - mb,
    }


def compute_within_cell_logw_sd(
    w_cand: np.ndarray,
    w_base: np.ndarray,
    ce_ids: np.ndarray,
    *,
    min_cell_count: int = 8,
) -> Dict[str, float]:
    """Measure within-``(q_mag, omega, E_bin)`` spread of ``log(w_cand / w_base)``.

    Direct diagnostic for the November 2026 ``WPN4_s0`` within-bin hadron-flattening
    pathology (where median within-cell ``sd(log r)`` collapsed ``0.310 -> 0.157``).
    """
    wc = np.asarray(w_cand, dtype=np.float64).reshape(-1)
    wb = np.asarray(w_base, dtype=np.float64).reshape(-1)
    ce = np.asarray(ce_ids, dtype=np.int64).reshape(-1)
    ok = (wc > 1e-300) & (wb > 1e-300) & (ce >= 0)
    if int(np.sum(ok)) < min_cell_count:
        return {"median_sd_logr": 0.0, "mean_sd_logr": 0.0, "n_cells": 0}
    log_r = np.log(wc[ok] / wb[ok])
    ce_ok = ce[ok]
    uniq, inv, counts = np.unique(ce_ok, return_inverse=True, return_counts=True)
    # Vectorized within-cell variance
    sum_x = np.bincount(inv, weights=log_r, minlength=uniq.size)
    sum_x2 = np.bincount(inv, weights=log_r * log_r, minlength=uniq.size)
    good = counts >= int(min_cell_count)
    if not np.any(good):
        return {"median_sd_logr": 0.0, "mean_sd_logr": 0.0, "n_cells": 0}
    mean_x = sum_x[good] / counts[good]
    var_x = np.maximum(sum_x2[good] / counts[good] - mean_x * mean_x, 0.0)
    sd_arr = np.sqrt(var_x)
    return {
        "median_sd_logr": float(np.median(sd_arr)),
        "mean_sd_logr": float(np.mean(sd_arr)),
        "n_cells": int(sd_arr.size),
    }


def evaluate_hadron_preservation_scorecard(
    kin: Mapping[str, np.ndarray],
    w_cand: np.ndarray,
    w_ref: np.ndarray,
    *,
    w_base: Optional[np.ndarray] = None,
    w_unconstrained: Optional[np.ndarray] = None,
    ce_ids: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Evaluate held-out CC0pi hadron kinematics & within-cell weight flattening.

    Checks ``p_p1, cos_p1, dpt, dalpha_t, dphi_t, e_avail`` against ``w_ref`` (truth or
    base) AND reports within-cell ``sd(log r)`` + flattening ratio vs unconstrained.
    """
    has_cc = np.asarray(kin["has_cc"], dtype=bool)
    cc0pi = has_cc & (np.asarray(kin["n_pi"]) == 0)
    cc0pi_1p = cc0pi & (np.asarray(kin["n_p"]) >= 1)

    obs_specs = [
        ("p_p1", cc0pi_1p),
        ("cos_p1", cc0pi_1p),
        ("dpt", cc0pi_1p),
        ("dalpha_t", cc0pi_1p),
        ("dphi_t", cc0pi_1p),
        ("e_avail", cc0pi),
    ]
    per_obs: Dict[str, Dict[str, float]] = {}
    l1_vals: List[float] = []
    for name, mask in obs_specs:
        if name not in kin:
            continue
        st = _weighted_hist_l1(np.asarray(kin[name], dtype=np.float64), w_cand, w_ref, mask)
        per_obs[name] = st
        if math.isfinite(st["l1"]):
            l1_vals.append(st["l1"])

    out: Dict[str, Any] = {
        "mean_hadron_l1": float(np.mean(l1_vals)) if l1_vals else float("nan"),
        "max_hadron_l1": float(np.max(l1_vals)) if l1_vals else float("nan"),
        "per_observable": per_obs,
    }
    if ce_ids is not None and w_base is not None:
        st_cand = compute_within_cell_logw_sd(w_cand, w_base, ce_ids)
        out["within_cell_logr"] = st_cand
        if w_unconstrained is not None:
            st_unc = compute_within_cell_logw_sd(w_unconstrained, w_base, ce_ids)
            denom = max(float(st_unc["median_sd_logr"]), 1e-9)
            out["within_cell_flattening_ratio"] = float(st_cand["median_sd_logr"] / denom)
            out["within_cell_unconstrained_median_sd"] = float(st_unc["median_sd_logr"])
    return out


# ---------------------------------------------------------------------------
# Canonical 9-Recipe Registry (R0 .. R8)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TheoryRecipeSpec:
    """Complete, serializable specification of a soft theory-penalty adaptation recipe."""

    name: str
    short_id: str
    description: str
    born_mode: str = "none"  # "none" | "shape_only" | "rate_coupled"
    use_cone: bool = False
    use_lfu: bool = False
    use_charge_sym: bool = False
    use_az_n3: bool = False
    gradient_routing: str = "full"  # "full" | "decoupled_z_rate" | "decoupled_z_c_rate" | "hadron_orth"
    loss_shape: str = "quadratic"  # "quadratic" | "huber" | "deadzone_huber" | "augmented_lagrangian"
    lam_born: float = 0.0
    lam_cone: float = 0.0
    lam_lfu: float = 0.0
    lam_charge: float = 0.0
    lam_az: float = 0.0
    k_max_legendre: int = 6
    huber_delta: float = 3.0
    born_deadzone_tau: float = 0.0
    pair_anchor_diff: bool = False
    cone_margin: float = 0.0
    al_budget_z: float = 2.0
    al_rho: float = 1.0
    al_outer_iters: int = 1
    hadron_orth_mode: str = "soft_fisher"  # "soft_fisher" | "hard_proj"
    hadron_orth_tau: float = 0.50
    scale_by_dof: bool = True
    use_fresh_anchor_cov: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def with_overrides(self, **kwargs: Any) -> "TheoryRecipeSpec":
        d = asdict(self)
        for k, v in kwargs.items():
            if k not in d:
                raise KeyError(f"Unknown TheoryRecipeSpec field {k!r}")
            d[k] = v
        return TheoryRecipeSpec(**d)


RECIPE_REGISTRY: Dict[str, TheoryRecipeSpec] = {
    "R0_unconstrained": TheoryRecipeSpec(
        name="R0_unconstrained",
        short_id="R0",
        description="Unconstrained baseline (current uq-solver-fast-v1 / 112D).",
        born_mode="none",
        use_cone=False,
        gradient_routing="full",
    ),
    "R1_shape_only_born": TheoryRecipeSpec(
        name="R1_shape_only_born",
        short_id="R1",
        description="Naive shape-only Full Born (control verifying rate-shape failure mode).",
        born_mode="shape_only",
        use_cone=False,
        gradient_routing="full",
        lam_born=1.0,
    ),
    "R2_rate_coupled_born": TheoryRecipeSpec(
        name="R2_rate_coupled_born",
        short_id="R2",
        description="Rate-coupled Full Born with fresh-draw outer-anchor covariance Sigma_Born.",
        born_mode="rate_coupled",
        use_cone=False,
        gradient_routing="full",
        lam_born=1.0,
    ),
    "R3_positivity_cone": TheoryRecipeSpec(
        name="R3_positivity_cone",
        short_id="R3",
        description="Fixed-Phi Helicity Positivity Cone one-sided hinge ONLY (zero bias on physical PSD W).",
        born_mode="rate_coupled",
        use_cone=True,
        gradient_routing="full",
        lam_born=0.0,
        lam_cone=1.0,
    ),
    "R4_born_plus_cone": TheoryRecipeSpec(
        name="R4_born_plus_cone",
        short_id="R4",
        description="Joint Rate-coupled Full Born + Helicity Positivity Cone.",
        born_mode="rate_coupled",
        use_cone=True,
        gradient_routing="full",
        lam_born=1.0,
        lam_cone=1.0,
    ),
    "R5_decoupled_born_cone": TheoryRecipeSpec(
        name="R5_decoupled_born_cone",
        short_id="R5",
        description="Parameter-decoupled Born + Cone acting ONLY on (z', C, theta_rate) — ZERO gradient to K hadrons.",
        born_mode="rate_coupled",
        use_cone=True,
        gradient_routing="decoupled_z_c_rate",
        lam_born=1.0,
        lam_cone=1.0,
    ),
    "R6_hadron_orth_born_cone": TheoryRecipeSpec(
        name="R6_hadron_orth_born_cone",
        short_id="R6",
        description="Within-cell hadron-orthogonalized Born + Cone on full 112D / LoRA (preserves lepton K, blocks hadron flattening).",
        born_mode="rate_coupled",
        use_cone=True,
        gradient_routing="hadron_orth",
        lam_born=1.0,
        lam_cone=1.0,
        hadron_orth_mode="hard_proj",
        hadron_orth_tau=0.85,
    ),
    "R7_robust_huber_al_born_cone": TheoryRecipeSpec(
        name="R7_robust_huber_al_born_cone",
        short_id="R7",
        description="Robust Huber-clipped + Augmented-Lagrangian Born + Cone (tolerates finite-sample / non-Born nuclear slack).",
        born_mode="rate_coupled",
        use_cone=True,
        gradient_routing="hadron_orth",
        hadron_orth_mode="hard_proj",
        hadron_orth_tau=0.85,
        loss_shape="augmented_lagrangian",
        lam_born=1.0,
        lam_cone=1.0,
        huber_delta=3.0,
        al_budget_z=2.0,
        al_rho=0.5,
        al_outer_iters=3,
    ),
    "R8_multichan_full_theory": TheoryRecipeSpec(
        name="R8_multichan_full_theory",
        short_id="R8",
        description="Multi-channel Born + Cone + nu_mu<->nu_e LFU + nu<->nubar Charge Symmetry (hadron-orthogonalized).",
        born_mode="rate_coupled",
        use_cone=True,
        use_lfu=True,
        use_charge_sym=True,
        gradient_routing="hadron_orth",
        hadron_orth_mode="hard_proj",
        hadron_orth_tau=0.85,
        loss_shape="huber",
        lam_born=1.0,
        lam_cone=1.0,
        lam_lfu=1.0,
        lam_charge=1.0,
        huber_delta=3.5,
    ),
    "R9_anchored_multichan": TheoryRecipeSpec(
        name="R9_anchored_multichan",
        short_id="R9",
        description=(
            "Wave-2 anchored multi-channel: unpaired rate-coupled Full Born + unpaired unit-norm "
            "Positivity Cone + anchor-paired (excess-above-base) LFU & Charge-Symmetry + hadron-orth."
        ),
        born_mode="rate_coupled",
        use_cone=True,
        use_lfu=True,
        use_charge_sym=True,
        pair_anchor_diff=True,
        gradient_routing="hadron_orth",
        hadron_orth_mode="hard_proj",
        hadron_orth_tau=0.85,
        loss_shape="huber",
        lam_born=1.0,
        lam_cone=1.0,
        lam_lfu=1.0,
        lam_charge=1.0,
        huber_delta=3.5,
        cone_margin=0.0,
    ),
    "R9_full_anchored_multichan": TheoryRecipeSpec(
        name="R9_full_anchored_multichan",
        short_id="R9_full",
        description=(
            "Conservative full-routing anchored multi-channel (exact 1-block L-BFGS-B): unpaired Full Born + "
            "Positivity Cone + anchor-paired LFU & Charge-Symmetry."
        ),
        born_mode="rate_coupled",
        use_cone=True,
        use_lfu=True,
        use_charge_sym=True,
        pair_anchor_diff=True,
        gradient_routing="full",
        loss_shape="huber",
        lam_born=1.0,
        lam_cone=1.0,
        lam_lfu=1.0,
        lam_charge=1.0,
        huber_delta=3.5,
        cone_margin=0.0,
    ),
    "R10_deadzone_anchored_theory": TheoryRecipeSpec(
        name="R10_deadzone_anchored_theory",
        short_id="R10",
        description=(
            "Wave-2 truth-floor dead-zone anchored theory: R9 + smooth C^1 Born dead-zone Huber "
            "(tau=0.75 per component -> zero penalty inside truth noise floor, restores >2s violations)."
        ),
        born_mode="rate_coupled",
        use_cone=True,
        use_lfu=True,
        use_charge_sym=True,
        pair_anchor_diff=True,
        gradient_routing="hadron_orth",
        hadron_orth_mode="hard_proj",
        hadron_orth_tau=0.85,
        loss_shape="deadzone_huber",
        lam_born=1.0,
        lam_cone=1.0,
        lam_lfu=1.0,
        lam_charge=1.0,
        huber_delta=3.0,
        born_deadzone_tau=0.75,
        cone_margin=0.0,
    ),
    "R10_full_deadzone_anchored": TheoryRecipeSpec(
        name="R10_full_deadzone_anchored",
        short_id="R10_full",
        description=(
            "Conservative full-routing truth-floor dead-zone anchored theory (exact 1-block L-BFGS-B): "
            "R9_full + smooth C^1 Born dead-zone Huber (tau=0.75)."
        ),
        born_mode="rate_coupled",
        use_cone=True,
        use_lfu=True,
        use_charge_sym=True,
        pair_anchor_diff=True,
        gradient_routing="full",
        loss_shape="deadzone_huber",
        lam_born=1.0,
        lam_cone=1.0,
        lam_lfu=1.0,
        lam_charge=1.0,
        huber_delta=3.0,
        born_deadzone_tau=0.75,
        cone_margin=0.0,
    ),
}

_SHORT_TO_NAME: Dict[str, str] = {spec.short_id: name for name, spec in RECIPE_REGISTRY.items()}


def list_recipes() -> List[str]:
    return list(RECIPE_REGISTRY.keys())


def get_recipe(name_or_id: str, **overrides: Any) -> TheoryRecipeSpec:
    key = str(name_or_id).strip()
    if key in _SHORT_TO_NAME:
        key = _SHORT_TO_NAME[key]
    if key not in RECIPE_REGISTRY:
        raise KeyError(f"Unknown recipe {name_or_id!r}; expected one of {list_recipes()} or R0..R10")
    spec = RECIPE_REGISTRY[key]
    return spec.with_overrides(**overrides) if overrides else spec


# ---------------------------------------------------------------------------
# Within-Cell Hadron-Orthogonalization Operator (Recipe R6 / R7 / R8)
# ---------------------------------------------------------------------------
def build_ce_cell_ids(
    q_mag: np.ndarray,
    omega: np.ndarray,
    has_cc: np.ndarray,
    e_nu: np.ndarray,
    *,
    cell_ids: Optional[np.ndarray] = None,
    dq: float = 0.20,
    dw: float = 0.10,
    n_ebins: int = 16,
    e_lo: float = 0.11,
    e_hi: float = ENERGY_SUPPORT_HARD_MAX_GEV,
    allow_high_e: bool = False,
) -> np.ndarray:
    """Assign each event a joint ``(q_mag, omega, CC/NC, ln E)`` kinematic cell ID (``-1`` if invalid)."""
    e = np.asarray(e_nu, dtype=np.float64)
    q = np.asarray(q_mag, dtype=np.float64)
    w = np.asarray(omega, dtype=np.float64)
    cc = np.asarray(has_cc, dtype=bool)
    ok = (
        enforce_energy_support(e, e_lo=e_lo, e_hi=e_hi, allow_high_e=allow_high_e)
        & np.isfinite(q)
        & np.isfinite(w)
        & (q > 0.0)
        & (w >= 0.0)
    )

    if cell_ids is None:
        iq = np.clip(np.floor(q / float(dq)).astype(np.int64), 0, 99)
        iw = np.clip(np.floor(w / float(dw)).astype(np.int64), 0, 99)
        c_id = np.where(ok, (cc.astype(np.int64) * 10000) + iq * 100 + iw, -1)
    else:
        c_id = np.where(ok & (np.asarray(cell_ids, dtype=np.int64) >= 0), np.asarray(cell_ids, dtype=np.int64), -1)

    log_edges = np.linspace(math.log(max(e_lo, 1e-3)), math.log(e_hi), int(n_ebins) + 1)
    eb = np.clip(np.searchsorted(log_edges, np.log(np.maximum(e, 1e-6)), side="right") - 1, 0, int(n_ebins) - 1)
    return np.where(c_id >= 0, c_id * int(n_ebins) + eb, -1)


@dataclass
class HadronOrthogonalizer:
    """Fisher-split within-cell hadron orthogonalization operator for the ``K`` tangent block.

    Decomposes the ``K``-block Fisher matrix ``F_K`` into within-``(q, omega, E)``
    hadron variance ``F_had`` and between-cell lepton variance ``F_K - F_had`` via
    the generalized eigenproblem ``F_had v = lambda F_K v`` (``lambda in [0, 1]``).
    """

    k_slice: slice
    proj_k: np.ndarray  # [n_k, n_k] symmetric linear filter in K coordinates
    f_had_k: np.ndarray  # [n_k, n_k]
    f_tot_k: np.ndarray  # [n_k, n_k]
    hadron_eigenvals: np.ndarray  # [n_k] fraction of Fisher info within-(q, omega, E) cells
    mode: str
    hard_tau: float
    n_cells_used: int
    basis_lep: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float64))
    basis_had: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float64))
    inv_lep: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float64))
    inv_had: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float64))

    @classmethod
    def from_scores(
        cls,
        psi: np.ndarray,
        w0: np.ndarray,
        ce_ids: np.ndarray,
        k_slice: slice,
        *,
        mode: str = "soft_fisher",
        hard_tau: float = 0.50,
        min_cell_count: int = 4,
        ridge: float = 1e-6,
    ) -> "HadronOrthogonalizer":
        psi_k = np.asarray(psi[:, k_slice], dtype=np.float64)
        n_ev, n_k = psi_k.shape
        w = np.maximum(np.asarray(w0, dtype=np.float64).reshape(-1), 0.0)
        ce = np.asarray(ce_ids, dtype=np.int64).reshape(-1)
        ok = (w > 0.0) & (ce >= 0)

        if n_k == 0 or int(np.sum(ok)) < min_cell_count:
            eye = np.eye(n_k, dtype=np.float64)
            return cls(
                k_slice=k_slice,
                proj_k=eye,
                f_had_k=np.zeros((n_k, n_k)),
                f_tot_k=eye,
                hadron_eigenvals=np.zeros(n_k),
                mode=mode,
                hard_tau=hard_tau,
                n_cells_used=0,
                basis_lep=eye,
                basis_had=np.zeros((n_k, 0), dtype=np.float64),
                inv_lep=eye,
                inv_had=np.zeros((0, n_k), dtype=np.float64),
            )

        wk = w[ok]
        wk = wk / max(float(np.sum(wk)), 1e-300)
        pk = psi_k[ok]
        ce_ok = ce[ok]

        # Global K Fisher on valid events
        mu_glob = wk @ pk
        pk_c = pk - mu_glob[None, :]
        f_tot = (pk_c * wk[:, None]).T @ pk_c
        f_tot = 0.5 * (f_tot + f_tot.T) + float(ridge) * np.eye(n_k)

        # Within-cell centered K Fisher
        uniq, inv, counts = np.unique(ce_ok, return_inverse=True, return_counts=True)
        good_cells = counts >= int(min_cell_count)
        n_cells_used = int(np.sum(good_cells))
        if n_cells_used == 0:
            eye = np.eye(n_k, dtype=np.float64)
            return cls(
                k_slice=k_slice,
                proj_k=eye,
                f_had_k=np.zeros((n_k, n_k)),
                f_tot_k=f_tot,
                hadron_eigenvals=np.zeros(n_k),
                mode=mode,
                hard_tau=hard_tau,
                n_cells_used=0,
                basis_lep=eye,
                basis_had=np.zeros((n_k, 0), dtype=np.float64),
                inv_lep=eye,
                inv_had=np.zeros((0, n_k), dtype=np.float64),
            )

        w_cell = np.bincount(inv, weights=wk, minlength=uniq.size)
        cell_sum = np.zeros((uniq.size, n_k), dtype=np.float64)
        np.add.at(cell_sum, inv, pk * wk[:, None])
        cell_mean = np.divide(cell_sum, np.maximum(w_cell[:, None], 1e-300))

        ev_good = good_cells[inv]
        w_eff = wk[ev_good]
        w_eff = w_eff / max(float(np.sum(w_eff)), 1e-300)
        pk_within = pk[ev_good] - cell_mean[inv[ev_good]]
        f_had = (pk_within * w_eff[:, None]).T @ pk_within
        f_had = 0.5 * (f_had + f_had.T)

        # Generalized eigenproblem F_had v = lam F_tot v via Cholesky whitening of F_tot
        L_tot = sla.cholesky(f_tot, lower=True)
        L_inv = sla.solve_triangular(L_tot, np.eye(n_k), lower=True)
        M = L_inv @ f_had @ L_inv.T
        M = 0.5 * (M + M.T)
        evals, evecs = np.linalg.eigh(M)
        evals = np.clip(evals, 0.0, 1.0)

        keep_hard = evals < float(hard_tau)
        if mode == "hard_proj":
            keep_w = keep_hard.astype(np.float64)
        elif mode == "soft_fisher":
            keep_w = np.clip(1.0 - evals, 0.0, 1.0)
        else:
            raise ValueError(f"Unknown hadron_orth_mode={mode!r}")

        # Exact Fisher-orthogonal contravariant split B = L_inv.T @ V = [basis_lep | basis_had]
        # with exact dual inverse B^{-1} = V.T @ L_tot.T = [inv_lep; inv_had].
        v_lep = evecs[:, keep_hard]
        v_had = evecs[:, ~keep_hard]
        basis_lep = L_inv.T @ v_lep
        basis_had = L_inv.T @ v_had
        inv_lep = v_lep.T @ L_tot.T
        inv_had = v_had.T @ L_tot.T

        # In original K gradient coordinates (covariant): P_grad = L_tot @ V diag(keep_w) V^T @ L_inv
        proj_k = L_tot @ (evecs * keep_w[None, :]) @ evecs.T @ L_inv
        return cls(
            k_slice=k_slice,
            proj_k=proj_k,
            f_had_k=f_had,
            f_tot_k=f_tot,
            hadron_eigenvals=evals,
            mode=mode,
            hard_tau=float(hard_tau),
            n_cells_used=n_cells_used,
            basis_lep=basis_lep,
            basis_had=basis_had,
            inv_lep=inv_lep,
            inv_had=inv_had,
        )

    def project_grad(self, grad_alpha: np.ndarray) -> np.ndarray:
        g = np.array(grad_alpha, dtype=np.float64, copy=True)
        g[self.k_slice] = self.proj_k @ g[self.k_slice]
        return g

    def project_jacobian(self, jac_alpha: np.ndarray) -> np.ndarray:
        """Project right columns ``jac[:, k_slice]`` so GN step ``J^T W J`` stays hadron-orthogonal."""
        J = np.array(jac_alpha, dtype=np.float64, copy=True)
        J[:, self.k_slice] = J[:, self.k_slice] @ self.proj_k.T
        return J

    def hadron_leakage_fraction(self, grad_alpha: np.ndarray) -> float:
        gk = np.asarray(grad_alpha[self.k_slice], dtype=np.float64)
        denom = float(gk @ (self.f_tot_k @ gk))
        if denom <= 1e-30:
            return 0.0
        num = float(gk @ (self.f_had_k @ gk))
        return float(np.clip(num / denom, 0.0, 1.0))


def uniformize_event_weights_within_cells(
    c_events: np.ndarray,
    ce_ids: np.ndarray,
    *,
    valid_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Replace per-event backprop weights ``c_events`` with cell-constant averages in each ``(c, E)`` cell.

    Properties:
      1. Exact cell-sum preservation: ``sum_{i in cell} c_out[i] == sum_{i in cell} c_in[i]``.
      2. Exact global zero-sum preservation: ``sum_i c_out[i] == sum_i c_in[i] == 0``.
      3. Zero differential leverage across hadrons sharing the same ``(q_mag, omega, E_bin)`` cell!
    """
    c_in = np.asarray(c_events, dtype=np.float64).reshape(-1)
    ce = np.asarray(ce_ids, dtype=np.int64).reshape(-1)
    ok = (ce >= 0) if valid_mask is None else (np.asarray(valid_mask, dtype=bool) & (ce >= 0))
    c_out = np.zeros_like(c_in)
    if not np.any(ok):
        return c_out
    ce_ok = ce[ok]
    uniq, inv, counts = np.unique(ce_ok, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=c_in[ok], minlength=uniq.size)
    means = sums / np.maximum(counts.astype(np.float64), 1.0)
    c_out[ok] = means[inv]
    # Preserve exact zero-sum if any invalid events carried nonzero weight
    unassigned = (~ok) & (np.abs(c_in) > 0.0)
    if np.any(unassigned):
        c_out[unassigned] = c_in[unassigned]
    return c_out


# ---------------------------------------------------------------------------
# Reference / Backend-Delegated Full-Born + Positivity Cone + Multi-Channel Evaluator
# ---------------------------------------------------------------------------
def _energy_floor_exact(
    q_mag: np.ndarray,
    omega: np.ndarray,
    lepton_mass_gev: float,
    *,
    p_cut: float = 0.0,
    e_bank_min: float = 0.11,
) -> np.ndarray:
    """Exact kinematic threshold ``E_lo(|q|, omega, m_l, p_cut, e_bank_min)``."""
    q = np.asarray(q_mag, dtype=np.float64)
    w = np.asarray(omega, dtype=np.float64)
    m2 = float(lepton_mass_gev) ** 2
    diff = q - w
    valid = diff > 1e-9
    e_kin = np.where(valid, 0.5 * (q + w) + 0.5 * m2 / np.where(valid, diff, 1.0), np.inf)
    e_cut = w + math.sqrt(float(p_cut) ** 2 + m2)
    return np.maximum(np.maximum(e_kin, e_cut), float(e_bank_min))


def _legendre_poly_matrix(u: np.ndarray, k_max: int) -> np.ndarray:
    """Evaluate Legendre polynomials ``P_0(u) .. P_{k_max}(u)`` -> shape ``[N, k_max + 1]``."""
    u_a = np.asarray(u, dtype=np.float64).reshape(-1)
    out = np.empty((u_a.size, int(k_max) + 1), dtype=np.float64)
    out[:, 0] = 1.0
    if k_max >= 1:
        out[:, 1] = u_a
    for k in range(2, int(k_max) + 1):
        out[:, k] = ((2 * k - 1) * u_a * out[:, k - 1] - (k - 1) * out[:, k - 2]) / float(k)
    return out


def _exact_finite_ml_cone_envelope_and_deriv(
    u: float,
    q_mag: float,
    omega: float,
    m_l: float,
) -> Tuple[float, float]:
    """Exact C^1 convex lower envelope ``h_exact(u)`` and derivative ``dh/du`` of the finite-``m_l`` PSD cone.

    Verified against 12,000 extremal rank-1 PSD hadronic tensors ``W_{mu nu} = J_mu J_nu^* >= 0``
    (0 false positives, exact Legendre-Fenchel duality to ``1.4e-17``):
      ``(C, B, A) in K_exact  <=>  C >= 0  and  A - C * h_exact((B - b_0 C) / C) >= 0``
    where ``Q^2 = q^2 - w^2 > 0``, ``c = 0.5*(Q^2 + m_l^2)``, ``b_0 = -2*w*c/Q^2``.
    For ``m_l -> 0``, falls back smoothly to the exact massless conserved-current triangle lower envelope.
    """
    q = float(q_mag)
    w = float(omega)
    q2 = max(q * q - w * w, 1e-12)
    m2 = float(m_l) * float(m_l)
    c = 0.5 * (q2 + m2)

    a_plus = (c * q * q - c * c + w * c * q) / q2
    a_minus = (c * q * q - c * c - w * c * q) / q2

    if m2 <= 1e-12 * q2:
        # Exact massless lower V-hull of the triangle conv{(-q, a_+), (0, -Q^2/4), (+q, a_-)}:
        #   h_L(u) = -Q^2/4 - ((q + w) / 2) * u   for u <= 0  (connects (-q, a_+) to (0, -Q^2/4))
        #   h_R(u) = -Q^2/4 + ((q - w) / 2) * u   for u >= 0  (connects (0, -Q^2/4) to (+q, a_-))
        # Combined with the exact massless upper edge s_S >= 0 <=> A + (w/2) B - (Q^2/4) C <= 0
        # in _exact_finite_ml_cone_margins_and_grads, this defines the EXACT closed massless triangle!
        if u <= 0.0:
            sl = -0.5 * (q + w)
            return -0.25 * q2 + sl * u, sl
        sl = 0.5 * (q - w)
        return -0.25 * q2 + sl * u, sl

    a0 = (w * w * c * c) / (q2 * q2) - (c * q * q) / (2.0 * q2)
    k1 = -(w * c) / q2
    k2 = c / (2.0 * m2)
    d = q * abs(1.0 - m2 / q2)

    def _parab(x: float) -> Tuple[float, float]:
        return a0 + k1 * x + k2 * x * x, k1 + 2.0 * k2 * x

    if m2 <= 2.0 * q2:
        u1 = -q - d
        u2 = -q + d
        u3 = q - d
        u4 = q + d
        if u <= u1 or (u2 <= u <= u3) or u >= u4:
            return _parab(u)
        if u1 < u <= -q:
            sl = k1 + 2.0 * k2 * u1
            return a_plus + sl * (u + q), sl
        if -q < u < u2:
            sl = k1 + 2.0 * k2 * u2
            return a_plus + sl * (u + q), sl
        if u3 < u <= q:
            sl = k1 + 2.0 * k2 * u3
            return a_minus + sl * (u - q), sl
        # q < u < u4
        sl = k1 + 2.0 * k2 * u4
        return a_minus + sl * (u - q), sl

    # m_l^2 > 2 Q^2: inner parabolic arc vanishes, replaced on [-q, q] by exact chord
    u1 = -q - d
    u4 = q + d
    if u <= u1 or u >= u4:
        return _parab(u)
    if u1 < u <= -q:
        sl = k1 + 2.0 * k2 * u1
        return a_plus + sl * (u + q), sl
    if -q < u < q:
        sl = (a_minus - a_plus) / max(2.0 * q, 1e-12)
        return a_plus + sl * (u + q), sl
    sl = k1 + 2.0 * k2 * u4
    return a_minus + sl * (u - q), sl


def _build_cone_supporting_facets(
    q_mag: float,
    omega: float,
    m_l: float,
    *,
    dedup_cos: float = 0.995,
) -> np.ndarray:
    """Return ``(K, 3)`` unit-norm supporting half-space normals ``n_r`` with ``n_r @ (C, B, A) >= 0`` for all PSD ``W``.

    Precomputing exact unit-norm supporting hyperplanes (each paired with its OWN fixed anchor SE
    ``se_r = sqrt(n_r^T Sigma_cba n_r)``) cancels the ``O(1 / m_e^2)`` vertical-wall slope singularity
    identically for electrons (``nu12``), muons (``nu14``), and strictly massless (NC) channels:
      - Zero ``10^6`` SE mismatch when a noisy ``nu12`` cell steps across ``|u| = q``,
      - 0.000% false positives on all physical PSD hadronic tensors ``W^{mu nu} >= 0`` (outer tangents),
      - Exact ``C^1`` convex quadratic hinge with constant ``O(1)`` gradient & exact PSD GN Hessian.
    """
    q = float(q_mag)
    w = float(omega)
    q2 = max(q * q - w * w, 1e-12)
    m2 = float(m_l) * float(m_l)
    c = 0.5 * (q2 + m2)
    b0 = -(2.0 * w * c) / q2
    a_plus = (c * q * q - c * c + w * c * q) / q2
    a_minus = (c * q * q - c * c - w * c * q) / q2

    raw_normals: List[np.ndarray] = [np.array([1.0, 0.0, 0.0], dtype=np.float64)]  # C >= 0

    def _from_line(u0: float, y0: float, slope: float) -> np.ndarray:
        v = np.array([slope * (u0 + b0) - y0, -slope, 1.0], dtype=np.float64)
        return v / max(float(np.linalg.norm(v)), 1e-30)

    if m2 <= 2.0 * q2:
        # Inner-left & inner-right supporting tangents (exact analytic limit as m_l -> 0!)
        s2 = -c * (q + w) / q2
        s3 = c * (q - w) / q2
        raw_normals.append(_from_line(-q, a_plus, s2))
        raw_normals.append(_from_line(+q, a_minus, s3))

        # Outer-left & outer-right walls multiplied through by m2/c -> ZERO 1/m_l^2 singularity!
        m2_over_c = m2 / max(c, 1e-30)
        alpha1 = -(m2 * w) / q2 - q * (2.0 - m2 / q2)
        v1 = np.array([alpha1 * (-q + b0) - m2_over_c * a_plus, -alpha1, m2_over_c], dtype=np.float64)
        raw_normals.append(v1 / max(float(np.linalg.norm(v1)), 1e-30))

        alpha4 = -(m2 * w) / q2 + q * (2.0 - m2 / q2)
        v4 = np.array([alpha4 * (q + b0) - m2_over_c * a_minus, -alpha4, m2_over_c], dtype=np.float64)
        raw_normals.append(v4 / max(float(np.linalg.norm(v4)), 1e-30))

        # For genuine finite-m_l arcs (e.g. muons where m2/q2 > 1e-3), add inner-parabola supporting tangents
        if m2 > 1e-3 * q2:
            a0 = (w * w * c * c) / (q2 * q2) - (c * q * q) / (2.0 * q2)
            k1 = -(w * c) / q2
            k2 = c / (2.0 * m2)
            u3 = q * (m2 / q2)
            for u_t in (-0.5 * u3, 0.0, 0.5 * u3):
                y_t = a0 + k1 * u_t + k2 * u_t * u_t
                s_t = k1 + 2.0 * k2 * u_t
                raw_normals.append(_from_line(u_t, y_t, s_t))
    else:
        # m_l^2 > 2 Q^2: inner chord + O(1) outer tangents
        s_ch = (a_minus - a_plus) / max(2.0 * q, 1e-12)
        raw_normals.append(_from_line(-q, a_plus, s_ch))
        raw_normals.append(_from_line(-q, a_plus, -c * (w + q) / q2))
        raw_normals.append(_from_line(+q, a_minus, c * (q - w) / q2))

    # Exact massless upper edge s_S >= 0 (active ONLY when strictly massless m2 <= 1e-12 * q2!)
    if m2 <= 1e-12 * q2:
        vu = np.array([0.25 * q2, -0.5 * w, -1.0], dtype=np.float64)
        raw_normals.append(vu / max(float(np.linalg.norm(vu)), 1e-30))

    # Deduplicate nearly-parallel faces so collapsed m_e / boundary facets are never double-counted
    kept: List[np.ndarray] = []
    for n_vec in raw_normals:
        if not np.all(np.isfinite(n_vec)):
            continue
        if any(float(n_vec @ prev) > float(dedup_cos) for prev in kept):
            continue
        kept.append(n_vec)
    return np.vstack(kept)


def _exact_finite_ml_cone_margins_and_grads(
    cba: np.ndarray,
    cov_cba: np.ndarray,
    q_mag: float,
    omega: float,
    m_l: float,
) -> Dict[str, Any]:
    """Compute exact finite-``m_l`` PSD cone margins ``(g_C, g_env)``, standard errors, z-scores, and gradients wrt ``(C, B, A)``.

    Margins are positive inside the exact PSD cone ``K_exact`` and negative outside:
      1. ``g_C = C >= 0``
      2. ``g_env = A - C * h_exact((B - b_0 * C) / C) >= 0`` (homogeneous degree-1 in ``(C, B, A)``!)
    Notice ``dg_env/d(C, B, A)`` is exact everywhere (Euler homogeneous theorem):
      ``dg_env/dA = 1``
      ``dg_env/dB = -h'(u)``
      ``dg_env/dC = -(h(u) - (u + b_0) * h'(u))``  where ``u = (B - b_0 C) / C_eff``!
    """
    C, B, A = float(cba[0]), float(cba[1]), float(cba[2])
    q = float(q_mag)
    w = float(omega)
    q2 = max(q * q - w * w, 1e-12)
    m2 = float(m_l) * float(m_l)
    c_val = 0.5 * (q2 + m2)
    b0 = -(2.0 * w * c_val) / q2

    se_C = math.sqrt(max(float(cov_cba[0, 0]), 1e-30))
    z_C = C / se_C
    g_C_grad = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    # Smoothly clamp denominator for C near 0 so evaluation stays finite even for wild trial steps
    c_floor = max(1e-6 * se_C, 1e-12)
    if C > c_floor:
        u = (B - b0 * C) / C
        h_val, hp = _exact_finite_ml_cone_envelope_and_deriv(u, q, w, m_l)
        g_env = A - C * h_val
        # Exact partial derivatives of A - C * h((B - b0*C)/C):
        # du/dB = 1/C, du/dC = -B/C^2 = -(u + b0)/C
        g_env_grad = np.array([-(h_val - (u + b0) * hp), -hp, 1.0], dtype=np.float64)
    else:
        # Fallback when C <= 0: require A >= 0 (boundary at C=0 is B=0, A>=0)
        g_env = A
        g_env_grad = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    var_env = max(float(g_env_grad @ (cov_cba @ g_env_grad)), 1e-30)
    se_env = math.sqrt(var_env)
    z_env = g_env / se_env

    # Exact massless upper edge s_S >= 0 <=> g_upper = (Q^2 / 4) C - (w / 2) B - A >= 0 (active ONLY when m_l == 0!)
    is_massless = m2 <= 1e-12 * q2
    if is_massless:
        g_upper_grad = np.array([0.25 * q2, -0.5 * w, -1.0], dtype=np.float64)
        g_upper = float(g_upper_grad @ np.array([C, B, A], dtype=np.float64))
        se_upper = math.sqrt(max(float(g_upper_grad @ (cov_cba @ g_upper_grad)), 1e-30))
        z_upper = g_upper / se_upper
        min_z = float(min(z_C, z_env, z_upper))
    else:
        g_upper_grad = np.zeros(3, dtype=np.float64)
        g_upper = float("inf")
        se_upper = 1.0
        z_upper = float("inf")
        min_z = float(min(z_C, z_env))

    return {
        "is_massless": bool(is_massless),
        "z_C": float(z_C),
        "z_env": float(z_env),
        "z_upper": float(z_upper),
        "g_C": float(C),
        "g_env": float(g_env),
        "g_upper": float(g_upper),
        "se_C": float(se_C),
        "se_env": float(se_env),
        "se_upper": float(se_upper),
        "g_C_grad": g_C_grad,
        "g_env_grad": g_env_grad,
        "g_upper_grad": g_upper_grad,
        "min_z": min_z,
    }


def _cba_to_helicity_matrix(q_mag: float, omega: float, is_anti: bool = False) -> np.ndarray:
    """Massless-limit 3x3 linear map ``(C, B, A) -> (s_L, s_R, s_S)`` (diagnostic / conserved-limit summary)."""
    q = float(q_mag)
    w = float(omega)
    a_p = q - w
    a_m = -(q + w)
    M_fwd = np.array(
        [
            [1.0, 1.0, 2.0],
            [a_p, a_m, -2.0 * w],
            [0.25 * a_p * a_p, 0.25 * a_m * a_m, 0.5 * (w * w - q * q)],
        ],
        dtype=np.float64,
    )
    if is_anti:
        M_fwd = M_fwd[:, [1, 0, 2]]
    return np.linalg.inv(M_fwd)


def compose_pool_event_weights(
    pool_measure: str,
    *,
    logp_cur: np.ndarray,
    logp_anchor: np.ndarray,
    ok: np.ndarray,
    sigma_tot_cur: Optional[float] = None,
    sigma_tot_anchor: float = 1.0,
    delta_rate_cur: Optional[np.ndarray] = None,
    delta_rate_anchor: Optional[np.ndarray] = None,
    flux_vals: Optional[np.ndarray] = None,
    q_e_vals: Optional[np.ndarray] = None,
    sigma_e_cur: Optional[np.ndarray] = None,
    clip_logw: float = 8.0,
) -> Tuple[np.ndarray, float, float]:
    """Compose exact unbiased Born event weights & global cross-section scale without double-counting.

    Implements all three pool-measure contracts verified in theory audit #15:
      - ``"flux_weighted"`` (Case A: pool drawn from ``Phi(E) * sigma_0(E) * p_0(x|E) / sigma_bar_0``):
        ``logp_cur`` already includes ``-nll_s + delta_cur`` (joint) or ``log_sigma_cur`` (cond),
        so ``w_i = softmax(logp_cur - logp_anchor)`` and ``scale = sigma_tot_cur``. ZERO double-counting!
      - ``"native_free_s"`` (Case B: unweighted native ``m2_multichan`` draw ``2 M_T p_{C,0}(s) p_0(x|E)``):
        MUST retain ``Phi(E_i) * exp(delta_rate_cur(E_i))`` so ``RateHeadM2`` residuals never fake a Born violation!
      - ``"fixed_e_grid"`` (Case C: fixed/stratified energy pool ``q_E(E) p_0(x|E)``, ``zp_sfac=0``):
        weights by ``(Phi(E_i) / q_E(E_i)) * sigma_e_cur(E_i) * exp(logp_cond_cur - logp_cond_anchor)``.

    Returns ``(w_norm [N], sigma_scale, ess_frac)`` such that ``M_{ck} = sigma_scale * sum_i w_norm[i] * 1_{i in c} P_k(u_i)``.
    """
    lp = np.asarray(logp_cur, dtype=np.float64).reshape(-1)
    lq = np.asarray(logp_anchor, dtype=np.float64).reshape(-1)
    m = np.asarray(ok, dtype=bool).reshape(-1) & np.isfinite(lp) & np.isfinite(lq)
    n_ev = lp.size
    if not np.any(m):
        return np.zeros(n_ev, dtype=np.float64), float(sigma_tot_anchor), 0.0

    mode = str(pool_measure).strip().lower()
    if mode == "flux_weighted":
        dl = np.clip(lp[m] - lq[m], -clip_logw, clip_logw)
        dl = dl - float(np.max(dl))
        ew = np.exp(dl)
        w = np.zeros(n_ev, dtype=np.float64)
        w[m] = ew / max(float(np.sum(ew)), 1e-300)
        scale = float(sigma_tot_anchor if sigma_tot_cur is None else sigma_tot_cur)
    elif mode == "native_free_s":
        if flux_vals is None:
            raise ValueError("native_free_s requires flux_vals = Phi(E_i)")
        phi_v = np.maximum(np.asarray(flux_vals, dtype=np.float64).reshape(n_ev)[m], 0.0)
        d_cur = np.zeros(n_ev, dtype=np.float64) if delta_rate_cur is None else np.asarray(delta_rate_cur, dtype=np.float64).reshape(n_ev)
        dl = np.clip((lp[m] - lq[m]) + d_cur[m], -clip_logw, clip_logw)
        dl_max = float(np.max(dl))
        unnorm = phi_v * np.exp(dl - dl_max)
        s_un = max(float(np.sum(unnorm)), 1e-300)
        w = np.zeros(n_ev, dtype=np.float64)
        w[m] = unnorm / s_un
        # Average unnormalized weight gives exact integral int Phi(E) sigma(E) dE (up to constant I_ref)
        scale = float(sigma_tot_anchor) * math.exp(dl_max) * (s_un / max(float(np.sum(m)), 1.0))
    elif mode == "fixed_e_grid":
        if flux_vals is None or q_e_vals is None or sigma_e_cur is None:
            raise ValueError("fixed_e_grid requires flux_vals, q_e_vals, and sigma_e_cur")
        phi_v = np.maximum(np.asarray(flux_vals, dtype=np.float64).reshape(n_ev)[m], 0.0)
        qe_v = np.maximum(np.asarray(q_e_vals, dtype=np.float64).reshape(n_ev)[m], 1e-300)
        sig_v = np.maximum(np.asarray(sigma_e_cur, dtype=np.float64).reshape(n_ev)[m], 0.0)
        dl = np.clip(lp[m] - lq[m], -clip_logw, clip_logw)
        dl_max = float(np.max(dl))
        unnorm = (phi_v / qe_v) * sig_v * np.exp(dl - dl_max)
        s_un = max(float(np.sum(unnorm)), 1e-300)
        w = np.zeros(n_ev, dtype=np.float64)
        w[m] = unnorm / s_un
        scale = math.exp(dl_max) * (s_un / max(float(np.sum(m)), 1.0))
    else:
        raise ValueError(f"Unknown pool_measure={pool_measure!r}")

    ess_frac = float((1.0 / max(float(np.sum(w[m] ** 2)), 1e-300)) / max(float(np.sum(m)), 1.0))
    return w, scale, ess_frac


def _huber_loss_and_deriv(r: np.ndarray, delta: float) -> Tuple[float, np.ndarray]:
    """Smooth Huber loss ``sum_i H_delta(r_i)`` with ``H_delta(r) = 0.5 r^2`` for ``|r| <= delta``."""
    d = max(float(delta), 1e-6)
    abs_r = np.abs(r)
    quad = abs_r <= d
    val = float(np.sum(np.where(quad, 0.5 * r * r, d * (abs_r - 0.5 * d))))
    grad = np.where(quad, r, d * np.sign(r))
    return val, grad


@dataclass
class BornCellGeometry:
    """Precomputed adaptive ``(|q|, omega, is_cc)`` cell & Legendre Born operators anchored on ``r_i = 1``."""

    channel: str
    spec: ChannelPhysicsSpec
    flux: FluxSpec
    k_max: int
    n_cells: int
    n_ev: int
    cell_q_center: np.ndarray  # [C] geometric cell center (key for cross-channel matching)
    cell_w_center: np.ndarray  # [C] geometric cell center
    cell_q_mean: np.ndarray  # [C] event-weighted mean |q| inside cell (unbiased for exact cone!)
    cell_w_mean: np.ndarray  # [C] event-weighted mean omega inside cell
    cell_m_l: np.ndarray  # [C] lepton mass GeV (0 for NC)
    cell_is_cc: np.ndarray  # [C]
    cell_e_lo: np.ndarray  # [C]
    cell_e_hi: np.ndarray  # [C]
    cell_count: np.ndarray  # [C]
    event_cell: np.ndarray  # [N] (-1 if excluded)
    event_pk: np.ndarray  # [N, K+1] Legendre values on active events
    # Per-cell exact orthogonal complement & Born coefficient maps
    pi_perp_list: List[np.ndarray]  # [C] of [n_perp, K+1]
    sigma_perp_inv_sqrt_list: List[np.ndarray]  # [C] of [n_perp, n_perp] (anchor r_i=1 cov!)
    sigma_perp_inv_list: List[np.ndarray]  # [C] of [n_perp, n_perp]
    cba_map_list: List[np.ndarray]  # [C] of [3, K+1]: M_c -> (C_c, B_c, A_c)
    cba_cov_list: List[np.ndarray]  # [C] of [3, 3]: exact MVUE Cov(C, B, A) = (D^T Sigma^{-1} D)^{-1}
    hel_map_list: List[np.ndarray]  # [C] of [3, K+1]: massless diagnostic map M_c -> (s_L, s_R, s_S)
    hel_se_list: List[np.ndarray]  # [C] of [3]
    hel_cov_list: List[np.ndarray]  # [C] of [3, 3]
    cell_event_indices: List[np.ndarray]  # [C] event index lists
    cell_mass_anchor: np.ndarray  # [C] anchor cell mass m_{c,0} = sigma_0 * sum_{i in c} w0_i
    cell_cba_anchor: np.ndarray  # [C, 3] anchor (C_0, B_0, A_0) for fixed denominator scaling
    cell_cone_se_anchor: np.ndarray  # [C, 3] legacy diagnostic anchor SEs
    cell_cone_normals_list: List[np.ndarray]  # [C] of [K_c, 3] unit-norm supporting half-space normals
    cell_cone_se_list: List[np.ndarray]  # [C] of [K_c] exact constant SE per supporting facet
    n_cone_facets: int
    n_born_dof: int
    sigma_tot_anchor: float
    tc_born_op: Optional[Any] = None  # optional nutmeg.theory.BornFreeMultiChannel


def build_born_cell_geometry(
    kin: Mapping[str, np.ndarray],
    channel: str,
    flux: FluxSpec,
    *,
    w0: Optional[np.ndarray] = None,
    sigma_tot_anchor: float = 1.0,
    k_max: int = 6,
    dq: float = 0.25,
    dw: float = 0.125,
    q_max: float = 2.5,
    w_max: float = 2.0,
    min_cell_events: int = 200,
    cc_only: bool = True,
    e_thr_safety: float = 1.05,
    min_e_span_ratio: float = 1.45,
    cov_ridge: float = 1e-4,
    p_cut: float = 0.0,
    attach_tc_backend: bool = True,
) -> BornCellGeometry:
    """Build exact flux-aware ``BornFreeMultiChannel`` cell geometry & fresh-draw anchor covariance.

    Strictly uses ``r_i = 1`` anchor event weights ``w0`` (default uniform ``1/N``) to form
    ``Sigma_Born`` and MVUE ``cba_cov``, eliminating both ``v_ref`` understatement and ``curvar``
    denominator-gaming pathologies. Uses event-weighted cell means ``(q_mean, w_mean)`` for the
    exact finite-``m_l`` PSD positivity cone (zero cell-center bias!).
    """
    spec = get_channel_physics_spec(channel)
    e_nu = np.asarray(kin["e_nu"], dtype=np.float64)
    q_mag = np.asarray(kin["q_mag"], dtype=np.float64)
    omega = np.asarray(kin["omega"], dtype=np.float64)
    has_cc = np.asarray(kin["has_cc"], dtype=bool)
    n_ev = int(e_nu.size)

    if w0 is None:
        w_base = np.full(n_ev, 1.0 / max(n_ev, 1), dtype=np.float64)
    else:
        w_base = np.maximum(np.asarray(w0, dtype=np.float64).reshape(n_ev), 0.0)
        w_base = w_base / max(float(np.sum(w_base)), 1e-300)

    in_e = enforce_energy_support(
        e_nu,
        e_lo=flux.e_lo,
        e_hi=flux.e_hi,
        allow_high_e=bool(getattr(flux, "allow_high_e", False)),
    )
    valid_ev = (
        in_e
        & np.isfinite(q_mag)
        & np.isfinite(omega)
        & (q_mag > omega + 1e-4)
        & (q_mag < q_max)
        & (omega >= 0.0)
        & (omega < w_max)
    )
    if cc_only:
        valid_ev = valid_ev & has_cc
    else:
        valid_ev = valid_ev & np.asarray(kin.get("has_lep", has_cc), dtype=bool)

    nq = max(1, int(math.ceil(q_max / dq)))
    nw = max(1, int(math.ceil(w_max / dw)))
    iq = np.clip(np.floor(q_mag / dq).astype(np.int64), 0, nq - 1)
    iw = np.clip(np.floor(omega / dw).astype(np.int64), 0, nw - 1)

    is_cc_grid = [True] if cc_only else [True, False]
    event_cell = np.full(n_ev, -1, dtype=np.int64)
    event_pk = np.zeros((n_ev, int(k_max) + 1), dtype=np.float64)

    cell_q_c: List[float] = []
    cell_w_c: List[float] = []
    cell_q_m: List[float] = []
    cell_w_m: List[float] = []
    cell_ml: List[float] = []
    cell_cc: List[bool] = []
    cell_elo: List[float] = []
    cell_ehi: List[float] = []
    cell_cnt: List[int] = []
    pi_perp_list: List[np.ndarray] = []
    sig_inv_sqrt_list: List[np.ndarray] = []
    sig_inv_list: List[np.ndarray] = []
    cba_map_list: List[np.ndarray] = []
    cba_cov_list: List[np.ndarray] = []
    hel_map_list: List[np.ndarray] = []
    hel_se_list: List[np.ndarray] = []
    hel_cov_list: List[np.ndarray] = []
    cell_ev_idx_list: List[np.ndarray] = []
    cell_mass0_list: List[float] = []
    cell_cba0_list: List[np.ndarray] = []
    cell_cone_se0_list: List[np.ndarray] = []
    cell_cone_normals_list: List[np.ndarray] = []
    cell_cone_se_list: List[np.ndarray] = []

    phi_int = max(flux.integral(), 1e-300)
    sig_scale = float(sigma_tot_anchor)

    for cc_flag in is_cc_grid:
        m_l = spec.lepton_mass_gev if cc_flag else 0.0
        for jq in range(nq):
            q_lo = jq * dq
            q_hi = (jq + 1) * dq
            for jw in range(nw):
                w_lo = jw * dw
                w_hi = (jw + 1) * dw
                if q_lo <= w_hi + 0.02:
                    continue
                corners_q = np.array([q_lo, q_hi, q_lo, q_hi], dtype=np.float64)
                corners_w = np.array([w_lo, w_lo, w_hi, w_hi], dtype=np.float64)
                e_thr_corners = _energy_floor_exact(corners_q, corners_w, m_l, p_cut=p_cut, e_bank_min=flux.e_lo)
                e_lo_c = float(e_thr_safety * np.max(e_thr_corners))
                e_lo_c = max(e_lo_c, flux.e_lo)
                e_hi_c = float(flux.e_hi)
                if not math.isfinite(e_lo_c) or e_hi_c <= e_lo_c * float(min_e_span_ratio):
                    continue

                in_cell = valid_ev & (has_cc == cc_flag) & (iq == jq) & (iw == jw) & (e_nu >= e_lo_c) & (e_nu < e_hi_c)
                idx_c = np.flatnonzero(in_cell)
                if idx_c.size < int(min_cell_events):
                    continue

                e_nodes, w_nodes = flux.quadrature_nodes(e_lo_c, e_hi_c, n_quad=96)
                if e_nodes.size < 4 or float(np.sum(w_nodes)) <= 1e-300:
                    continue
                ln_lo = math.log(e_lo_c)
                ln_hi = math.log(e_hi_c)
                u_nodes = 2.0 * (np.log(e_nodes) - ln_lo) / (ln_hi - ln_lo) - 1.0
                P_nodes = _legendre_poly_matrix(u_nodes, int(k_max))
                E_inv = np.stack([np.ones_like(e_nodes), 1.0 / e_nodes, 1.0 / (e_nodes ** 2)], axis=1)
                D_mat = (P_nodes.T * w_nodes[None, :]) @ E_inv / phi_int

                U_d, s_d, _ = np.linalg.svd(D_mat, full_matrices=True)
                if s_d.size < 3 or s_d[2] < 1e-10 * s_d[0]:
                    continue
                pi_perp = U_d[:, 3:].T  # [n_perp, K+1]
                n_perp = int(pi_perp.shape[0])
                if n_perp <= 0:
                    continue

                u_ev = 2.0 * (np.log(e_nu[idx_c]) - ln_lo) / (ln_hi - ln_lo) - 1.0
                P_ev = _legendre_poly_matrix(u_ev, int(k_max))

                # Exact outer-anchor covariance Sigma_c (per theory audit #15 §2):
                #   Sigma_raw = sum_{i in c} (sig * w_i)^2 P_i P_i^T
                #   Sigma_c   = Sigma_raw - (sum w_i^2) * (M0_c M0_c^T / sum_{all} w_j^2 ?) -> multinomial term -M0 M0^T / N_eff
                # Projected residual Q_perp^T M_c has exact block-diagonal covariance Q_perp^T Sigma_raw Q_perp!
                w_c = w_base[idx_c]
                wc_sum = max(float(np.sum(w_c)), 1e-300)
                q_mean_c = float(np.sum(w_c * q_mag[idx_c]) / wc_sum)
                w_mean_c = float(np.sum(w_c * omega[idx_c]) / wc_sum)
                if q_mean_c <= w_mean_c + 1e-4:
                    q_mean_c = 0.5 * (q_lo + q_hi)
                    w_mean_c = 0.5 * (w_lo + w_hi)

                M0_c = sig_scale * (w_c @ P_ev)
                cov_M_raw = (sig_scale ** 2) * ((P_ev * (w_c * w_c)[:, None]).T @ P_ev)
                cov_M_raw = 0.5 * (cov_M_raw + cov_M_raw.T)
                n_eff_global = 1.0 / max(float(np.sum(w_base ** 2)), 1e-300)
                cov_M = cov_M_raw - np.outer(M0_c, M0_c) / max(n_eff_global, 1.0)
                cov_M = 0.5 * (cov_M + cov_M.T)
                # Ensure strict PSD on cov_M
                ev_m, U_m = np.linalg.eigh(cov_M)
                floor_m = float(cov_ridge) * max(float(np.trace(cov_M_raw)) / float(k_max + 1), 1e-30)
                cov_M_reg = (U_m * np.maximum(ev_m, floor_m)[None, :]) @ U_m.T
                cov_M_reg = 0.5 * (cov_M_reg + cov_M_reg.T)

                # Orthogonal-complement covariance uses exact Sigma_raw (since Q_perp^T M0 = 0 at Born base!)
                cov_perp = pi_perp @ cov_M_raw @ pi_perp.T
                cov_perp = 0.5 * (cov_perp + cov_perp.T)
                tr_scale = float(np.trace(cov_perp)) / float(max(n_perp, 1))
                cov_perp_reg = cov_perp + float(cov_ridge) * max(tr_scale, 1e-30) * np.eye(n_perp)
                ev_p, U_p = np.linalg.eigh(cov_perp_reg)
                ev_p = np.maximum(ev_p, 1e-18 * max(float(np.max(ev_p)), 1e-30))
                sig_inv_sqrt = (U_p / np.sqrt(ev_p)[None, :]) @ U_p.T
                sig_inv = (U_p / ev_p[None, :]) @ U_p.T
                sig_inv_sqrt = 0.5 * (sig_inv_sqrt + sig_inv_sqrt.T)
                sig_inv = 0.5 * (sig_inv + sig_inv.T)

                # Exact MVUE map M_c -> (C_c, B_c, A_c) and Cov(C, B, A) = (D^T Sigma_c^{-1} D)^{-1}
                W_M = np.linalg.inv(cov_M_reg)
                DtWD = D_mat.T @ W_M @ D_mat
                DtWD = 0.5 * (DtWD + DtWD.T) + 1e-12 * np.eye(3)
                cba_cov = np.linalg.inv(DtWD)
                cba_cov = 0.5 * (cba_cov + cba_cov.T)
                cba_map = cba_cov @ (D_mat.T @ W_M)  # [3, K+1]
                cba0_c = cba_map @ M0_c
                cm0 = _exact_finite_ml_cone_margins_and_grads(cba0_c, cba_cov, q_mean_c, w_mean_c, float(m_l))
                se_env_floor = 0.25 * math.sqrt(max(float(cba_cov[2, 2]), 1e-30))
                cone_se0_c = np.array(
                    [cm0["se_C"], max(cm0["se_env"], se_env_floor), max(cm0["se_upper"], se_env_floor)],
                    dtype=np.float64,
                )
                facets_c = _build_cone_supporting_facets(q_mean_c, w_mean_c, float(m_l))
                se_facets_c = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", facets_c, cba_cov, facets_c), 1e-30))
                se_facets_c = np.maximum(se_facets_c, 1e-12)

                H_cba = _cba_to_helicity_matrix(q_mean_c, w_mean_c, is_anti=spec.is_antineutrino)
                hel_map = H_cba @ cba_map
                hel_cov = hel_map @ cov_M_reg @ hel_map.T
                hel_cov = 0.5 * (hel_cov + hel_cov.T)
                hel_se = np.sqrt(np.maximum(np.diag(hel_cov), 1e-30))

                c_idx = len(cell_q_c)
                event_cell[idx_c] = c_idx
                event_pk[idx_c] = P_ev

                cell_q_c.append(0.5 * (q_lo + q_hi))
                cell_w_c.append(0.5 * (w_lo + w_hi))
                cell_q_m.append(q_mean_c)
                cell_w_m.append(w_mean_c)
                cell_ml.append(float(m_l))
                cell_cc.append(bool(cc_flag))
                cell_elo.append(e_lo_c)
                cell_ehi.append(e_hi_c)
                cell_cnt.append(int(idx_c.size))
                pi_perp_list.append(pi_perp)
                sig_inv_sqrt_list.append(sig_inv_sqrt)
                sig_inv_list.append(sig_inv)
                cba_map_list.append(cba_map)
                cba_cov_list.append(cba_cov)
                hel_map_list.append(hel_map)
                hel_se_list.append(hel_se)
                hel_cov_list.append(hel_cov)
                cell_ev_idx_list.append(idx_c)
                cell_mass0_list.append(float(sig_scale * wc_sum))
                cell_cba0_list.append(cba0_c)
                cell_cone_se0_list.append(cone_se0_c)
                cell_cone_normals_list.append(facets_c)
                cell_cone_se_list.append(se_facets_c)

    # Optionally attach primary nutmeg.theory.BornFreeMultiChannel operator when available
    tc_op = None
    if attach_tc_backend:
        tc = _try_import_theory_constraints()
        if tc is not None and hasattr(tc, "BornFreeMultiChannel"):
            try:
                tc_op = tc.BornFreeMultiChannel(
                    e_nu,
                    q_mag,
                    omega,
                    proj_pdg=spec.proj_pdg,
                    target_A=spec.target_A,
                    is_cc=has_cc,
                    flux=(lambda e_: flux.eval(np.asarray(e_, dtype=np.float64))),
                    base_weights=w_base * float(n_ev),
                    k_max=int(k_max),
                    e_min=float(flux.e_lo),
                    e_max=float(flux.e_hi),
                    p_cut=float(p_cut),
                    margin=float(e_thr_safety),
                    n_min=float(min_cell_events),
                    stratify_by_cc=(not cc_only),
                )
            except Exception:
                tc_op = None

    n_born_dof = int(sum(p.shape[0] for p in pi_perp_list))
    n_cone_facets = int(sum(int(f.shape[0]) for f in cell_cone_normals_list))
    return BornCellGeometry(
        channel=channel,
        spec=spec,
        flux=flux,
        k_max=int(k_max),
        n_cells=len(cell_q_c),
        n_ev=n_ev,
        cell_q_center=np.asarray(cell_q_c, dtype=np.float64),
        cell_w_center=np.asarray(cell_w_c, dtype=np.float64),
        cell_q_mean=np.asarray(cell_q_m, dtype=np.float64),
        cell_w_mean=np.asarray(cell_w_m, dtype=np.float64),
        cell_m_l=np.asarray(cell_ml, dtype=np.float64),
        cell_is_cc=np.asarray(cell_cc, dtype=bool),
        cell_e_lo=np.asarray(cell_elo, dtype=np.float64),
        cell_e_hi=np.asarray(cell_ehi, dtype=np.float64),
        cell_count=np.asarray(cell_cnt, dtype=np.int64),
        event_cell=event_cell,
        event_pk=event_pk,
        pi_perp_list=pi_perp_list,
        sigma_perp_inv_sqrt_list=sig_inv_sqrt_list,
        sigma_perp_inv_list=sig_inv_list,
        cba_map_list=cba_map_list,
        cba_cov_list=cba_cov_list,
        hel_map_list=hel_map_list,
        hel_se_list=hel_se_list,
        hel_cov_list=hel_cov_list,
        cell_event_indices=cell_ev_idx_list,
        cell_mass_anchor=np.asarray(cell_mass0_list, dtype=np.float64),
        cell_cba_anchor=np.stack(cell_cba0_list, axis=0) if cell_cba0_list else np.zeros((0, 3), dtype=np.float64),
        cell_cone_se_anchor=np.stack(cell_cone_se0_list, axis=0) if cell_cone_se0_list else np.zeros((0, 3), dtype=np.float64),
        cell_cone_normals_list=cell_cone_normals_list,
        cell_cone_se_list=cell_cone_se_list,
        n_cone_facets=n_cone_facets,
        n_born_dof=n_born_dof,
        sigma_tot_anchor=sig_scale,
        tc_born_op=tc_op,
    )


def evaluate_born_and_cone_on_weights(
    geom: BornCellGeometry,
    w_events: np.ndarray,
    sigma_tot_scale: float,
    *,
    born_mode: str = "rate_coupled",
    use_cone: bool = True,
    lam_born: float = 1.0,
    lam_cone: float = 1.0,
    loss_shape: str = "quadratic",
    huber_delta: float = 3.0,
    born_deadzone_tau: float = 0.0,
    cone_margin: float = 0.0,
    al_multipliers_born: Optional[np.ndarray] = None,
    al_multipliers_cone: Optional[np.ndarray] = None,
    al_budget_z: float = 2.0,
    al_rho: float = 0.5,
    scale_invariant_cells: bool = True,
    want_grad: bool = True,
) -> Dict[str, Any]:
    """Exact differentiable evaluation of Full-Born Legendre + Exact Finite-``m_l`` PSD Cone penalties.

    When ``scale_invariant_cells=True`` (DEFAULT — eliminates fixed-covariance mass-shrinkage gaming!),
    evaluates exact cell-mass-normalized moments:
      ``M_hat_c = m_{c,0} * (sum_{i in c} w_i P_k(u_i)) / (sum_{i in c} w_i)``
    Properties:
      1. Exact zero-degree homogeneity in both global ``sigma_tot`` AND per-cell total mass ``sum_{i in c} w_i``:
         the optimizer CANNOT shrink unmeasured high-E cross sections to artificially reduce Born residuals!
      2. Preserves exact energy-dependent rate-shape coupling through ``w_i propto sigma_tot(E_i) * p(x_i | E_i)``!
      3. Exact within-cell zero-sum gradient: ``sum_{i in c} w_i (dP/dw_i) == 0`` for every cell ``c``!
      4. Exact finite-``m_l`` C^1 convex lower envelope ``K_exact`` (0 false positives on all PSD ``W``).
    """
    w = np.asarray(w_events, dtype=np.float64).reshape(geom.n_ev)
    S = float(sigma_tot_scale) if born_mode == "rate_coupled" else float(geom.sigma_tot_anchor)

    dP_dw = np.zeros(geom.n_ev, dtype=np.float64) if want_grad else None
    dP_dlog_sig = 0.0

    born_chi2_raw = 0.0
    born_pen = 0.0
    cone_chi2_raw = 0.0
    cone_pen = 0.0
    n_cone_viol_3s = 0
    min_cone_z = float("inf")

    s_hel_all = np.zeros((geom.n_cells, 3), dtype=np.float64)
    cone_z_all = np.zeros((geom.n_cells, 3), dtype=np.float64)  # [z_C, z_env, z_upper] per cell
    cba_all = np.zeros((geom.n_cells, 3), dtype=np.float64)
    whitened_born_res: List[np.ndarray] = []
    cone_hinge_z_list: List[np.ndarray] = []

    born_off = 0
    cone_off = 0
    for c in range(geom.n_cells):
        idx_c = geom.cell_event_indices[c]
        P_c = geom.event_pk[idx_c]
        wc = w[idx_c]
        s_c = max(float(np.sum(wc)), 1e-300)
        if scale_invariant_cells:
            m0_c = float(geom.cell_mass_anchor[c])
            p_bar_c = (wc @ P_c) / s_c
            M_c = m0_c * p_bar_c
        else:
            m0_c = 0.0
            p_bar_c = None
            M_c = S * (wc @ P_c)

        # 1. Full Born orthogonal residual
        pi_p = geom.pi_perp_list[c]
        n_p = int(pi_p.shape[0])
        r_raw = pi_p @ M_c
        z_born = geom.sigma_perp_inv_sqrt_list[c] @ r_raw
        whitened_born_res.append(z_born)
        born_chi2_raw += float(z_born @ z_born)

        dP_dM = np.zeros_like(M_c)
        if float(lam_born) > 0.0 and born_mode != "none":
            if loss_shape == "quadratic":
                born_pen += 0.5 * float(lam_born) * float(z_born @ z_born)
                dz = float(lam_born) * z_born
            elif loss_shape == "huber":
                lv, g_h = _huber_loss_and_deriv(z_born, huber_delta)
                born_pen += float(lam_born) * lv
                dz = float(lam_born) * g_h
            elif loss_shape == "deadzone_huber":
                tau_dz = max(float(born_deadzone_tau), 0.0)
                abs_z = np.abs(z_born)
                exc = np.maximum(abs_z - tau_dz, 0.0) * np.sign(z_born)
                lv, g_h = _huber_loss_and_deriv(exc, huber_delta)
                born_pen += float(lam_born) * lv
                dz = float(lam_born) * g_h * (abs_z > tau_dz).astype(np.float64)
            elif loss_shape == "augmented_lagrangian":
                abs_z = np.abs(z_born)
                exc = np.maximum(abs_z - float(al_budget_z), 0.0) * np.sign(z_born)
                lv, g_h = _huber_loss_and_deriv(exc, huber_delta)
                al_l = (
                    np.zeros(n_p, dtype=np.float64)
                    if al_multipliers_born is None
                    else al_multipliers_born[born_off : born_off + n_p]
                )
                born_pen += float(lam_born) * (float(al_rho) * lv + float(al_l @ exc))
                active_exc = (abs_z > float(al_budget_z)).astype(np.float64)
                dz = float(lam_born) * (float(al_rho) * g_h + al_l) * active_exc
            else:
                raise ValueError(f"Unknown loss_shape={loss_shape!r}")
            dP_dM += pi_p.T @ (geom.sigma_perp_inv_sqrt_list[c].T @ dz)
        born_off += n_p

        # 2. Exact Finite-m_l PSD Positivity Cone: C >= 0 and A - C * h_exact(U/C) >= 0
        cba_c = geom.cba_map_list[c] @ M_c
        cba_all[c] = cba_c
        s_hel_all[c] = geom.hel_map_list[c] @ M_c

        cm = _exact_finite_ml_cone_margins_and_grads(
            cba_c,
            geom.cba_cov_list[c],
            float(geom.cell_q_mean[c]),
            float(geom.cell_w_mean[c]),
            float(geom.cell_m_l[c]),
        )
        # Local exact z-scores for diagnostics; fixed anchor SEs for optimization (exact C^1 grad, zero denominator gaming!)
        z_local = np.array([cm["z_C"], cm["z_env"], cm["z_upper"]], dtype=np.float64)
        cone_z_all[c] = z_local
        min_cone_z = min(min_cone_z, float(cm["min_z"]))
        if float(cm["min_z"]) < -3.0:
            n_cone_viol_3s += 1

        # Exact fixed unit-norm supporting half-spaces n_r @ cba >= 0 (each normalized by its OWN exact constant SE!).
        # Eliminates O(1/m_e^2) cliff on nu12 while remaining 100% C^1 convex with zero denominator gaming.
        F_c = geom.cell_cone_normals_list[c]  # [K_c, 3]
        se_f = geom.cell_cone_se_list[c]  # [K_c]
        k_f = int(F_c.shape[0])
        z_facets = (F_c @ cba_c) / se_f  # [K_c]
        viol = np.maximum(-(z_facets + float(cone_margin)), 0.0)
        cone_hinge_z_list.append(viol)
        cone_chi2_raw += float(viol @ viol)

        if use_cone and float(lam_cone) > 0.0:
            if loss_shape == "quadratic":
                cone_pen += 0.5 * float(lam_cone) * float(viol @ viol)
                dviol = float(lam_cone) * viol
            elif loss_shape in ("huber", "deadzone_huber"):
                lv, g_h = _huber_loss_and_deriv(viol, huber_delta)
                cone_pen += float(lam_cone) * lv
                dviol = float(lam_cone) * g_h
            elif loss_shape == "augmented_lagrangian":
                exc_c = np.maximum(viol - float(al_budget_z), 0.0)
                lv, g_h = _huber_loss_and_deriv(exc_c, huber_delta)
                al_c = (
                    np.zeros(k_f, dtype=np.float64)
                    if al_multipliers_cone is None
                    else al_multipliers_cone[cone_off : cone_off + k_f]
                )
                cone_pen += float(lam_cone) * (float(al_rho) * lv + float(al_c @ exc_c))
                act_c = (viol > float(al_budget_z)).astype(np.float64)
                dviol = float(lam_cone) * (float(al_rho) * g_h + al_c) * act_c
            else:
                raise ValueError(f"Unknown loss_shape={loss_shape!r}")
            act_v = (viol > 0.0).astype(np.float64)
            d_cba = -((dviol * act_v / se_f) @ F_c)
            dP_dM += geom.cba_map_list[c].T @ d_cba
        cone_off += k_f

        if want_grad and float(np.max(np.abs(dP_dM))) > 0.0:
            assert dP_dw is not None
            if scale_invariant_cells:
                assert p_bar_c is not None
                dP_dw[idx_c] += (m0_c / s_c) * ((P_c - p_bar_c[None, :]) @ dP_dM)
            else:
                dP_dw[idx_c] += S * (P_c @ dP_dM)
                if born_mode == "rate_coupled":
                    dP_dlog_sig += float(dP_dM @ M_c)

    dof = max(int(geom.n_born_dof), 1)
    born_z_glob = (born_chi2_raw - float(geom.n_born_dof)) / math.sqrt(2.0 * float(dof)) if geom.n_born_dof > 0 else 0.0
    z_born_cat = np.concatenate(whitened_born_res) if whitened_born_res else np.zeros(0, dtype=np.float64)
    cone_viol_cat = np.concatenate(cone_hinge_z_list) if cone_hinge_z_list else np.zeros(0, dtype=np.float64)

    return {
        "penalty_total": float(born_pen + cone_pen),
        "penalty_born": float(born_pen),
        "penalty_cone": float(cone_pen),
        "dP_dw": dP_dw,
        "dP_dlog_sigma": float(dP_dlog_sig),
        "born_chi2": float(born_chi2_raw),
        "born_dof": int(geom.n_born_dof),
        "born_chi2_per_dof": float(born_chi2_raw / dof) if geom.n_born_dof > 0 else 0.0,
        "born_z_score": float(born_z_glob),
        "cone_chi2": float(cone_chi2_raw),
        "cone_n_cells": int(geom.n_cells),
        "cone_n_viol_3sigma": int(n_cone_viol_3s),
        "cone_min_z": float(min_cone_z) if math.isfinite(min_cone_z) else 0.0,
        "cone_z": cone_z_all,
        "s_hel": s_hel_all,
        "cba": cba_all,
        "z_born_vec": z_born_cat,
        "cone_viol_vec": cone_viol_cat,
    }


def _pair_cell_operator(
    geom_a: BornCellGeometry,
    i: int,
    geom_b: BornCellGeometry,
    j: int,
    relation: str,
    *,
    extra_rel_slack: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(R_mat, L_inv)`` whitening operator for matched pair cell ``(i, j)``."""
    cov_sum = geom_a.cba_cov_list[i] + geom_b.cba_cov_list[j]
    q_c = 0.5 * (float(geom_a.cell_q_mean[i]) + float(geom_b.cell_q_mean[j]))
    w_c = 0.5 * (float(geom_a.cell_w_mean[i]) + float(geom_b.cell_w_mean[j]))
    q2_c = max(q_c * q_c - w_c * w_c, 0.04)
    c_scale = max(0.5 * (abs(float(geom_a.cell_cba_anchor[i, 0])) + abs(float(geom_b.cell_cba_anchor[j, 0]))), 1e-8)

    if relation == "lfu":
        R_mat = np.eye(3, dtype=np.float64)
        m_max = max(float(geom_a.cell_m_l[i]), float(geom_b.cell_m_l[j]))
        ml_sl = (
            float(extra_rel_slack)
            if extra_rel_slack is not None
            else min((m_max * m_max) / (q2_c + m_max * m_max), 0.30)
        )
        slack_diag = np.array([0.01 * c_scale, ml_sl * q_c * c_scale, ml_sl * q_c * q_c * c_scale], dtype=np.float64)
    else:
        m_l = 0.5 * (float(geom_a.cell_m_l[i]) + float(geom_b.cell_m_l[j]))
        alpha_cs = w_c * (q2_c + m_l * m_l) / (2.0 * q2_c)
        R_mat = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, alpha_cs, 1.0],
            ],
            dtype=np.float64,
        )
        iso_sl = (
            float(extra_rel_slack)
            if extra_rel_slack is not None
            else (max(abs(geom_a.spec.isospin_asym), abs(geom_b.spec.isospin_asym)) + 0.01)
        )
        slack_diag = np.array([iso_sl * c_scale, iso_sl * (q_c * q_c) * c_scale], dtype=np.float64)

    cov_r = R_mat @ cov_sum @ R_mat.T + np.diag(slack_diag ** 2)
    cov_r = 0.5 * (cov_r + cov_r.T)
    ev_c, U_c = np.linalg.eigh(cov_r)
    ev_c = np.maximum(ev_c, 1e-18 * max(float(np.max(ev_c)), 1e-30))
    L_inv = (U_c / np.sqrt(ev_c)[None, :]) @ U_c.T
    return R_mat, L_inv


def evaluate_multichan_pair_priors(
    geom_a: BornCellGeometry,
    w_a: np.ndarray,
    sigma_a: float,
    geom_b: BornCellGeometry,
    w_b: np.ndarray,
    sigma_b: float,
    *,
    relation: str,  # "lfu" | "charge_sym"
    lam: float = 1.0,
    loss_shape: str = "huber",
    huber_delta: float = 3.5,
    extra_rel_slack: Optional[float] = None,
    anchor_paired: bool = False,
    want_grad: bool = True,
) -> Dict[str, Any]:
    """Exact finite-``m_l`` differentiable cross-channel LFU (``nu_mu <-> nu_e``) or Charge-Symmetry (``nu <-> nubar``) penalty.

    Implements the exact finite-``m_l`` identities derived in #14:
      - **``lfu`` (``nu_mu <-> nu_e``):**
        Exact ``C_numu == C_nue`` + calibrated ``O(m_mu^2 / (Q^2 + m_mu^2))`` slack on ``(B, A)``.
      - **``charge_sym`` (``nu <-> nubar`` on matching ``m_l``):**
        Exact finite-``m_l`` isoscalar identities:
          (1) ``C_nu - C_nubar == 0``
          (2) ``(A_nu - A_nubar) + (omega * (Q^2 + m_l^2) / (2 Q^2)) * (B_nu - B_nubar) == 0``
        plus isospin-breaking slack ``|(N-Z)/A|`` (``0.0`` on ``C12``/``O16``, ``0.10`` on ``Ar40``)
        and one-sided bound ``|B_nu - B_nubar| <= 2 |q| C_avg``!
    """
    if relation not in ("lfu", "charge_sym"):
        raise ValueError(f"Unknown relation={relation!r}")

    key_b = {
        (round(float(geom_b.cell_q_center[j]), 4), round(float(geom_b.cell_w_center[j]), 4), bool(geom_b.cell_is_cc[j])): j
        for j in range(geom_b.n_cells)
    }

    wa = np.asarray(w_a, dtype=np.float64).reshape(geom_a.n_ev)
    wb = np.asarray(w_b, dtype=np.float64).reshape(geom_b.n_ev)
    Sa = float(sigma_a)
    Sb = float(sigma_b)

    dP_dwa = np.zeros(geom_a.n_ev, dtype=np.float64) if want_grad else None
    dP_dwb = np.zeros(geom_b.n_ev, dtype=np.float64) if want_grad else None
    dP_dlog_sa = 0.0
    dP_dlog_sb = 0.0

    chi2_raw = 0.0
    pen_val = 0.0
    n_matched = 0
    dof_tot = 0

    for i in range(geom_a.n_cells):
        k = (round(float(geom_a.cell_q_center[i]), 4), round(float(geom_a.cell_w_center[i]), 4), bool(geom_a.cell_is_cc[i]))
        if k not in key_b:
            continue
        j = key_b[k]
        n_matched += 1

        idx_a = geom_a.cell_event_indices[i]
        idx_b = geom_b.cell_event_indices[j]
        Ma = Sa * (wa[idx_a] @ geom_a.event_pk[idx_a])
        Mb = Sb * (wb[idx_b] @ geom_b.event_pk[idx_b])
        cba_a = geom_a.cba_map_list[i] @ Ma
        cba_b = geom_b.cba_map_list[j] @ Mb
        cba_delta_a = (cba_a - geom_a.cell_cba_anchor[i]) if anchor_paired else cba_a
        cba_delta_b = (cba_b - geom_b.cell_cba_anchor[j]) if anchor_paired else cba_b
        R_mat, L_inv = _pair_cell_operator(
            geom_a,
            i,
            geom_b,
            j,
            relation,
            extra_rel_slack=extra_rel_slack,
        )
        dof_tot += int(R_mat.shape[0])
        diff = R_mat @ (cba_delta_a - cba_delta_b)
        z_diff = L_inv @ diff
        chi2_raw += float(z_diff @ z_diff)

        if float(lam) > 0.0:
            if loss_shape == "quadratic":
                pen_val += 0.5 * float(lam) * float(z_diff @ z_diff)
                dz = float(lam) * z_diff
            else:
                lv, gh = _huber_loss_and_deriv(z_diff, huber_delta)
                pen_val += float(lam) * lv
                dz = float(lam) * gh
            d_cba = R_mat.T @ (L_inv.T @ dz)
            if want_grad:
                assert dP_dwa is not None and dP_dwb is not None
                dMa = geom_a.cba_map_list[i].T @ d_cba
                dMb = -(geom_b.cba_map_list[j].T @ d_cba)
                dP_dwa[idx_a] += Sa * (geom_a.event_pk[idx_a] @ dMa)
                dP_dwb[idx_b] += Sb * (geom_b.event_pk[idx_b] @ dMb)
                dP_dlog_sa += float(dMa @ Ma)
                dP_dlog_sb += float(dMb @ Mb)

    z_glob = (chi2_raw - float(dof_tot)) / math.sqrt(2.0 * max(float(dof_tot), 1.0)) if dof_tot > 0 else 0.0
    return {
        "relation": relation,
        "channels": (geom_a.channel, geom_b.channel),
        "penalty": float(pen_val),
        "chi2": float(chi2_raw),
        "dof": int(dof_tot),
        "chi2_per_dof": float(chi2_raw / max(dof_tot, 1)) if dof_tot > 0 else 0.0,
        "z_score": float(z_glob),
        "n_matched_cells": int(n_matched),
        "dP_dwa": dP_dwa,
        "dP_dwb": dP_dwb,
        "dP_dlog_sa": float(dP_dlog_sa),
        "dP_dlog_sb": float(dP_dlog_sb),
    }


def evaluate_azimuthal_n3_penalty(
    kin: Mapping[str, np.ndarray],
    w_events: np.ndarray,
    *,
    w0: Optional[np.ndarray] = None,
    lam_az: float = 1.0,
    harmonics: Tuple[int, ...] = (3, 4),
    want_grad: bool = True,
) -> Dict[str, Any]:
    """Soft azimuthal ``n >= 3`` ``q``-frame harmonic suppression (exact Born forbids ``n >= 3``)."""
    phi = np.asarray(kin["phi_q"], dtype=np.float64)
    has_cc = np.asarray(kin["has_cc"], dtype=bool)
    ok = has_cc & np.isfinite(phi)
    w = np.asarray(w_events, dtype=np.float64).reshape(-1)
    n_ev = w.size
    wb = np.full(n_ev, 1.0 / max(n_ev, 1), dtype=np.float64) if w0 is None else np.asarray(w0, dtype=np.float64).reshape(-1)
    dP_dw = np.zeros(n_ev, dtype=np.float64) if want_grad else None

    if int(np.sum(ok)) < 50:
        return {"penalty": 0.0, "chi2": 0.0, "dof": 0, "z_score": 0.0, "dP_dw": dP_dw, "moments": {}}

    w_ok = w[ok]
    s_ok = max(float(np.sum(w_ok)), 1e-300)
    wb_ok = wb[ok] / max(float(np.sum(wb[ok])), 1e-300)
    phi_ok = phi[ok]

    chi2 = 0.0
    pen = 0.0
    moments: Dict[str, float] = {}
    dof = 0
    for n in harmonics:
        for trig_name, fn in ((f"cos{n}", np.cos), (f"sin{n}", np.sin)):
            f_v = fn(float(n) * phi_ok)
            mu = float(np.sum(w_ok * f_v)) / s_ok
            # Anchor variance of weighted mean
            var0 = max(float(np.sum((wb_ok ** 2) * (f_v ** 2))), 1e-18)
            z = mu / math.sqrt(var0)
            moments[trig_name] = z
            chi2 += z * z
            dof += 1
            if float(lam_az) > 0.0:
                pen += 0.5 * float(lam_az) * z * z
                if want_grad:
                    assert dP_dw is not None
                    # d(mu)/dw_i = (f_i - mu) / s_ok
                    dP_dw[ok] += float(lam_az) * (z / math.sqrt(var0)) * (f_v - mu) / s_ok

    z_glob = (chi2 - float(dof)) / math.sqrt(2.0 * max(float(dof), 1.0)) if dof > 0 else 0.0
    return {
        "penalty": float(pen),
        "chi2": float(chi2),
        "dof": int(dof),
        "z_score": float(z_glob),
        "dP_dw": dP_dw,
        "moments": moments,
    }


def _try_import_theory_constraints() -> Optional[Any]:
    """Return ``nutmeg.theory`` module if present in this checkout."""
    try:
        import nutmeg.theory as tc  # type: ignore[import-not-found]

        return tc
    except ImportError:
        return None


# ---------------------------------------------------------------------------
# Engine 1: Fast 112-D Tangent + Rate-Spline Theory-Constrained Adaptation Lab
# ---------------------------------------------------------------------------
@dataclass
class RateShapeExperimentTarget:
    """Rate-shape or shape-only experimental target defined on an event pool.

    Prediction formula:
      ``y(alpha, theta_rate) = sigma_scale(alpha, theta_rate) * (M_proj @ (B_ind.T @ w(alpha, theta_rate)))``
    where:
      - ``B_ind [N, D_raw]`` are per-event bin indicator / observable columns,
      - ``M_proj [D_obs, D_raw]`` is the smearing / projection / bin-width operator (optional, defaults to ``I``),
      - ``W_metric [D_obs, D_obs]`` is the Woodbury / inverse covariance precision matrix,
      - ``y_data [D_obs]`` is the measured data vector,
      - ``mode == "rate_shape"`` uses ``sigma_scale = sigma_tot(alpha, theta_rate)``;
        ``mode == "shape"`` normalizes ``y`` per-block or uses fixed anchor scale.
    """

    name: str
    channel: str
    y_data: np.ndarray  # [D_obs]
    w_metric: np.ndarray  # [D_obs, D_obs]
    b_ind: np.ndarray  # [N, D_raw]
    m_proj: Optional[np.ndarray] = None  # [D_obs, D_raw]
    observable_mode: str = "rate_shape"  # "rate_shape" | "shape"
    cov_exact: Optional[np.ndarray] = None  # [D_obs, D_obs] for exact chi2 reporting
    weight_in_fit: float = 1.0

    @property
    def n_obs(self) -> int:
        return int(self.y_data.size)

    def project(self, raw_vec: np.ndarray) -> np.ndarray:
        if self.m_proj is None:
            return raw_vec
        return self.m_proj @ raw_vec

    def project_transpose(self, obs_vec: np.ndarray) -> np.ndarray:
        if self.m_proj is None:
            return obs_vec
        return self.m_proj.T @ obs_vec


@dataclass
class TangentChannelBank:
    """Event bank + 112-D tangent scores + rate-spline basis for one channel."""

    channel: str
    psi: np.ndarray  # [N, K_tan]
    w0: np.ndarray  # [N] normalized anchor weights (sum == 1)
    kin: Dict[str, np.ndarray]
    flux: FluxSpec
    sigma_tot_anchor: float = 1.0
    rate_basis: Optional[np.ndarray] = None  # [N, K_rate] B(log E_i) evaluated on events
    rate_prior_prec: Optional[np.ndarray] = None  # [K_rate, K_rate]
    n_z: int = 16
    n_c: int = 32
    n_k: int = 64
    born_geom: Optional[BornCellGeometry] = None
    ce_ids: Optional[np.ndarray] = None
    hadron_orth: Optional[HadronOrthogonalizer] = None

    def __post_init__(self) -> None:
        self.psi = np.ascontiguousarray(self.psi, dtype=np.float64)
        self.w0 = np.maximum(np.asarray(self.w0, dtype=np.float64).reshape(-1), 0.0)
        self.w0 = self.w0 / max(float(np.sum(self.w0)), 1e-300)
        if self.ce_ids is None:
            self.ce_ids = build_ce_cell_ids(
                self.kin["q_mag"],
                self.kin["omega"],
                self.kin["has_cc"],
                self.kin["e_nu"],
                e_lo=self.flux.e_lo,
                e_hi=self.flux.e_hi,
                allow_high_e=bool(getattr(self.flux, "allow_high_e", False)),
            )

    @property
    def spec(self) -> ChannelPhysicsSpec:
        return get_channel_physics_spec(self.channel)

    @property
    def n_ev(self) -> int:
        return int(self.psi.shape[0])

    @property
    def k_tan(self) -> int:
        return int(self.psi.shape[1])

    @property
    def k_rate(self) -> int:
        return 0 if self.rate_basis is None else int(self.rate_basis.shape[1])

    def ensure_born_geom(self, *, k_max: int = 6, min_cell_events: int = 150, **kwargs: Any) -> BornCellGeometry:
        if self.born_geom is None or self.born_geom.k_max != int(k_max):
            self.born_geom = build_born_cell_geometry(
                self.kin,
                self.channel,
                self.flux,
                w0=self.w0,
                sigma_tot_anchor=self.sigma_tot_anchor,
                k_max=int(k_max),
                min_cell_events=int(min_cell_events),
                **kwargs,
            )
        return self.born_geom

    def ensure_hadron_orth(self, *, mode: str = "soft_fisher", hard_tau: float = 0.50) -> HadronOrthogonalizer:
        k_start = min(self.n_z + self.n_c, self.k_tan)
        k_slice = slice(k_start, self.k_tan)
        if (
            self.hadron_orth is None
            or self.hadron_orth.mode != mode
            or abs(self.hadron_orth.hard_tau - float(hard_tau)) > 1e-9
        ):
            assert self.ce_ids is not None
            self.hadron_orth = HadronOrthogonalizer.from_scores(
                self.psi,
                self.w0,
                self.ce_ids,
                k_slice,
                mode=mode,
                hard_tau=hard_tau,
            )
        return self.hadron_orth


def build_default_log_e_rate_basis(
    e_nu: np.ndarray,
    *,
    n_knots: int = 5,
    e_lo: float = 0.11,
    e_hi: float = ENERGY_SUPPORT_HARD_MAX_GEV,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build smooth orthonormal ``[1, B_1(log E), ..., B_{K-1}(log E)]`` rate-spline basis + prior prec."""
    e = np.clip(np.asarray(e_nu, dtype=np.float64), e_lo, e_hi)
    u = 2.0 * (np.log(e) - math.log(e_lo)) / max(math.log(e_hi) - math.log(e_lo), 1e-6) - 1.0
    P = _legendre_poly_matrix(u, max(int(n_knots) - 1, 0))
    # Normalize non-constant columns to unit RMS
    B = np.empty_like(P)
    B[:, 0] = 1.0
    for j in range(1, P.shape[1]):
        col = P[:, j] - float(np.mean(P[:, j]))
        sd = max(float(np.std(col)), 1e-8)
        B[:, j] = col / sd
    # Smoothness prior: loose norm (0.04 -> sigma ~500%?), tighter higher-order curvature modes
    prec_diag = np.array([1.0 / (0.35 ** 2)] + [float(j * j) / (0.20 ** 2) for j in range(1, P.shape[1])], dtype=np.float64)
    return B, np.diag(prec_diag)


class TheoryConstrained112DSolver:
    """Fast joint ``(alpha [K_tan], theta_rate [K_rate])`` exponential-tilt solver with R0..R8 theory penalties.

    Supports:
      - Exact rate-shape & shape-only targets (single or multi-experiment / multi-channel).
      - Outlier-safe ``clip_logw = 5.0`` with exact chain-rule gradients (verified ``<1e-6`` vs FD).
      - All 9 soft theory recipes ``R0..R8`` including:
        * Fresh-draw outer-anchor covariance ``Sigma_Born`` (NEVER ``curvar``),
        * Parameter-decoupled routing (``decoupled_z_rate``, ``decoupled_z_c_rate``),
        * Fisher-split within-cell hadron-orthogonalization (``hadron_orth``),
        * Robust Huber & Augmented-Lagrangian outer loops (``R7``),
        * Multi-channel LFU & Charge-Symmetry coupling (``R8``).
    """

    def __init__(
        self,
        banks: Mapping[str, TangentChannelBank],
        targets: Sequence[RateShapeExperimentTarget],
        *,
        primary_channel: Optional[str] = None,
        shared_rate_spline: bool = True,
        lock_norm_offset: bool = False,
        clip_logw: float = 5.0,
        lam_kl: float = 200.0,
        lam_rate_prior: float = 1.0,
        rate_grad_from_alpha: bool = False,
    ):
        if not banks:
            raise ValueError("Need at least one TangentChannelBank")
        self.banks: Dict[str, TangentChannelBank] = dict(banks)
        self.channels: List[str] = list(self.banks.keys())
        self.primary_channel: str = primary_channel or self.channels[0]
        if self.primary_channel not in self.banks:
            raise KeyError(f"primary_channel={self.primary_channel!r} not in banks")
        self.targets: List[RateShapeExperimentTarget] = list(targets)
        for t in self.targets:
            if t.channel not in self.banks:
                raise KeyError(f"Target {t.name!r} references unknown channel {t.channel!r}")

        self.k_tan: int = self.banks[self.primary_channel].k_tan
        for ch, b in self.banks.items():
            if b.k_tan != self.k_tan:
                raise ValueError(f"Channel {ch} has k_tan={b.k_tan}, expected {self.k_tan}")

        self.shared_rate_spline = bool(shared_rate_spline)
        self.lock_norm_offset = bool(lock_norm_offset)
        self.clip_logw = float(clip_logw)
        self.lam_kl = float(lam_kl)
        self.lam_rate_prior = float(lam_rate_prior)
        self.rate_grad_from_alpha = bool(rate_grad_from_alpha)

        # Rate parameter layout
        self.rate_slices: Dict[str, slice] = {}
        off = self.k_tan
        if self.shared_rate_spline:
            k_r = self.banks[self.primary_channel].k_rate
            sl = slice(off, off + k_r)
            for ch in self.channels:
                self.rate_slices[ch] = sl
            off += k_r
        else:
            for ch in self.channels:
                k_r = self.banks[ch].k_rate
                self.rate_slices[ch] = slice(off, off + k_r)
                off += k_r
        self.dim_total: int = off

        # Precompute total fitted data DoF for scale_by_dof
        self.n_data_dof: int = max(int(sum(t.n_obs for t in self.targets)), 1)

    def unpack_eta(self, eta: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        e = np.asarray(eta, dtype=np.float64).reshape(self.dim_total)
        alpha = e[: self.k_tan]
        th_map: Dict[str, np.ndarray] = {}
        for ch in self.channels:
            th = e[self.rate_slices[ch]].copy()
            if self.lock_norm_offset and th.size > 0:
                th[0] = 0.0
            th_map[ch] = th
        return alpha, th_map

    def eval_channel_state(
        self,
        ch: str,
        alpha: np.ndarray,
        theta_rate: np.ndarray,
    ) -> Dict[str, Any]:
        """Compute normalized event weights, total cross section, KL, and ESS for channel ``ch``."""
        bank = self.banks[ch]
        eta_alpha = bank.psi @ alpha
        if bank.rate_basis is not None and theta_rate.size > 0:
            th_eff = theta_rate.copy()
            if self.lock_norm_offset:
                th_eff[0] = 0.0
            delta_rate = bank.rate_basis @ th_eff
            # Flux-averaged total cross-section ratio: E_{w0}[exp(delta_rate)]
            dr_clip = np.clip(delta_rate, -self.clip_logw, self.clip_logw)
            dr_act = (delta_rate > -self.clip_logw) & (delta_rate < self.clip_logw)
            dr_max = float(np.max(dr_clip))
            w_dr = bank.w0 * np.exp(dr_clip - dr_max)
            sum_w_dr = max(float(np.sum(w_dr)), 1e-300)
            log_sigma_ratio = dr_max + math.log(sum_w_dr)
            p_rate_w = w_dr / sum_w_dr
            # Exact d(log_sigma_ratio) / d(theta_rate)
            d_log_sig_dth = (p_rate_w * dr_act) @ bank.rate_basis
            if self.lock_norm_offset:
                d_log_sig_dth[0] = 0.0
            # Event log-weight combines shape tilt + energy-dependent rate modulation (excluding constant norm mode 0, which cancels in softmax!)
            eta_raw = eta_alpha + delta_rate
        else:
            delta_rate = np.zeros(bank.n_ev, dtype=np.float64)
            log_sigma_ratio = 0.0
            d_log_sig_dth = np.zeros(0, dtype=np.float64)
            eta_raw = eta_alpha

        active = (eta_raw > -self.clip_logw) & (eta_raw < self.clip_logw)
        eta_c = np.clip(eta_raw, -self.clip_logw, self.clip_logw)
        eta_s = eta_c - float(np.max(eta_c))
        w_unnorm = bank.w0 * np.exp(eta_s)
        z_norm = max(float(np.sum(w_unnorm)), 1e-300)
        w = w_unnorm / z_norm

        # Reverse KL D_KL(p_eta || p_0) = sum w_i (eta_s - log Z) (matches ScoreBasisTiltModel!)
        log_z = math.log(z_norm)
        kl = float(np.sum(w * (eta_s - log_z)))
        eta_bar = float(np.sum(w * eta_s))
        dkl_deta_raw = (w * (eta_s - eta_bar)) * active

        ess0 = 1.0 / max(float(np.sum(bank.w0 ** 2)), 1e-300)
        ess = 1.0 / max(float(np.sum(w ** 2)), 1e-300)
        sigma_tot = float(bank.sigma_tot_anchor * math.exp(log_sigma_ratio))

        return {
            "w": w,
            "active": active,
            "eta_raw": eta_raw,
            "kl": max(kl, 0.0),
            "dkl_deta_raw": dkl_deta_raw,
            "sigma_tot": sigma_tot,
            "log_sigma_ratio": log_sigma_ratio,
            "d_log_sigma_dth": d_log_sig_dth,
            "ess_frac": float(ess / max(ess0, 1e-12)),
        }

    def _backprop_event_grad(
        self,
        ch: str,
        st: Dict[str, Any],
        dL_dw: np.ndarray,
        dL_dlog_sig: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Chain rule from ``(dL/dw [N], dL/dlog_sigma)`` -> ``(dL/dalpha, dL/dtheta_rate)``."""
        bank = self.banks[ch]
        w = st["w"]
        # Softmax Jacobian: dL/deta_i = w_i * (dL/dw_i - sum_j w_j dL/dw_j)
        mean_gw = float(np.sum(w * dL_dw))
        dL_deta = w * (dL_dw - mean_gw) * st["active"]
        g_alpha = bank.psi.T @ dL_deta
        if bank.rate_basis is not None and bank.k_rate > 0:
            g_th = bank.rate_basis.T @ dL_deta + float(dL_dlog_sig) * st["d_log_sigma_dth"]
            if self.lock_norm_offset:
                g_th[0] = 0.0
        else:
            g_th = np.zeros(0, dtype=np.float64)
        return g_alpha, g_th

    def _route_theory_gradient(
        self,
        ch: str,
        g_alpha_th: np.ndarray,
        g_th_rate: np.ndarray,
        recipe: TheoryRecipeSpec,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """Apply recipe's gradient routing (``full``, ``decoupled_*``, ``hadron_orth``) & report hadron leakage."""
        bank = self.banks[ch]
        routing = recipe.gradient_routing
        g_a = np.array(g_alpha_th, dtype=np.float64, copy=True)
        g_r = np.array(g_th_rate, dtype=np.float64, copy=True)

        leak_before = 0.0
        if bank.hadron_orth is not None:
            leak_before = bank.hadron_orth.hadron_leakage_fraction(g_a)

        if routing == "full":
            return g_a, g_r, leak_before
        if routing == "decoupled_z_rate":
            g_a[bank.n_z :] = 0.0
            return g_a, g_r, 0.0
        if routing == "decoupled_z_c_rate":
            g_a[bank.n_z + bank.n_c :] = 0.0
            return g_a, g_r, 0.0
        if routing == "hadron_orth":
            ho_prim = self.banks[self.primary_channel].ensure_hadron_orth(
                mode=recipe.hadron_orth_mode, hard_tau=recipe.hadron_orth_tau
            )
            g_a_proj = ho_prim.project_grad(g_a)
            return g_a_proj, g_r, ho_prim.hadron_leakage_fraction(g_a_proj)
        raise ValueError(f"Unknown gradient_routing={routing!r}")

    def loss_and_grad(
        self,
        eta: np.ndarray,
        recipe: TheoryRecipeSpec,
        *,
        al_state: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
        want_grad: bool = True,
        use_exact_routing_in_grad: bool = True,
    ) -> Tuple[float, np.ndarray, Dict[str, Any]]:
        """Evaluate total objective ``0.5 chi2_data + lam_kl KL + P_rate + P_theory`` and gradient."""
        alpha, th_map = self.unpack_eta(eta)
        states: Dict[str, Dict[str, Any]] = {
            ch: self.eval_channel_state(ch, alpha, th_map[ch]) for ch in self.channels
        }

        g_alpha_tot = np.zeros(self.k_tan, dtype=np.float64)
        g_rate_tot: Dict[str, np.ndarray] = {
            ch: np.zeros(self.banks[ch].k_rate, dtype=np.float64) for ch in self.channels
        }

        # 1. Experimental data chi2 term
        data_loss = 0.0
        per_target_diag: Dict[str, Dict[str, float]] = {}
        for tgt in self.targets:
            ch = tgt.channel
            st = states[ch]
            raw_pred = st["w"] @ tgt.b_ind  # [D_raw]
            proj_pred = tgt.project(raw_pred)  # [D_obs]
            sig_s = st["sigma_tot"] if tgt.observable_mode == "rate_shape" else self.banks[ch].sigma_tot_anchor
            y_pred = sig_s * proj_pred
            res = y_pred - tgt.y_data
            w_res = tgt.w_metric @ res
            chi2_w = float(res @ w_res)
            data_loss += 0.5 * float(tgt.weight_in_fit) * chi2_w

            chi2_ex = float(res @ np.linalg.solve(tgt.cov_exact, res)) if tgt.cov_exact is not None else chi2_w
            per_target_diag[tgt.name] = {
                "chi2_woodbury": chi2_w,
                "chi2_exact": chi2_ex,
                "dof": float(tgt.n_obs),
                "chi2_per_dof": float(chi2_w / max(tgt.n_obs, 1)),
                "sigma_tot": float(sig_s),
            }

            if want_grad:
                # d(0.5 w_fit res^T W res) / dy_pred = w_fit * W res
                dy = float(tgt.weight_in_fit) * w_res
                d_raw = sig_s * tgt.project_transpose(dy)  # [D_raw]
                dL_dw = tgt.b_ind @ d_raw  # [N]
                dL_dlog_sig = float(dy @ y_pred) if tgt.observable_mode == "rate_shape" else 0.0
                ga, gr = self._backprop_event_grad(ch, st, dL_dw, dL_dlog_sig)
                g_alpha_tot += ga
                g_rate_tot[ch] += gr

        # 2. KL & rate-spline prior terms
        kl_tot = 0.0
        rate_prior_loss = 0.0
        n_ch = float(len(self.channels))
        for ch in self.channels:
            st = states[ch]
            bank = self.banks[ch]
            w_ch = 1.0 / n_ch
            kl_tot += w_ch * st["kl"]
            if want_grad and self.lam_kl > 0.0:
                g_alpha_tot += (self.lam_kl * w_ch) * (bank.psi.T @ st["dkl_deta_raw"])
                if bank.rate_basis is not None and bank.k_rate > 0:
                    g_kl_r = (self.lam_kl * w_ch) * (bank.rate_basis.T @ st["dkl_deta_raw"])
                    if self.lock_norm_offset:
                        g_kl_r[0] = 0.0
                    g_rate_tot[ch] += g_kl_r

            if bank.rate_prior_prec is not None and bank.k_rate > 0 and self.lam_rate_prior > 0.0:
                if (not self.shared_rate_spline) or (ch == self.primary_channel):
                    th = th_map[ch]
                    rp = 0.5 * self.lam_rate_prior * float(th @ (bank.rate_prior_prec @ th))
                    rate_prior_loss += rp
                    if want_grad:
                        g_rp = self.lam_rate_prior * (bank.rate_prior_prec @ th)
                        if self.lock_norm_offset:
                            g_rp[0] = 0.0
                        g_rate_tot[ch] += g_rp

        # 3. Soft Theory Penalties (R1 .. R8)
        theory_loss = 0.0
        theory_diag: Dict[str, Any] = {"channels": {}, "pairs": {}}
        hadron_leak_list: List[float] = []

        # For shape_only Born control (R1), evaluate Born on shape-only weights (excluding theta_rate energy shift!)
        # For rate_coupled Born (R2..R8), use full rate-coupled weights w(alpha, theta_rate) with scale_invariant_cells=True!
        want_single = (recipe.born_mode != "none" and recipe.lam_born > 0.0) or (recipe.use_cone and recipe.lam_cone > 0.0)
        for ch in self.channels:
            bank = self.banks[ch]
            geom = bank.ensure_born_geom(k_max=recipe.k_max_legendre)
            dof_scale_born = (float(self.n_data_dof) / float(max(geom.n_born_dof, 1))) if recipe.scale_by_dof else 1.0
            dof_scale_cone = (float(self.n_data_dof) / float(max(2 * geom.n_cells, 1))) if recipe.scale_by_dof else 1.0

            if recipe.born_mode == "shape_only":
                st_born = self.eval_channel_state(ch, alpha, np.zeros_like(th_map[ch]))
            else:
                st_born = states[ch]

            al_ch = None if al_state is None else al_state.get(ch)
            bc = evaluate_born_and_cone_on_weights(
                geom,
                st_born["w"],
                st_born["sigma_tot"],
                born_mode=recipe.born_mode if recipe.born_mode != "none" else "rate_coupled",
                use_cone=recipe.use_cone,
                lam_born=(recipe.lam_born * dof_scale_born) if (recipe.born_mode != "none") else 0.0,
                lam_cone=(recipe.lam_cone * dof_scale_cone) if recipe.use_cone else 0.0,
                loss_shape=recipe.loss_shape,
                huber_delta=recipe.huber_delta,
                born_deadzone_tau=recipe.born_deadzone_tau,
                cone_margin=recipe.cone_margin,
                al_multipliers_born=None if al_ch is None else al_ch.get("born"),
                al_multipliers_cone=None if al_ch is None else al_ch.get("cone"),
                al_budget_z=recipe.al_budget_z,
                al_rho=recipe.al_rho,
                scale_invariant_cells=True,
                want_grad=(want_grad and want_single),
            )
            theory_diag["channels"][ch] = {
                "born_chi2": bc["born_chi2"],
                "born_dof": bc["born_dof"],
                "born_chi2_per_dof": bc["born_chi2_per_dof"],
                "born_z_score": bc["born_z_score"],
                "cone_chi2": bc["cone_chi2"],
                "cone_n_viol_3sigma": bc["cone_n_viol_3sigma"],
                "cone_min_z": bc["cone_min_z"],
                "penalty_born": bc["penalty_born"],
                "penalty_cone": bc["penalty_cone"],
                "z_born_vec": bc["z_born_vec"],
                "cone_viol_vec": bc["cone_viol_vec"],
            }
            if want_single:
                theory_loss += bc["penalty_total"]
                if want_grad and bc["dP_dw"] is not None:
                    ga_th, gr_th = self._backprop_event_grad(ch, st_born, bc["dP_dw"], bc["dP_dlog_sigma"])
                    if recipe.born_mode == "shape_only":
                        gr_th = np.zeros_like(gr_th)
                    if use_exact_routing_in_grad:
                        ga_th, gr_th, leak = self._route_theory_gradient(ch, ga_th, gr_th, recipe)
                        hadron_leak_list.append(leak)
                    g_alpha_tot += ga_th
                    g_rate_tot[ch] += gr_th

            if recipe.use_az_n3 and recipe.lam_az > 0.0:
                az = evaluate_azimuthal_n3_penalty(
                    bank.kin,
                    states[ch]["w"],
                    w0=bank.w0,
                    lam_az=recipe.lam_az,
                    want_grad=want_grad,
                )
                theory_loss += az["penalty"]
                theory_diag["channels"][ch]["az_z_score"] = az["z_score"]
                if want_grad and az["dP_dw"] is not None:
                    ga_az, gr_az = self._backprop_event_grad(ch, states[ch], az["dP_dw"], 0.0)
                    if use_exact_routing_in_grad:
                        ga_az, gr_az, _ = self._route_theory_gradient(ch, ga_az, gr_az, recipe)
                    g_alpha_tot += ga_az
                    g_rate_tot[ch] += gr_az

        # 4. Multi-channel cross-flavor / charge-symmetry priors (R8)
        if (recipe.use_lfu and recipe.lam_lfu > 0.0) or (recipe.use_charge_sym and recipe.lam_charge > 0.0):
            seen_pairs = set()
            for ch in self.channels:
                spec_a = self.banks[ch].spec
                for rel, partner, lam_rel, active_rel in (
                    ("lfu", spec_a.lfu_partner, recipe.lam_lfu, recipe.use_lfu),
                    ("charge_sym", spec_a.charge_partner, recipe.lam_charge, recipe.use_charge_sym),
                ):
                    if not active_rel or lam_rel <= 0.0 or partner is None or partner not in self.banks:
                        continue
                    pair_key = (rel, tuple(sorted((ch, partner))))
                    if pair_key in seen_pairs:
                        continue
                    seen_pairs.add(pair_key)
                    ga_geom = self.banks[ch].ensure_born_geom(k_max=recipe.k_max_legendre)
                    gb_geom = self.banks[partner].ensure_born_geom(k_max=recipe.k_max_legendre)
                    dof_est = max(3 * min(ga_geom.n_cells, gb_geom.n_cells), 1)
                    dof_sc = (float(self.n_data_dof) / float(dof_est)) if recipe.scale_by_dof else 1.0
                    pr = evaluate_multichan_pair_priors(
                        ga_geom,
                        states[ch]["w"],
                        states[ch]["sigma_tot"],
                        gb_geom,
                        states[partner]["w"],
                        states[partner]["sigma_tot"],
                        relation=rel,
                        lam=float(lam_rel) * dof_sc,
                        loss_shape=recipe.loss_shape if recipe.loss_shape not in ("augmented_lagrangian", "deadzone_huber") else "huber",
                        huber_delta=recipe.huber_delta,
                        anchor_paired=recipe.pair_anchor_diff,
                        want_grad=want_grad,
                    )
                    theory_loss += pr["penalty"]
                    theory_diag["pairs"][f"{rel}:{ch}<->{partner}"] = {
                        "chi2": pr["chi2"],
                        "dof": pr["dof"],
                        "chi2_per_dof": pr["chi2_per_dof"],
                        "z_score": pr["z_score"],
                        "n_matched_cells": pr["n_matched_cells"],
                        "penalty": pr["penalty"],
                    }
                    if want_grad and pr["dP_dwa"] is not None and pr["dP_dwb"] is not None:
                        ga_a, gr_a = self._backprop_event_grad(ch, states[ch], pr["dP_dwa"], pr["dP_dlog_sa"])
                        ga_b, gr_b = self._backprop_event_grad(partner, states[partner], pr["dP_dwb"], pr["dP_dlog_sb"])
                        if use_exact_routing_in_grad:
                            ga_a, gr_a, _ = self._route_theory_gradient(ch, ga_a, gr_a, recipe)
                            ga_b, gr_b, _ = self._route_theory_gradient(partner, ga_b, gr_b, recipe)
                        g_alpha_tot += ga_a + ga_b
                        g_rate_tot[ch] += gr_a
                        g_rate_tot[partner] += gr_b

        # Pack full gradient vector
        grad_eta = np.zeros(self.dim_total, dtype=np.float64)
        grad_eta[: self.k_tan] = g_alpha_tot
        if self.shared_rate_spline:
            g_sum = sum(g_rate_tot.values())
            if self.lock_norm_offset and g_sum.size > 0:
                g_sum[0] = 0.0
            grad_eta[self.rate_slices[self.primary_channel]] = g_sum
        else:
            for ch in self.channels:
                grad_eta[self.rate_slices[ch]] = g_rate_tot[ch]

        total_loss = float(data_loss + self.lam_kl * kl_tot + rate_prior_loss + theory_loss)
        diag = {
            "total_loss": total_loss,
            "data_loss": float(data_loss),
            "kl": float(kl_tot),
            "rate_prior_loss": float(rate_prior_loss),
            "theory_loss": float(theory_loss),
            "ess_min": float(min(st["ess_frac"] for st in states.values())),
            "ess_by_channel": {ch: float(st["ess_frac"]) for ch, st in states.items()},
            "sigma_tot_by_channel": {ch: float(st["sigma_tot"]) for ch, st in states.items()},
            "targets": per_target_diag,
            "theory": theory_diag,
            "hadron_leakage_mean": float(np.mean(hadron_leak_list)) if hadron_leak_list else 0.0,
        }
        return total_loss, grad_eta, diag

    def solve(
        self,
        recipe: TheoryRecipeSpec | str,
        *,
        eta_init: Optional[np.ndarray] = None,
        max_iter: int = 80,
        tol: float = 1e-6,
    ) -> Dict[str, Any]:
        """Solve for optimal ``eta = (alpha, theta_rate)`` under ``recipe`` (including R7 AL outer loop)."""
        spec = get_recipe(recipe) if isinstance(recipe, str) else recipe

        # Ensure geometries & hadron orthogonalizers are built cleanly once at anchor
        for ch in self.channels:
            self.banks[ch].ensure_born_geom(k_max=spec.k_max_legendre)
            if spec.gradient_routing == "hadron_orth":
                self.banks[ch].ensure_hadron_orth(mode=spec.hadron_orth_mode, hard_tau=spec.hadron_orth_tau)

        eta = np.zeros(self.dim_total, dtype=np.float64) if eta_init is None else np.array(eta_init, dtype=np.float64).copy()

        # Optional Augmented-Lagrangian outer loop for R7
        n_outer = max(1, int(spec.al_outer_iters)) if spec.loss_shape == "augmented_lagrangian" else 1
        al_state: Optional[Dict[str, Dict[str, np.ndarray]]] = None
        if spec.loss_shape == "augmented_lagrangian":
            al_state = {}
            for ch in self.channels:
                g = self.banks[ch].born_geom
                assert g is not None
                al_state[ch] = {
                    "born": np.zeros(g.n_born_dof, dtype=np.float64),
                    "cone": np.zeros(g.n_cone_facets, dtype=np.float64),
                }

        # Note: for non-conservative projected gradients (decoupled / hadron_orth), L-BFGS line search
        # uses a clean backtracking projected/preconditioned loop if standard L-BFGS stalls.
        total_nit = 0
        converged = True
        use_projected_routing = spec.gradient_routing != "full"

        spec_no_theory = get_recipe("R0_unconstrained")
        prim_bank = self.banks[self.primary_channel]
        n_z = int(prim_bank.n_z)
        n_c = int(prim_bank.n_c)
        k_start = n_z + n_c
        k_end = self.k_tan
        n_k = max(k_end - k_start, 0)
        n_rate = self.dim_total - k_end

        for outer_i in range(n_outer):
            if not use_projected_routing:
                def _fg(x: np.ndarray) -> Tuple[float, np.ndarray]:
                    val, g, _ = self.loss_and_grad(x, spec, al_state=al_state, want_grad=True)
                    return val, g

                res = minimize(
                    _fg,
                    eta,
                    method="L-BFGS-B",
                    jac=True,
                    options={"gtol": float(tol), "ftol": 1e-11, "maxiter": int(max_iter), "maxcor": 12},
                )
                eta = np.asarray(res.x, dtype=np.float64)
                total_nit += int(res.nit)
                converged = converged and bool(res.success or res.status in (0, 2))
            else:
                # Exact 2-block alternating conservative L-BFGS-B (#135/#137):
                #   Block 1 (theory-active subspace): minimizes exact scalar L_data + L_kl + L_rate + L_theory
                #   Block 2 (protected complement):   minimizes exact scalar L_data + L_kl (ZERO theory grad!)
                # Both blocks are 100% conservative L-BFGS-B subproblems (zero line-search stall, zero clip_logw uphill blowup!).
                if spec.gradient_routing == "decoupled_z_rate":
                    # Block 1: (z', theta_rate), Block 2: (C, K)
                    b1_idx = np.concatenate([np.arange(0, n_z), np.arange(k_end, self.dim_total)])
                    b2_idx = np.arange(n_z, k_end)
                    use_subspace_k = False
                    basis_lep = np.zeros((n_k, 0), dtype=np.float64)
                    basis_had = np.zeros((n_k, 0), dtype=np.float64)
                    inv_lep = np.zeros((0, n_k), dtype=np.float64)
                    inv_had = np.zeros((0, n_k), dtype=np.float64)
                elif spec.gradient_routing == "decoupled_z_c_rate":
                    # Block 1: (z', C, theta_rate), Block 2: K
                    b1_idx = np.concatenate([np.arange(0, k_start), np.arange(k_end, self.dim_total)])
                    b2_idx = np.arange(k_start, k_end)
                    use_subspace_k = False
                    basis_lep = np.zeros((n_k, 0), dtype=np.float64)
                    basis_had = np.zeros((n_k, 0), dtype=np.float64)
                    inv_lep = np.zeros((0, n_k), dtype=np.float64)
                    inv_had = np.zeros((0, n_k), dtype=np.float64)
                elif spec.gradient_routing == "hadron_orth":
                    ho_prim = prim_bank.ensure_hadron_orth(
                        mode=spec.hadron_orth_mode, hard_tau=spec.hadron_orth_tau
                    )
                    basis_lep = ho_prim.basis_lep
                    basis_had = ho_prim.basis_had
                    inv_lep = ho_prim.inv_lep
                    inv_had = ho_prim.inv_had
                    b1_idx = np.zeros(0, dtype=np.int64)
                    b2_idx = np.zeros(0, dtype=np.int64)
                    use_subspace_k = True
                else:
                    raise ValueError(f"Unknown gradient_routing={spec.gradient_routing!r}")

                n_alt = 6
                b1_maxiter = max(40, int(max_iter))
                b2_maxiter = max(20, int(max_iter) // 2)
                for _alt in range(n_alt):
                    eta_prev = eta.copy()
                    if not use_subspace_k:
                        # Block 1 on b1_idx (exact conservative L_data + L_kl + L_rate + L_theory)
                        if b1_idx.size > 0:
                            eta_fixed = eta.copy()

                            def _fg_b1(x1: np.ndarray) -> Tuple[float, np.ndarray]:
                                e_full = eta_fixed.copy()
                                e_full[b1_idx] = x1
                                val, g, _ = self.loss_and_grad(
                                    e_full, spec, al_state=al_state, want_grad=True, use_exact_routing_in_grad=False
                                )
                                return val, g[b1_idx]

                            res1 = minimize(
                                _fg_b1,
                                eta[b1_idx].copy(),
                                method="L-BFGS-B",
                                jac=True,
                                options={"gtol": float(tol), "ftol": 1e-11, "maxiter": b1_maxiter, "maxcor": 12},
                            )
                            eta[b1_idx] = np.asarray(res1.x, dtype=np.float64)
                            total_nit += int(res1.nit)

                        # Block 2 on b2_idx (exact conservative L_data + L_kl ONLY, ZERO theory!)
                        if b2_idx.size > 0:
                            eta_fixed = eta.copy()

                            def _fg_b2(x2: np.ndarray) -> Tuple[float, np.ndarray]:
                                e_full = eta_fixed.copy()
                                e_full[b2_idx] = x2
                                val, g, _ = self.loss_and_grad(
                                    e_full, spec_no_theory, al_state=None, want_grad=True, use_exact_routing_in_grad=False
                                )
                                return val, g[b2_idx]

                            res2 = minimize(
                                _fg_b2,
                                eta[b2_idx].copy(),
                                method="L-BFGS-B",
                                jac=True,
                                options={"gtol": float(tol), "ftol": 1e-11, "maxiter": b2_maxiter, "maxcor": 12},
                            )
                            eta[b2_idx] = np.asarray(res2.x, dtype=np.float64)
                            total_nit += int(res2.nit)
                    else:
                        m_lep = int(basis_lep.shape[1])
                        m_had = int(basis_had.shape[1])
                        # Block 1: (z', C, u_lep, theta_rate) with u_had fixed
                        alpha_k_now = eta[k_start:k_end]
                        u_lep0 = inv_lep @ alpha_k_now if m_lep > 0 else np.zeros(0, dtype=np.float64)
                        u_had_fix = inv_had @ alpha_k_now if m_had > 0 else np.zeros(0, dtype=np.float64)
                        alpha_k_had_fix = basis_had @ u_had_fix if m_had > 0 else np.zeros(n_k, dtype=np.float64)
                        x1_0 = np.concatenate([eta[:k_start], u_lep0, eta[k_end:]])

                        def _fg_sub1(x1: np.ndarray) -> Tuple[float, np.ndarray]:
                            e_full = np.empty(self.dim_total, dtype=np.float64)
                            e_full[:k_start] = x1[:k_start]
                            if m_lep > 0:
                                e_full[k_start:k_end] = alpha_k_had_fix + basis_lep @ x1[k_start : k_start + m_lep]
                            else:
                                e_full[k_start:k_end] = alpha_k_had_fix
                            if n_rate > 0:
                                e_full[k_end:] = x1[k_start + m_lep :]
                            val, g, _ = self.loss_and_grad(
                                e_full, spec, al_state=al_state, want_grad=True, use_exact_routing_in_grad=False
                            )
                            g_u_lep = basis_lep.T @ g[k_start:k_end] if m_lep > 0 else np.zeros(0, dtype=np.float64)
                            g1 = np.concatenate([g[:k_start], g_u_lep, g[k_end:]])
                            return val, g1

                        res1 = minimize(
                            _fg_sub1,
                            x1_0,
                            method="L-BFGS-B",
                            jac=True,
                            options={"gtol": float(tol), "ftol": 1e-11, "maxiter": b1_maxiter, "maxcor": 12},
                        )
                        x1_star = np.asarray(res1.x, dtype=np.float64)
                        eta[:k_start] = x1_star[:k_start]
                        if m_lep > 0:
                            eta[k_start:k_end] = alpha_k_had_fix + basis_lep @ x1_star[k_start : k_start + m_lep]
                        if n_rate > 0:
                            eta[k_end:] = x1_star[k_start + m_lep :]
                        total_nit += int(res1.nit)

                        # Block 2: u_had with (z', C, u_lep, theta_rate) fixed (exact L_data + L_kl ONLY, ZERO theory!)
                        if m_had > 0:
                            alpha_k_mid = eta[k_start:k_end]
                            u_lep_fix = inv_lep @ alpha_k_mid if m_lep > 0 else np.zeros(0, dtype=np.float64)
                            alpha_k_lep_fix = basis_lep @ u_lep_fix if m_lep > 0 else np.zeros(n_k, dtype=np.float64)
                            u_had0 = inv_had @ alpha_k_mid
                            eta_fixed = eta.copy()

                            def _fg_sub2(u_had: np.ndarray) -> Tuple[float, np.ndarray]:
                                e_full = eta_fixed.copy()
                                e_full[k_start:k_end] = alpha_k_lep_fix + basis_had @ u_had
                                val, g, _ = self.loss_and_grad(
                                    e_full, spec_no_theory, al_state=None, want_grad=True, use_exact_routing_in_grad=False
                                )
                                return val, basis_had.T @ g[k_start:k_end]

                            res2 = minimize(
                                _fg_sub2,
                                u_had0,
                                method="L-BFGS-B",
                                jac=True,
                                options={"gtol": float(tol), "ftol": 1e-11, "maxiter": b2_maxiter, "maxcor": 12},
                            )
                            eta[k_start:k_end] = alpha_k_lep_fix + basis_had @ np.asarray(res2.x, dtype=np.float64)
                            total_nit += int(res2.nit)

                    step_delta = float(np.linalg.norm(eta - eta_prev))
                    _, g_chk, _ = self.loss_and_grad(eta, spec, al_state=al_state, want_grad=True)
                    if step_delta < max(float(tol) * 10.0, 1e-4) or float(np.linalg.norm(g_chk)) < float(tol):
                        break

            # Dual ascent update for Augmented Lagrangian (R7), guarded against low-ESS collapse
            if al_state is not None and outer_i + 1 < n_outer:
                _, _, d_now = self.loss_and_grad(eta, spec, al_state=al_state, want_grad=False)
                if float(d_now.get("ess_min", 1.0)) >= 0.25:
                    for ch in self.channels:
                        ch_d = d_now["theory"]["channels"][ch]
                        zb = ch_d["z_born_vec"]
                        exc_b = np.maximum(np.abs(zb) - float(spec.al_budget_z), 0.0) * np.sign(zb)
                        al_state[ch]["born"] = np.clip(al_state[ch]["born"] + float(spec.al_rho) * exc_b, -10.0, 10.0)
                        vc = ch_d["cone_viol_vec"]
                        exc_c = np.maximum(vc - float(spec.al_budget_z), 0.0)
                        al_state[ch]["cone"] = np.clip(al_state[ch]["cone"] + float(spec.al_rho) * exc_c, 0.0, 10.0)

        final_loss, final_grad, final_diag = self.loss_and_grad(eta, spec, al_state=al_state, want_grad=True)
        alpha_star, th_star = self.unpack_eta(eta)
        states_star = {ch: self.eval_channel_state(ch, alpha_star, th_star[ch]) for ch in self.channels}

        # Strip large per-cell arrays from compact summary
        for ch_d in final_diag["theory"]["channels"].values():
            ch_d.pop("z_born_vec", None)
            ch_d.pop("cone_viol_vec", None)

        return {
            "recipe": spec.name,
            "short_id": spec.short_id,
            "eta": eta,
            "alpha": alpha_star,
            "theta_rate_by_channel": th_star,
            "states": states_star,
            "loss": float(final_loss),
            "grad_norm": float(np.linalg.norm(final_grad)),
            "n_iter": int(total_nit),
            "converged": bool(converged),
            "diagnostics": final_diag,
        }


# ---------------------------------------------------------------------------
# Engine 2: Stage-2 (z', theta_rate) GN & Stage-3 LoRA / Full-Weight NG Adapter
# ---------------------------------------------------------------------------
@dataclass
class Stage23TheoryPool:
    """One channel's refreshed unweighted outer-round auxiliary pool for Stage-2/3 theory penalties."""

    channel: str
    flux: FluxSpec
    kin: Dict[str, np.ndarray]
    logq: np.ndarray  # [N] anchor log p_q(x_i)
    ok0: np.ndarray  # [N] anchor valid mask
    sigma_tot_anchor: float
    born_geom: BornCellGeometry
    ce_ids: np.ndarray


class Stage23TheoryAdapter:
    """Clean drop-in theory-penalty hook for Stage-2 ``(z', theta_rate)`` GN & Stage-3 LoRA NG.

    Designed to plug directly into:
      - ``scripts/microboone_2609_40237_m2mc_pipeline.py`` (``_solve_joint_zt_gn_step`` &
        ``_run_stage3_rate_shape_rounds``),
      - ``scripts/run_track2_joint_rate_shape.py``,
      - ``scripts/run_track5b_cross_nucleus_joint.py`` (``solve_cross_nucleus_xi_gn_step``),
      - ``scripts/born_penalties/exp_adapt_theory_benchmark.py``.
    """

    def __init__(
        self,
        recipe: TheoryRecipeSpec | str,
        *,
        n_data_dof: int = 100,
        n_data_dof_by_ch: Optional[Mapping[str, int]] = None,
        max_dof_scale: Optional[float] = 1.0,
        allow_high_e_beyond_9_gev: bool = False,
    ):
        self.recipe: TheoryRecipeSpec = get_recipe(recipe) if isinstance(recipe, str) else recipe
        self.n_data_dof: int = max(int(n_data_dof), 1)
        self.n_data_dof_by_ch: Dict[str, int] = {
            str(k): max(int(v), 1) for k, v in (n_data_dof_by_ch or {}).items()
        }
        self.max_dof_scale: Optional[float] = (
            None if max_dof_scale is None else max(float(max_dof_scale), 1e-6)
        )
        self.allow_high_e_beyond_9_gev: bool = bool(allow_high_e_beyond_9_gev)
        self.pools: Dict[str, Stage23TheoryPool] = {}
        self.al_state: Dict[str, Dict[str, np.ndarray]] = {}

    def _channel_dof_scales(self, channel: str, geom: BornCellGeometry) -> Tuple[float, float]:
        """Per-channel ``(dof_sc_born, dof_sc_cone)``, capped at ``<= max_dof_scale`` (default 1.0).

        Prevents cross-channel amplification when a small-dof channel (e.g. 8-bin T2K C12)
        is jointly fitted alongside a large-dof channel (e.g. 149-bin MicroBooNE Ar40).
        """
        if not self.recipe.scale_by_dof:
            return 1.0, 1.0
        n_ch = float(self.n_data_dof_by_ch.get(channel, self.n_data_dof))
        sc_b = n_ch / float(max(geom.n_born_dof, 1))
        sc_c = n_ch / float(max(2 * geom.n_cells, 1))
        if self.max_dof_scale is not None and math.isfinite(self.max_dof_scale):
            sc_b = min(sc_b, self.max_dof_scale)
            sc_c = min(sc_c, self.max_dof_scale)
        return float(sc_b), float(sc_c)

    def _pair_dof_scale(self, ch_a: str, ch_b: str, ga: BornCellGeometry, gb: BornCellGeometry) -> float:
        """Per-pair ``dof_sc`` anchored to the smaller participating channel's dof, capped at ``<= max_dof_scale``."""
        if not self.recipe.scale_by_dof:
            return 1.0
        n_pair = float(
            min(
                self.n_data_dof_by_ch.get(ch_a, self.n_data_dof),
                self.n_data_dof_by_ch.get(ch_b, self.n_data_dof),
            )
        )
        dof_est = max(3 * min(ga.n_cells, gb.n_cells), 1)
        sc = n_pair / float(dof_est)
        if self.max_dof_scale is not None and math.isfinite(self.max_dof_scale):
            sc = min(sc, self.max_dof_scale)
        return float(sc)

    def register_outer_pool(
        self,
        channel: str,
        kin: Dict[str, np.ndarray],
        flux: FluxSpec,
        logq: np.ndarray,
        ok0: np.ndarray,
        sigma_tot_anchor: float,
        *,
        min_cell_events: int = 150,
        w0_prior: Optional[np.ndarray] = None,
    ) -> Stage23TheoryPool:
        """Anchor fresh-draw ``Sigma_Born`` on newly sampled pool at outer round start."""
        ok = np.asarray(ok0, dtype=bool).reshape(-1)
        if w0_prior is not None:
            w_p = np.maximum(np.asarray(w0_prior, dtype=np.float64).reshape(-1), 0.0)
            w0 = np.where(ok, w_p, 0.0)
        else:
            w0 = np.where(ok, 1.0, 0.0)
        w0 = w0 / max(float(np.sum(w0)), 1e-300)
        geom = build_born_cell_geometry(
            kin,
            channel,
            flux,
            w0=w0,
            sigma_tot_anchor=float(sigma_tot_anchor),
            k_max=self.recipe.k_max_legendre,
            min_cell_events=int(min_cell_events),
        )
        ce_ids = build_ce_cell_ids(
            kin["q_mag"],
            kin["omega"],
            kin["has_cc"],
            kin["e_nu"],
            e_lo=flux.e_lo,
            e_hi=flux.e_hi,
            allow_high_e=bool(getattr(flux, "allow_high_e", False)),
        )
        pool = Stage23TheoryPool(
            channel=channel,
            flux=flux,
            kin=kin,
            logq=np.asarray(logq, dtype=np.float64).reshape(-1),
            ok0=ok,
            sigma_tot_anchor=float(sigma_tot_anchor),
            born_geom=geom,
            ce_ids=ce_ids,
        )
        self.pools[channel] = pool
        if self.recipe.loss_shape == "augmented_lagrangian":
            self.al_state[channel] = {
                "born": np.zeros(geom.n_born_dof, dtype=np.float64),
                "cone": np.zeros(geom.n_cone_facets, dtype=np.float64),
            }
        return pool

    @staticmethod
    def _is_weights(logp: np.ndarray, logq: np.ndarray, ok: np.ndarray, clip_logw: float = 8.0) -> Tuple[np.ndarray, float]:
        lp = np.asarray(logp, dtype=np.float64).reshape(-1)
        lq = np.asarray(logq, dtype=np.float64).reshape(-1)
        m = np.asarray(ok, dtype=bool).reshape(-1) & np.isfinite(lp) & np.isfinite(lq)
        w = np.zeros_like(lp)
        if not np.any(m):
            return w, 0.0
        dl = np.clip(lp[m] - lq[m], -clip_logw, clip_logw)
        dl = dl - float(np.max(dl))
        ew = np.exp(dl)
        s = max(float(np.sum(ew)), 1e-300)
        w[m] = ew / s
        ess_frac = float((1.0 / max(float(np.sum(w[m] ** 2)), 1e-300)) / max(float(np.sum(m)), 1.0))
        return w, ess_frac

    def evaluate_penalty_and_event_weights(
        self,
        logp_by_ch: Mapping[str, np.ndarray],
        ok_by_ch: Mapping[str, np.ndarray],
        sigma_tot_by_ch: Mapping[str, float],
        *,
        want_grad: bool = True,
    ) -> Dict[str, Any]:
        """Compute total theory penalty, exact zero-sum per-event weights ``c_events_by_ch``,
        and scalar ``c_log_sigma_by_ch`` for Stage-2 GN or Stage-3 LoRA Block B.
        """
        rec = self.recipe
        w_by_ch: Dict[str, np.ndarray] = {}
        ok_eff_by_ch: Dict[str, np.ndarray] = {}
        ess_by_ch: Dict[str, float] = {}
        for ch, pool in self.pools.items():
            if ch not in logp_by_ch:
                continue
            ok_e = pool.ok0 & np.asarray(ok_by_ch[ch], dtype=bool)
            w_c, ess_c = self._is_weights(logp_by_ch[ch], pool.logq, ok_e)
            w_by_ch[ch] = w_c
            ok_eff_by_ch[ch] = ok_e
            ess_by_ch[ch] = ess_c

        dP_dw_by_ch: Dict[str, np.ndarray] = {ch: np.zeros(pool.born_geom.n_ev, dtype=np.float64) for ch, pool in self.pools.items()}
        c_log_sig_by_ch: Dict[str, float] = {ch: 0.0 for ch in self.pools}
        pen_total = 0.0
        diag_ch: Dict[str, Dict[str, Any]] = {}
        diag_pairs: Dict[str, Dict[str, Any]] = {}

        want_single = (rec.born_mode != "none" and rec.lam_born > 0.0) or (rec.use_cone and rec.lam_cone > 0.0)
        for ch, pool in self.pools.items():
            if ch not in w_by_ch:
                continue
            geom = pool.born_geom
            dof_sc_b, dof_sc_c = self._channel_dof_scales(ch, geom)
            al_c = self.al_state.get(ch)
            bc = evaluate_born_and_cone_on_weights(
                geom,
                w_by_ch[ch],
                float(sigma_tot_by_ch[ch]),
                born_mode=rec.born_mode if rec.born_mode != "none" else "rate_coupled",
                use_cone=rec.use_cone,
                lam_born=(rec.lam_born * dof_sc_b) if rec.born_mode != "none" else 0.0,
                lam_cone=(rec.lam_cone * dof_sc_c) if rec.use_cone else 0.0,
                loss_shape=rec.loss_shape,
                huber_delta=rec.huber_delta,
                born_deadzone_tau=rec.born_deadzone_tau,
                cone_margin=rec.cone_margin,
                al_multipliers_born=None if al_c is None else al_c.get("born"),
                al_multipliers_cone=None if al_c is None else al_c.get("cone"),
                al_budget_z=rec.al_budget_z,
                al_rho=rec.al_rho,
                want_grad=(want_grad and want_single),
            )
            diag_ch[ch] = {
                "born_chi2": bc["born_chi2"],
                "born_dof": bc["born_dof"],
                "born_z_score": bc["born_z_score"],
                "cone_chi2": bc["cone_chi2"],
                "cone_n_viol_3sigma": bc["cone_n_viol_3sigma"],
                "cone_min_z": bc["cone_min_z"],
                "ess_frac": ess_by_ch[ch],
                "dof_scale_born": dof_sc_b,
                "dof_scale_cone": dof_sc_c,
                "penalty": bc["penalty_total"],
            }
            if want_single:
                pen_total += bc["penalty_total"]
                if want_grad and bc["dP_dw"] is not None:
                    dP_dw_by_ch[ch] += bc["dP_dw"]
                    c_log_sig_by_ch[ch] += bc["dP_dlog_sigma"]

        # Multi-channel pair priors
        if (rec.use_lfu and rec.lam_lfu > 0.0) or (rec.use_charge_sym and rec.lam_charge > 0.0):
            seen = set()
            for ch, pool in self.pools.items():
                if ch not in w_by_ch:
                    continue
                sp = pool.born_geom.spec
                for rel, partner, lam_r, act_r in (
                    ("lfu", sp.lfu_partner, rec.lam_lfu, rec.use_lfu),
                    ("charge_sym", sp.charge_partner, rec.lam_charge, rec.use_charge_sym),
                ):
                    if not act_r or lam_r <= 0.0 or partner is None or partner not in w_by_ch:
                        continue
                    pk = (rel, tuple(sorted((ch, partner))))
                    if pk in seen:
                        continue
                    seen.add(pk)
                    ga = pool.born_geom
                    gb = self.pools[partner].born_geom
                    dof_sc = self._pair_dof_scale(ch, partner, ga, gb)
                    pr = evaluate_multichan_pair_priors(
                        ga,
                        w_by_ch[ch],
                        float(sigma_tot_by_ch[ch]),
                        gb,
                        w_by_ch[partner],
                        float(sigma_tot_by_ch[partner]),
                        relation=rel,
                        lam=float(lam_r) * dof_sc,
                        loss_shape=rec.loss_shape if rec.loss_shape not in ("augmented_lagrangian", "deadzone_huber") else "huber",
                        huber_delta=rec.huber_delta,
                        anchor_paired=rec.pair_anchor_diff,
                        want_grad=want_grad,
                    )
                    pen_total += pr["penalty"]
                    diag_pairs[f"{rel}:{ch}<->{partner}"] = {
                        "chi2": pr["chi2"],
                        "dof": pr["dof"],
                        "z_score": pr["z_score"],
                        "penalty": pr["penalty"],
                    }
                    if want_grad and pr["dP_dwa"] is not None and pr["dP_dwb"] is not None:
                        dP_dw_by_ch[ch] += pr["dP_dwa"]
                        dP_dw_by_ch[partner] += pr["dP_dwb"]
                        c_log_sig_by_ch[ch] += pr["dP_dlog_sa"]
                        c_log_sig_by_ch[partner] += pr["dP_dlog_sb"]

        # Convert dP/dw_i into exact zero-sum dP/d(log p_i) = w_i * (dP/dw_i - sum_j w_j dP/dw_j)
        c_events_raw: Dict[str, np.ndarray] = {}
        c_events_routed: Dict[str, np.ndarray] = {}
        for ch, pool in self.pools.items():
            if ch not in w_by_ch:
                continue
            w_c = w_by_ch[ch]
            g_w = dP_dw_by_ch[ch]
            c_raw = w_c * (g_w - float(np.sum(w_c * g_w)))
            c_events_raw[ch] = c_raw
            if rec.gradient_routing == "decoupled_z_rate":
                c_events_routed[ch] = np.zeros_like(c_raw)
            elif rec.gradient_routing == "hadron_orth":
                c_events_routed[ch] = uniformize_event_weights_within_cells(
                    c_raw, pool.ce_ids, valid_mask=ok_eff_by_ch[ch]
                )
            else:
                c_events_routed[ch] = c_raw.copy()

        # Target modules for Stage-3 Block B neural backprop
        if rec.gradient_routing == "decoupled_z_rate":
            neural_targets = ()
        elif rec.gradient_routing == "decoupled_z_c_rate":
            neural_targets = ("composition",)
        else:
            neural_targets = ("composition", "kinematics")

        return {
            "penalty_total": float(pen_total),
            "c_events_raw_by_ch": c_events_raw,
            "c_events_neural_by_ch": c_events_routed,
            "c_log_sigma_by_ch": c_log_sig_by_ch,
            "neural_backprop_modules": neural_targets,
            "diagnostics": {"channels": diag_ch, "pairs": diag_pairs},
        }

    def eval_xi_gn_terms(
        self,
        logp_by_ch: Mapping[str, np.ndarray],
        ok_by_ch: Mapping[str, np.ndarray],
        scores_xi_by_ch: Mapping[str, np.ndarray],
        sigma_tot_by_ch: Mapping[str, float],
        d_log_sigma_dxi_by_ch: Mapping[str, np.ndarray],
    ) -> Dict[str, Any]:
        """Compute exact gradient ``g_th_xi [D_xi]`` and PSD Gauss-Newton Hessian ``H_th_xi [D_xi, D_xi]``
        for Stage-2 / Stage-3 Block-A ``(z', theta_rate)`` Fisher-GN updates.

        Add directly into ``_solve_joint_zt_gn_step`` / ``solve_cross_nucleus_xi_gn_step``:
          ``h_gn_total = h_gn_data + res["H_th_xi"]``
          ``g_gn_total = g_gn_data - res["g_th_xi"]``
          ``obj_total  = obj_data  + res["penalty_total"]``
        """
        missing_score_chs = [ch for ch in logp_by_ch if ch not in scores_xi_by_ch]
        if missing_score_chs:
            raise ValueError(
                f"eval_xi_gn_terms: channel(s) {missing_score_chs} present in logp_by_ch but absent from scores_xi_by_ch"
            )
        ev_res = self.evaluate_penalty_and_event_weights(
            logp_by_ch, ok_by_ch, sigma_tot_by_ch, want_grad=True
        )
        if not scores_xi_by_ch:
            raise ValueError("eval_xi_gn_terms: scores_xi_by_ch must be non-empty")
        first_ch = next(iter(scores_xi_by_ch))
        d_xi = int(np.asarray(scores_xi_by_ch[first_ch]).shape[1])
        g_th = np.zeros(d_xi, dtype=np.float64)
        H_th = np.zeros((d_xi, d_xi), dtype=np.float64)

        rec = self.recipe
        w_by_ch: Dict[str, np.ndarray] = {}
        s_xi_by_ch: Dict[str, np.ndarray] = {}
        s_bar_by_ch: Dict[str, np.ndarray] = {}
        dls_by_ch: Dict[str, np.ndarray] = {}
        for ch, pool in self.pools.items():
            if ch not in scores_xi_by_ch or ch not in logp_by_ch or ch not in sigma_tot_by_ch:
                continue
            s_xi = np.asarray(scores_xi_by_ch[ch], dtype=np.float64)
            dls = np.asarray(d_log_sigma_dxi_by_ch[ch], dtype=np.float64).reshape(d_xi)
            geom = pool.born_geom
            ok_e = pool.ok0 & np.asarray(ok_by_ch[ch], dtype=bool)
            w_c, _ = self._is_weights(logp_by_ch[ch], pool.logq, ok_e)
            s_masked = np.where(ok_e[:, None], s_xi, 0.0)
            s_xi_ok = np.where((ok_e & (w_c > 0.0))[:, None], s_masked, 0.0)
            c_raw = ev_res["c_events_raw_by_ch"][ch]
            g_th += c_raw @ s_xi_ok + float(ev_res["c_log_sigma_by_ch"][ch]) * dls

            # Exact PSD Gauss-Newton curvature J_born^T Sigma_inv J_born + J_cone_act^T J_cone_act
            w_by_ch[ch] = w_c
            s_xi_by_ch[ch] = s_xi_ok
            s_bar_by_ch[ch] = w_c @ s_xi_ok
            dls_by_ch[ch] = dls
            dof_sc_b, dof_sc_c = self._channel_dof_scales(ch, geom)

            for c in range(geom.n_cells):
                idx_c = geom.cell_event_indices[c]
                P_c = geom.event_pk[idx_c]  # [n_c, K+1]
                wc_i = w_c[idx_c]
                s_c = max(float(np.sum(wc_i)), 1e-300)
                w_norm_c = wc_i / s_c
                m0_c = float(geom.cell_mass_anchor[c])
                p_bar_c = w_norm_c @ P_c
                M_c = m0_c * p_bar_c
                # Exact d(M_hat_c)/dxi = m0_c * Cov_{w_norm_c}(P_c, s_xi[idx_c]) (scale-invariant!)
                s_mean_c = w_norm_c @ s_xi_ok[idx_c]
                dM_dxi = m0_c * (
                    ((P_c - p_bar_c[None, :]) * w_norm_c[:, None]).T @ (s_xi_ok[idx_c] - s_mean_c[None, :])
                )

                if rec.born_mode != "none" and rec.lam_born > 0.0:
                    J_z = geom.sigma_perp_inv_sqrt_list[c] @ (geom.pi_perp_list[c] @ dM_dxi)
                    if rec.loss_shape == "deadzone_huber":
                        z_b = geom.sigma_perp_inv_sqrt_list[c] @ (geom.pi_perp_list[c] @ M_c)
                        tau_dz = max(float(rec.born_deadzone_tau), 0.0)
                        exc = np.maximum(np.abs(z_b) - tau_dz, 0.0)
                        w_h = np.where(
                            np.abs(z_b) > tau_dz,
                            np.minimum(1.0, float(rec.huber_delta) / np.maximum(exc, 1e-12)),
                            0.0,
                        )
                        if np.any(w_h > 0.0):
                            H_th += (rec.lam_born * dof_sc_b) * (J_z.T @ (w_h[:, None] * J_z))
                    elif rec.loss_shape == "huber":
                        z_b = geom.sigma_perp_inv_sqrt_list[c] @ (geom.pi_perp_list[c] @ M_c)
                        w_h = np.minimum(1.0, float(rec.huber_delta) / np.maximum(np.abs(z_b), 1e-12))
                        H_th += (rec.lam_born * dof_sc_b) * (J_z.T @ (w_h[:, None] * J_z))
                    else:
                        H_th += (rec.lam_born * dof_sc_b) * (J_z.T @ J_z)
                if rec.use_cone and rec.lam_cone > 0.0:
                    cba_c = geom.cba_map_list[c] @ M_c
                    F_c = geom.cell_cone_normals_list[c]
                    se_f = geom.cell_cone_se_list[c]
                    z_f = (F_c @ cba_c) / se_f
                    act_idx = np.where(z_f + float(rec.cone_margin) < 0.0)[0]
                    if act_idx.size > 0:
                        j_f = ((F_c[act_idx] / se_f[act_idx, None]) @ geom.cba_map_list[c]) @ dM_dxi
                        H_th += (rec.lam_cone * dof_sc_c) * (j_f.T @ j_f)

        # Exact PSD multi-channel pair-prior (LFU, Charge-Symmetry) Gauss-Newton curvature
        if (rec.use_lfu and rec.lam_lfu > 0.0) or (rec.use_charge_sym and rec.lam_charge > 0.0):
            pair_loss_shape = (
                rec.loss_shape if rec.loss_shape not in ("augmented_lagrangian", "deadzone_huber") else "huber"
            )
            seen_pairs = set()
            for ch, pool_a in self.pools.items():
                if ch not in w_by_ch:
                    continue
                ga = pool_a.born_geom
                sp = ga.spec
                for rel, partner, lam_r, act_r in (
                    ("lfu", sp.lfu_partner, rec.lam_lfu, rec.use_lfu),
                    ("charge_sym", sp.charge_partner, rec.lam_charge, rec.use_charge_sym),
                ):
                    if not act_r or lam_r <= 0.0 or partner is None or partner not in w_by_ch:
                        continue
                    pk = (rel, tuple(sorted((ch, partner))))
                    if pk in seen_pairs:
                        continue
                    seen_pairs.add(pk)
                    gb = self.pools[partner].born_geom
                    lam_eff = float(lam_r) * self._pair_dof_scale(ch, partner, ga, gb)
                    if lam_eff <= 0.0:
                        continue

                    wa = w_by_ch[ch]
                    wb = w_by_ch[partner]
                    Sa = float(sigma_tot_by_ch[ch])
                    Sb = float(sigma_tot_by_ch[partner])
                    s_xi_a = s_xi_by_ch[ch]
                    s_xi_b = s_xi_by_ch[partner]
                    s_bar_a = s_bar_by_ch[ch]
                    s_bar_b = s_bar_by_ch[partner]
                    dls_a = dls_by_ch[ch]
                    dls_b = dls_by_ch[partner]

                    key_b = {
                        (
                            round(float(gb.cell_q_center[j]), 4),
                            round(float(gb.cell_w_center[j]), 4),
                            bool(gb.cell_is_cc[j]),
                        ): j
                        for j in range(gb.n_cells)
                    }
                    for i in range(ga.n_cells):
                        k_cell = (
                            round(float(ga.cell_q_center[i]), 4),
                            round(float(ga.cell_w_center[i]), 4),
                            bool(ga.cell_is_cc[i]),
                        )
                        if k_cell not in key_b:
                            continue
                        j = key_b[k_cell]
                        idx_a = ga.cell_event_indices[i]
                        idx_b = gb.cell_event_indices[j]
                        Pa = ga.event_pk[idx_a]
                        Pb = gb.event_pk[idx_b]
                        wa_i = wa[idx_a]
                        wb_j = wb[idx_b]
                        Ma = Sa * (wa_i @ Pa)
                        Mb = Sb * (wb_j @ Pb)
                        cba_a = ga.cba_map_list[i] @ Ma
                        cba_b = gb.cba_map_list[j] @ Mb
                        if rec.pair_anchor_diff:
                            cba_a = cba_a - ga.cell_cba_anchor[i]
                            cba_b = cba_b - gb.cell_cba_anchor[j]

                        R_mat, L_inv = _pair_cell_operator(ga, i, gb, j, rel)
                        z_diff = L_inv @ (R_mat @ (cba_a - cba_b))

                        dMa_dxi = np.outer(Ma, dls_a) + Sa * (
                            (Pa * wa_i[:, None]).T @ (s_xi_a[idx_a] - s_bar_a[None, :])
                        )
                        dMb_dxi = np.outer(Mb, dls_b) + Sb * (
                            (Pb * wb_j[:, None]).T @ (s_xi_b[idx_b] - s_bar_b[None, :])
                        )
                        J_diff_xi = L_inv @ (R_mat @ (ga.cba_map_list[i] @ dMa_dxi - gb.cba_map_list[j] @ dMb_dxi))

                        if pair_loss_shape == "quadratic":
                            H_th += lam_eff * (J_diff_xi.T @ J_diff_xi)
                        else:
                            w_h = np.minimum(1.0, float(rec.huber_delta) / np.maximum(np.abs(z_diff), 1e-12))
                            H_th += lam_eff * (J_diff_xi.T @ (w_h[:, None] * J_diff_xi))

        H_th = 0.5 * (H_th + H_th.T)
        return {
            "penalty_total": ev_res["penalty_total"],
            "g_th_xi": g_th,
            "H_th_xi": H_th,
            "diagnostics": ev_res["diagnostics"],
        }


def build_3block_orthogonal_whitener(
    psi_raw: np.ndarray,
    w_fit: np.ndarray,
    n_z: int,
    n_c: int,
    *,
    clip_sigma: float = 20.0,
    rcond: float = 1e-8,
) -> Dict[str, Any]:
    """Fit exact 3-block ``[z' | C_perp_z | K_perp_zC]`` Fisher whitener compatible with ``TangentBasisV112``.

    Unlike the 2-block ``[z' | CK_perp]`` whitener in ``jvp_release.py`` (which mixes ``C`` and ``K``
    columns inside the second block), this strictly block-upper-triangular Gram-Schmidt whitener keeps:
      - Block 1 ``[0 : k_z]`` purely in ``z'``,
      - Block 2 ``[k_z : k_z + k_c]`` purely in ``(z', C)`` (ZERO ``K`` contamination!),
      - Block 3 ``[k_z + k_c : k_z + k_c + k_k]`` as the ``K`` complement orthogonal to ``(z', C)``.
    Thus ``R5_decoupled_born_cone`` (zeroing ``K``) and ``R6_hadron_orth_born_cone`` (hadron-orthogonalizing
    ``K``) isolate ``K`` with zero leakage into ``C`` while maintaining exact ``E_w[psi^T psi] = I``.
    """
    raw = np.asarray(psi_raw, dtype=np.float64)
    w = np.asarray(w_fit, dtype=np.float64)
    if raw.ndim != 2:
        raise ValueError(f"psi_raw must be 2-D, got shape {raw.shape}")
    N, M = raw.shape
    if w.shape != (N,):
        raise ValueError(f"w_fit shape {w.shape} != ({N},)")
    w_sum = float(np.sum(np.maximum(w, 0.0)))
    if w_sum <= 0.0:
        raise ValueError("w_fit must have positive total weight")
    wn = np.maximum(w, 0.0) / w_sum

    nz = int(n_z)
    nc = int(n_c)
    nk = M - nz - nc
    if nz < 0 or nc < 0 or nk < 0:
        raise ValueError(f"Invalid block dims n_z={nz}, n_c={nc} for M={M}")

    mu_raw = np.sum(wn[:, None] * raw, axis=0)
    xc = raw - mu_raw[None, :]
    sd_raw = np.sqrt(np.maximum(np.sum(wn[:, None] * (xc ** 2), axis=0), 1e-24))
    z_std = xc / sd_raw[None, :]
    if clip_sigma > 0.0:
        z_std = np.clip(z_std, -float(clip_sigma), float(clip_sigma))
    mu_post = np.sum(wn[:, None] * z_std, axis=0)
    zc = z_std - mu_post[None, :]

    def _whiten_block(Z_blk: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if Z_blk.shape[1] == 0:
            return np.zeros((Z_blk.shape[1], 0), dtype=np.float64), np.zeros((N, 0), dtype=np.float64)
        G = (Z_blk * wn[:, None]).T @ Z_blk
        G = 0.5 * (G + G.T)
        ev, U = np.linalg.eigh(G)
        order = np.argsort(ev)[::-1]
        ev, U = ev[order], U[:, order]
        keep = ev > float(rcond) * max(float(ev[0]), 1e-30)
        W_sub = U[:, keep] / np.sqrt(ev[keep])[None, :]
        return W_sub, Z_blk @ W_sub

    # Block 1: z'
    Wz_sub, psi_z = _whiten_block(zc[:, :nz])
    k_z = int(Wz_sub.shape[1])
    Wz_full = np.zeros((M, k_z), dtype=np.float64)
    if nz > 0 and k_z > 0:
        Wz_full[:nz, :] = Wz_sub

    # Block 2: C orthogonalized against z'
    if nc > 0:
        Zc = zc[:, nz : nz + nc]
        if k_z > 0:
            B_zc = (psi_z * wn[:, None]).T @ Zc
            Zc_perp = Zc - psi_z @ B_zc
        else:
            B_zc = np.zeros((0, nc), dtype=np.float64)
            Zc_perp = Zc
        Wc_sub, psi_c = _whiten_block(Zc_perp)
        k_c = int(Wc_sub.shape[1])
        Wc_full = np.zeros((M, k_c), dtype=np.float64)
        if k_z > 0 and k_c > 0:
            Wc_full[:nz, :] = -(Wz_full[:nz, :] @ B_zc) @ Wc_sub
        if k_c > 0:
            Wc_full[nz : nz + nc, :] = Wc_sub
    else:
        psi_c = np.zeros((N, 0), dtype=np.float64)
        Wc_full = np.zeros((M, 0), dtype=np.float64)
        k_c = 0

    # Block 3: K orthogonalized against [z', C]
    W_zc_full = np.hstack([Wz_full, Wc_full]) if (k_z + k_c) > 0 else np.zeros((M, 0), dtype=np.float64)
    psi_zc = np.hstack([psi_z, psi_c]) if (k_z + k_c) > 0 else np.zeros((N, 0), dtype=np.float64)
    if nk > 0:
        Zk = zc[:, nz + nc :]
        if psi_zc.shape[1] > 0:
            B_zck = (psi_zc * wn[:, None]).T @ Zk
            Zk_perp = Zk - psi_zc @ B_zck
        else:
            B_zck = np.zeros((0, nk), dtype=np.float64)
            Zk_perp = Zk
        Wk_sub, _ = _whiten_block(Zk_perp)
        k_k = int(Wk_sub.shape[1])
        Wk_full = np.zeros((M, k_k), dtype=np.float64)
        if psi_zc.shape[1] > 0 and k_k > 0:
            Wk_full[: nz + nc, :] = -(W_zc_full[: nz + nc, :] @ B_zck) @ Wk_sub
        if k_k > 0:
            Wk_full[nz + nc :, :] = Wk_sub
    else:
        Wk_full = np.zeros((M, 0), dtype=np.float64)
        k_k = 0

    W_ortho = np.hstack([Wz_full, Wc_full, Wk_full]) if (k_z + k_c + k_k) > 0 else np.zeros((M, 0), dtype=np.float64)
    psi_ortho = zc @ W_ortho
    G_chk = (psi_ortho * wn[:, None]).T @ psi_ortho
    ortho_err = float(np.linalg.norm(G_chk - np.eye(W_ortho.shape[1]), ord="fro"))
    return {
        "mu_raw": mu_raw,
        "sd_raw": sd_raw,
        "clip_sigma": float(clip_sigma),
        "mu_post": mu_post,
        "W_ortho": W_ortho,
        "psi_ortho": psi_ortho,
        "n_z": k_z,
        "n_c": k_c,
        "n_k": k_k,
        "ortho_err": ortho_err,
    }


# ---------------------------------------------------------------------------
# Promoted Production Adaptation Defaults (R10_full, broadband [0.15, 6.0] GeV)
# ---------------------------------------------------------------------------
DEFAULT_ADAPTATION_THEORY_RECIPE: str = "R10_full"
DEFAULT_ADAPTATION_THEORY_LAM_SCALE: float = 0.50
DEFAULT_ADAPTATION_THEORY_FLUX_MODE: str = "broadband"
DEFAULT_ADAPTATION_THEORY_E_LO: float = 0.15
DEFAULT_ADAPTATION_THEORY_E_HI: float = 6.0
DEFAULT_ADAPTATION_THEORY_MAX_DOF_SCALE: float = 1.0
DEFAULT_ADAPTATION_THEORY_POOL_EVENTS: int = 8192
DEFAULT_ADAPTATION_THEORY_CHANNELS: Tuple[str, ...] = (
    "nu14_Ar40",
    "nu12_Ar40",
    "nu14_C12",
    "nu-14_C12",
)


def resolve_adaptation_theory_recipe(
    recipe: Optional[str] = DEFAULT_ADAPTATION_THEORY_RECIPE,
    *,
    lam_scale: float = DEFAULT_ADAPTATION_THEORY_LAM_SCALE,
) -> Optional[TheoryRecipeSpec]:
    """Resolve an adaptation soft-theory recipe scaled by ``lam_scale``, or ``None`` when opted out.

    Opt-out values: ``None``, ``""``, ``"none"``, ``"off"``, ``"R0"``, ``"R0_unconstrained"``,
    or ``lam_scale <= 0``.
    """
    if recipe is None:
        return None
    key = str(recipe).strip()
    if not key or key.lower() in ("none", "off", "r0", "r0_unconstrained"):
        return None
    scale = float(lam_scale)
    if scale <= 0.0:
        return None
    base = get_recipe(key)
    if base.short_id == "R0" or base.born_mode == "none" and not (
        base.use_cone or base.use_lfu or base.use_charge_sym or base.use_azimuthal_n3
    ):
        return None
    return base.with_overrides(
        lam_born=float(base.lam_born) * scale,
        lam_cone=float(base.lam_cone) * scale,
        lam_lfu=float(base.lam_lfu) * scale,
        lam_charge=float(base.lam_charge) * scale,
        lam_az=float(base.lam_az) * scale,
    )


def build_default_stage23_theory_adapter(
    *,
    recipe: Optional[str] = DEFAULT_ADAPTATION_THEORY_RECIPE,
    lam_scale: float = DEFAULT_ADAPTATION_THEORY_LAM_SCALE,
    n_data_dof: int = 100,
    n_data_dof_by_ch: Optional[Mapping[str, int]] = None,
    max_dof_scale: Optional[float] = DEFAULT_ADAPTATION_THEORY_MAX_DOF_SCALE,
    allow_high_e_beyond_9_gev: bool = False,
) -> Optional[Stage23TheoryAdapter]:
    """Construct a production ``Stage23TheoryAdapter`` (default ``R10_full`` @ ``lam_scale=0.50``),
    returning ``None`` cleanly when opted out via ``recipe='R0'|'none'`` or ``lam_scale <= 0``.
    """
    spec = resolve_adaptation_theory_recipe(recipe, lam_scale=lam_scale)
    if spec is None:
        return None
    return Stage23TheoryAdapter(
        spec,
        n_data_dof=n_data_dof,
        n_data_dof_by_ch=n_data_dof_by_ch,
        max_dof_scale=max_dof_scale,
        allow_high_e_beyond_9_gev=allow_high_e_beyond_9_gev,
    )


def add_theory_adaptation_cli_args(
    parser: argparse.ArgumentParser,
    *,
    default_recipe: Optional[str] = None,
    default_lam_scale: Optional[float] = None,
    default_flux_mode: Optional[str] = None,
    default_e_lo: float = DEFAULT_ADAPTATION_THEORY_E_LO,
    default_e_hi: float = DEFAULT_ADAPTATION_THEORY_E_HI,
    default_pool_events: int = DEFAULT_ADAPTATION_THEORY_POOL_EVENTS,
    default_max_dof_scale: float = DEFAULT_ADAPTATION_THEORY_MAX_DOF_SCALE,
    default_channels: Sequence[str] = DEFAULT_ADAPTATION_THEORY_CHANNELS,
) -> None:
    """Register canonical production soft-theory guardrail CLI flags on Stage-2/3 parsers.

    Honors ``SC_UQ_THEORY_RECIPE``, ``SC_UQ_THEORY_LAM_SCALE``, and ``SC_UQ_THEORY_FLUX_MODE``
    environment overrides when explicitly set, defaulting otherwise to conservative ``R10_full``
    at ``lam_scale=0.50`` on a broadband ``[0.15, 6.0]`` GeV multi-channel pool.
    Pass ``--theory-recipe R0`` (or ``none``) to disable for legacy ablation reproduction.
    """
    eff_recipe = (
        str(default_recipe)
        if default_recipe is not None
        else os.environ.get("SC_UQ_THEORY_RECIPE", DEFAULT_ADAPTATION_THEORY_RECIPE)
    )
    eff_lam = (
        float(default_lam_scale)
        if default_lam_scale is not None
        else float(os.environ.get("SC_UQ_THEORY_LAM_SCALE", str(DEFAULT_ADAPTATION_THEORY_LAM_SCALE)))
    )
    eff_flux = (
        str(default_flux_mode)
        if default_flux_mode is not None
        else os.environ.get("SC_UQ_THEORY_FLUX_MODE", DEFAULT_ADAPTATION_THEORY_FLUX_MODE)
    )
    parser.add_argument(
        "--theory-recipe",
        default=eff_recipe,
        help=(
            "Soft scattering-theory guardrail recipe (default: R10_full conservative dead-zone "
            "Born+Cone+anchored LFU/CSym; pass 'R0' or 'none' to opt out for legacy reproduction)"
        ),
    )
    parser.add_argument(
        "--theory-lam-scale",
        type=float,
        default=eff_lam,
        help="Global multiplier on soft-theory penalty lambdas (default: 0.50; <=0 disables)",
    )
    parser.add_argument(
        "--theory-flux-mode",
        choices=("broadband", "exp"),
        default=eff_flux,
        help="Theory pool flux: broadband [e_lo, e_hi] flat flux (default) or experimental data flux",
    )
    parser.add_argument(
        "--theory-e-lo",
        type=float,
        default=float(default_e_lo),
        help="Lower energy bound (GeV) for broadband flat-flux theory pools (default: 0.15)",
    )
    parser.add_argument(
        "--theory-e-hi",
        type=float,
        default=float(default_e_hi),
        help="Upper energy bound (GeV, <=9.0) for broadband flat-flux theory pools (default: 6.0)",
    )
    parser.add_argument(
        "--theory-pool-events",
        type=int,
        default=int(default_pool_events),
        help="Outer-round unweighted events per broadband theory channel pool (default: 8192)",
    )
    parser.add_argument(
        "--theory-max-dof-scale",
        type=float,
        default=float(default_max_dof_scale),
        help="Per-channel upper cap on Born/Cone DoF scaling factor (default: 1.0)",
    )
    parser.add_argument(
        "--theory-channels",
        default=",".join(str(c) for c in default_channels),
        help="Comma-separated multi-channel theory pool roster (auto-filtered by available templates)",
    )


def make_broadband_flat_external_flux(
    *,
    e_lo: float = DEFAULT_ADAPTATION_THEORY_E_LO,
    e_hi: float = DEFAULT_ADAPTATION_THEORY_E_HI,
    n_bins: int = 117,
    allow_high_e: bool = False,
    allow_high_e_beyond_9_gev: Optional[bool] = None,
    e_lo_bins: Optional[Sequence[float]] = None,
    e_hi_bins: Optional[Sequence[float]] = None,
) -> Any:
    """Build a flat-flux ``ExternalFluxSpectrum`` on ``[e_lo, e_hi]`` GeV (strictly <= 9.0 GeV unless high-E opted in)."""
    from nutmeg.uq.external_ch_experiments import ExternalFluxSpectrum

    eff_allow_high_e = bool(allow_high_e) or (
        bool(allow_high_e_beyond_9_gev) if allow_high_e_beyond_9_gev is not None else False
    )
    lo = float(e_lo)
    hi = float(e_hi) if eff_allow_high_e else min(float(e_hi), ENERGY_SUPPORT_HARD_MAX_GEV)
    if hi <= lo:
        raise ValueError(f"Invalid broadband theory energy window [{lo}, {hi})")
    if e_lo_bins is not None and e_hi_bins is not None and eff_allow_high_e:
        e_lo_arr = np.asarray(e_lo_bins, dtype=np.float64).reshape(-1)
        e_hi_arr = np.asarray(e_hi_bins, dtype=np.float64).reshape(-1)
        if e_lo_arr.size == 0 or e_lo_arr.size != e_hi_arr.size:
            raise ValueError("Invalid explicit e_lo_bins / e_hi_bins passed to make_broadband_flat_external_flux")
        lo = float(e_lo_arr[0])
        hi = float(e_hi_arr[-1])
    else:
        edges = np.linspace(lo, hi, int(n_bins) + 1, dtype=np.float64)
        e_lo_arr = edges[:-1]
        e_hi_arr = edges[1:]
    e_mid = 0.5 * (e_lo_arr + e_hi_arr)
    de = e_hi_arr - e_lo_arr
    phi_bin = de / max(float(np.sum(de)), 1e-30)
    mean_e = float(np.sum(phi_bin * e_mid))
    return ExternalFluxSpectrum(
        name=f"broadband_flat_{lo:.2f}_{hi:.1f}",
        beamline="broadband_theory_flat",
        e_lo_full=e_lo_arr.copy(),
        e_hi_full=e_hi_arr.copy(),
        phi_bin_full=phi_bin.copy(),
        phi_total_full=1.0,
        e_min_support=lo,
        e_max_support=hi,
        e_lo=e_lo_arr,
        e_hi=e_hi_arr,
        e_mid=e_mid,
        de=de,
        phi_bin=phi_bin,
        phi_over_phi_tot=phi_bin.copy(),
        phi_over_phi_support=phi_bin.copy(),
        phi_frac_lt_support=0.0,
        phi_frac_in_support=1.0,
        phi_frac_ge_support=0.0,
        phi_frac_90_100=0.0,
        mean_e_full_gev=mean_e,
        mean_e_support_gev=mean_e,
        source_file="<broadband_flat_theory>",
    )


def discover_channel_template_shards(
    explicit_templates: Mapping[str, str | Path],
    channels: Sequence[str],
    *,
    search_dirs: Sequence[str | Path] = (),
) -> Dict[str, Path]:
    """Resolve per-channel ``ar_mix_<channel>_*.pt`` template shards from explicit paths and sibling dirs."""
    resolved: Dict[str, Path] = {}
    cand_dirs: List[Path] = []
    for ch, path_val in explicit_templates.items():
        if not path_val:
            continue
        p = Path(path_val)
        if p.is_file():
            resolved[str(ch)] = p
            if p.parent not in cand_dirs:
                cand_dirs.append(p.parent)
    for d in search_dirs:
        if not d:
            continue
        dp = Path(d)
        if dp.is_dir() and dp not in cand_dirs:
            cand_dirs.append(dp)
    for ch in channels:
        ch_s = str(ch).strip()
        if not ch_s or ch_s in resolved:
            continue
        for dp in cand_dirs:
            hits = sorted(dp.glob(f"ar_mix_{ch_s}_*.pt"))
            if hits:
                resolved[ch_s] = hits[0]
                break
    return resolved


class Stage23RuntimeTheoryHook:
    """Unified multi-channel broadband soft-theory guardrail hook for Stage-2/3 neural pipelines.

    Plugs cleanly into ``scripts/microboone_2609_40237_m2mc_pipeline.py``,
    ``scripts/run_track2_joint_rate_shape.py``, and ``scripts/run_track5b_cross_nucleus_joint.py``.
    When opted out (``recipe in {'R0', 'none', 'off'}`` or ``lam_scale <= 0``), ``self.enabled``
    is ``False`` and every method is a zero-cost no-op.
    """

    def __init__(
        self,
        *,
        recipe: Optional[str] = DEFAULT_ADAPTATION_THEORY_RECIPE,
        lam_scale: float = DEFAULT_ADAPTATION_THEORY_LAM_SCALE,
        flux_mode: str = DEFAULT_ADAPTATION_THEORY_FLUX_MODE,
        e_lo: float = DEFAULT_ADAPTATION_THEORY_E_LO,
        e_hi: float = DEFAULT_ADAPTATION_THEORY_E_HI,
        pool_events: int = DEFAULT_ADAPTATION_THEORY_POOL_EVENTS,
        max_dof_scale: Optional[float] = DEFAULT_ADAPTATION_THEORY_MAX_DOF_SCALE,
        n_data_dof: int = 100,
        n_data_dof_by_ch: Optional[Mapping[str, int]] = None,
        channels: Sequence[str] = DEFAULT_ADAPTATION_THEORY_CHANNELS,
        template_shards: Optional[Mapping[str, str | Path]] = None,
        min_cell_events: int = 120,
        allow_high_e_beyond_9_gev: bool = False,
        runtime: Any = None,
    ) -> None:
        self.recipe_name_arg = str(recipe) if recipe is not None else "none"
        self.lam_scale = float(lam_scale)
        self.flux_mode = str(flux_mode).strip().lower()
        self.allow_high_e_beyond_9_gev = bool(allow_high_e_beyond_9_gev)
        self.e_lo = float(e_lo)
        if self.allow_high_e_beyond_9_gev:
            e_hi_cap = float(getattr(runtime, "e_hi_support", 50.0))
        else:
            e_hi_cap = ENERGY_SUPPORT_HARD_MAX_GEV
        self.e_hi = min(float(e_hi), e_hi_cap)
        self.pool_events = max(int(pool_events), 512)
        self.max_dof_scale = max_dof_scale
        self.min_cell_events = max(int(min_cell_events), 32)
        self.requested_channels: Tuple[str, ...] = tuple(str(c).strip() for c in channels if str(c).strip())
        self.adapter = build_default_stage23_theory_adapter(
            recipe=recipe,
            lam_scale=lam_scale,
            n_data_dof=n_data_dof,
            n_data_dof_by_ch=n_data_dof_by_ch,
            max_dof_scale=max_dof_scale,
            allow_high_e_beyond_9_gev=self.allow_high_e_beyond_9_gev,
        )
        self.template_paths: Dict[str, Path] = (
            discover_channel_template_shards(template_shards or {}, self.requested_channels)
            if self.adapter is not None
            else {}
        )
        self._tmpl_rows_cache: Dict[str, Dict[str, Any]] = {}
        self._round_state: Dict[str, Dict[str, Any]] = {}
        self.last_diagnostics: Dict[str, Any] = {}

    @classmethod
    def from_args(
        cls,
        args: Any,
        *,
        n_data_dof: int,
        n_data_dof_by_ch: Optional[Mapping[str, int]] = None,
        template_shards: Optional[Mapping[str, str | Path]] = None,
        min_cell_events: int = 120,
        allow_high_e_beyond_9_gev: Optional[bool] = None,
        runtime: Any = None,
    ) -> "Stage23RuntimeTheoryHook":
        ch_raw = getattr(args, "theory_channels", ",".join(DEFAULT_ADAPTATION_THEORY_CHANNELS))
        if isinstance(ch_raw, str):
            chs = tuple(s.strip() for s in ch_raw.split(",") if s.strip())
        else:
            chs = tuple(str(s).strip() for s in ch_raw if str(s).strip())
        eff_allow_high_e = (
            bool(allow_high_e_beyond_9_gev)
            if allow_high_e_beyond_9_gev is not None
            else bool(
                getattr(
                    args,
                    "allow_high_e_beyond_9_gev",
                    getattr(args, "theory_allow_high_e_beyond_9_gev", False),
                )
            )
        )
        return cls(
            recipe=getattr(args, "theory_recipe", DEFAULT_ADAPTATION_THEORY_RECIPE),
            lam_scale=float(getattr(args, "theory_lam_scale", DEFAULT_ADAPTATION_THEORY_LAM_SCALE)),
            flux_mode=str(getattr(args, "theory_flux_mode", DEFAULT_ADAPTATION_THEORY_FLUX_MODE)),
            e_lo=float(getattr(args, "theory_e_lo", DEFAULT_ADAPTATION_THEORY_E_LO)),
            e_hi=float(getattr(args, "theory_e_hi", DEFAULT_ADAPTATION_THEORY_E_HI)),
            pool_events=int(getattr(args, "theory_pool_events", DEFAULT_ADAPTATION_THEORY_POOL_EVENTS)),
            max_dof_scale=float(getattr(args, "theory_max_dof_scale", DEFAULT_ADAPTATION_THEORY_MAX_DOF_SCALE)),
            n_data_dof=n_data_dof,
            n_data_dof_by_ch=n_data_dof_by_ch,
            channels=chs,
            template_shards=template_shards,
            min_cell_events=min_cell_events,
            allow_high_e_beyond_9_gev=eff_allow_high_e,
            runtime=runtime,
        )

    @property
    def enabled(self) -> bool:
        return self.adapter is not None

    @property
    def is_penalty_nonnegative(self) -> bool:
        """True when ``penalty_total >= 0.0`` is mathematically guaranteed for every evaluation."""
        if (not self.enabled) or (self.adapter is None):
            return True
        return str(self.adapter.recipe.loss_shape) in ("quadratic", "huber", "deadzone_huber")

    def config_summary(self) -> Dict[str, Any]:
        if not self.enabled or self.adapter is None:
            return {
                "enabled": False,
                "recipe": self.recipe_name_arg,
                "lam_scale": float(self.lam_scale),
            }
        return {
            "enabled": True,
            "recipe": self.adapter.recipe.name,
            "short_id": self.adapter.recipe.short_id,
            "lam_scale": float(self.lam_scale),
            "flux_mode": self.flux_mode,
            "e_lo_gev": float(self.e_lo),
            "e_hi_gev": float(self.e_hi),
            "allow_high_e_beyond_9_gev": bool(self.allow_high_e_beyond_9_gev),
            "pool_events": int(self.pool_events),
            "max_dof_scale": None if self.max_dof_scale is None else float(self.max_dof_scale),
            "requested_channels": list(self.requested_channels),
            "active_channels": sorted(self._round_state.keys()),
            "discovered_templates": {k: str(v) for k, v in sorted(self.template_paths.items())},
        }

    def _load_template_row(self, channel: str, rt: Any) -> Optional[Dict[str, Any]]:
        if channel in self._tmpl_rows_cache:
            return self._tmpl_rows_cache[channel]
        rt_rows = getattr(rt, "template_rows", None)
        if isinstance(rt_rows, Mapping) and channel in rt_rows and rt_rows[channel] is not None:
            self._tmpl_rows_cache[channel] = rt_rows[channel]
            return rt_rows[channel]
        if channel == "nu14_Ar40" and getattr(rt, "template_row", None) is not None:
            self._tmpl_rows_cache[channel] = rt.template_row
            return rt.template_row
        if channel == "nu14_Ar40" and getattr(rt, "ar40_template_row", None) is not None:
            self._tmpl_rows_cache[channel] = rt.ar40_template_row
            return rt.ar40_template_row
        if channel == "nu14_C12" and getattr(rt, "c12_template_row", None) is not None:
            self._tmpl_rows_cache[channel] = rt.c12_template_row
            return rt.c12_template_row
        if channel == "nu14_p" and getattr(rt, "p_template_row", None) is not None:
            self._tmpl_rows_cache[channel] = rt.p_template_row
            return rt.p_template_row
        p = self.template_paths.get(channel)
        if p is None or not p.is_file():
            return None
        import fastsc as FS
        import torch

        raw = torch.load(str(p), map_location="cpu", weights_only=False)
        tab = FS.RaggedTable(raw, "cpu")
        raw_row = tab.gather(torch.tensor([0], dtype=torch.long))
        self._tmpl_rows_cache[channel] = raw_row
        return raw_row

    def _channel_flat_rate_info_torch(
        self,
        rt: Any,
        channel: str,
        z_t: Any,
        *,
        e_lo_b: np.ndarray,
        e_hi_b: np.ndarray,
        theta_rate_ar40: Optional[np.ndarray] = None,
        theta_rate_c12: Optional[np.ndarray] = None,
        c12_spline: Any = None,
        theta_rate_p: Optional[np.ndarray] = None,
        p_spline: Any = None,
        rate_shift_mode: str = "per_nucleus_spline",
    ) -> Dict[str, Any]:
        """Differentiable flat-flux ``log_sigma_b_1e38``, ``delta_b``, and ``log_sigma_flat`` for ``channel``."""
        import torch

        e_mid = 0.5 * (e_lo_b + e_hi_b)
        de_t = torch.as_tensor(e_hi_b - e_lo_b, dtype=torch.float64, device=rt.device)
        e_mid_t = torch.as_tensor(e_mid, dtype=torch.float64, device=rt.device)
        de_sum = float(np.sum(e_hi_b - e_lo_b))

        if channel == "nu14_Ar40" and hasattr(rt, "bnb_energy_log_probs_and_sigma") and (
            getattr(rt, "rate_model", None) is not None or getattr(rt.c, "rate_head", None) is None
        ):
            bi = rt.bnb_energy_log_probs_and_sigma(z_t, theta_rate=theta_rate_ar40)
            bnb_lo = np.asarray(rt.bnb_e_lo, dtype=np.float64)
            bnb_hi = np.asarray(rt.bnb_e_hi, dtype=np.float64)
            in_band = (bnb_lo >= float(e_lo_b[0]) - 1e-9) & (bnb_hi <= float(e_hi_b[-1]) + 1e-9)
            if int(np.sum(in_band)) < 5:
                in_band = np.ones_like(bnb_lo, dtype=bool)
            de_b = torch.as_tensor(bnb_hi[in_band] - bnb_lo[in_band], dtype=torch.float64, device=rt.device)
            ls_b = bi["log_sigma_b_1e38"].double()[in_band]
            log_sig_flat = torch.logsumexp(ls_b + torch.log(de_b.clamp_min(1e-30)), dim=0) - math.log(
                max(float(de_b.sum().item()), 1e-30)
            )
            return {
                "mode": "ar40_bnb_grid",
                "log_sigma_b": ls_b,
                "delta_b": bi["delta_log_sigma_b"].double(),
                "e_hi_grid_t": torch.as_tensor(bnb_hi, dtype=torch.float64, device=rt.device),
                "log_sigma_flat": log_sig_flat,
                "sigma_flat_1e38": torch.exp(log_sig_flat),
                "in_band": in_band,
            }

        if channel == "nu14_C12" and hasattr(rt, "c12_energy_log_probs_and_sigma"):
            flux_ext = make_broadband_flat_external_flux(
                e_lo=float(e_lo_b[0]),
                e_hi=float(e_hi_b[-1]),
                n_bins=len(e_lo_b),
                e_lo_bins=e_lo_b,
                e_hi_bins=e_hi_b,
                allow_high_e=(
                    self.allow_high_e_beyond_9_gev and float(e_hi_b[-1]) > ENERGY_SUPPORT_HARD_MAX_GEV
                ),
            )
            ri = rt.c12_energy_log_probs_and_sigma(
                flux_ext,
                z_t,
                rate_shift_mode=rate_shift_mode,
                c12_spline=c12_spline,
                theta_rate_c12=theta_rate_c12,
                theta_rate_ar40=theta_rate_ar40,
            )
            return {
                "mode": "c12_runtime",
                "log_sigma_b": ri["log_sigma_b_1e38"].double(),
                "delta_b": ri["delta_total_b"].double(),
                "e_hi_grid_t": torch.as_tensor(flux_ext.e_hi, dtype=torch.float64, device=rt.device),
                "e_mid_t": torch.as_tensor(flux_ext.e_mid, dtype=torch.float64, device=rt.device),
                "h1": ri.get("h1"),
                "log_sigma_flat": ri["log_sigma_tot"].double(),
                "sigma_flat_1e38": ri["sigma_tot_1e38"].double(),
                "flux_ext": flux_ext,
                "basis_c12": ri.get("basis_c12"),
                "basis_carried_ar40": ri.get("basis_carried_ar40"),
            }

        # Apply partner rate-spline shifts to partner channels so LFU (nu14_Ar40 <-> nu12_Ar40)
        # and Charge-Symmetry (nu14_C12 <-> nu-14_C12) never penalize nuclear rate offsets!
        def _as_torch_theta(th_v: Any) -> Optional[Any]:
            if th_v is None:
                return None
            if torch.is_tensor(th_v):
                return th_v.to(device=rt.device, dtype=torch.float64).view(-1)
            return torch.as_tensor(th_v, dtype=torch.float64, device=rt.device).view(-1)

        def _sigma_and_delta_from_single_h1(ch_name: str, extra_shift: Any = None) -> tuple[Any, Any, Any]:
            if hasattr(rt.c, "_log_sigma_from_h1"):
                h1_loc = rt.c.prefix_h1(ch_name, z_t[None, :])
                ls_2d_loc, _ = rt.c._log_sigma_from_h1(ch_name, h1_loc, e_mid_t[None, :])
            else:
                ls_2d_loc, _ = rt.c.predict_log_sigma_tot(ch_name, e_mid_t[None, :], z_t[None, :])
                h1_loc = rt.c.prefix_h1(ch_name, z_t[None, :])
            ls_b_loc = ls_2d_loc[0].double()
            if getattr(rt.c, "rate_head", None) is not None:
                delta_loc = rt.c.rate_head.delta_log_sigma(h1_loc, e_mid_t[None, :])[0].double()
            else:
                delta_loc = torch.zeros_like(ls_b_loc)
            if extra_shift is not None:
                ls_b_loc = ls_b_loc + extra_shift
                delta_loc = delta_loc + extra_shift
            return h1_loc, ls_b_loc, delta_loc

        if (
            channel == "nu12_Ar40"
            and theta_rate_ar40 is not None
            and getattr(rt, "rate_model", None) is not None
        ):
            from nutmeg.uq.external_ch_experiments import (
                interpolate_ar40_spline_delta_to_grid,
            )

            k_ar = int(rt.rate_model.n_knots)
            th_ar_t = _as_torch_theta(theta_rate_ar40)
            if k_ar > 0 and th_ar_t is not None:
                if th_ar_t.numel() != k_ar:
                    raise ValueError(f"nu12_Ar40 theta_rate_ar40 length {int(th_ar_t.numel())} != rate_model.n_knots={k_ar}")
                _, b_ar = interpolate_ar40_spline_delta_to_grid(
                    rt.rate_model, np.zeros(k_ar, dtype=np.float64), e_mid
                )
                d_th_ar = torch.as_tensor(b_ar, dtype=torch.float64, device=rt.device) @ th_ar_t
                h1, ls_b, delta_b = _sigma_and_delta_from_single_h1(channel, extra_shift=d_th_ar)
                log_sig_flat = torch.logsumexp(ls_b + torch.log(de_t.clamp_min(1e-30)), dim=0) - math.log(
                    max(de_sum, 1e-30)
                )
                return {
                    "mode": "ar40_partner_rate_head",
                    "log_sigma_b": ls_b,
                    "delta_b": delta_b,
                    "e_hi_grid_t": torch.as_tensor(e_hi_b, dtype=torch.float64, device=rt.device),
                    "e_mid_t": e_mid_t,
                    "h1": h1,
                    "log_sigma_flat": log_sig_flat,
                    "sigma_flat_1e38": torch.exp(log_sig_flat),
                    "basis_ar40": b_ar,
                }

        if channel == "nu-14_C12":
            if (
                rate_shift_mode == "per_nucleus_spline"
                and c12_spline is not None
                and int(getattr(c12_spline, "n_knots", 0)) > 0
                and theta_rate_c12 is not None
            ):
                th_c12_t = _as_torch_theta(theta_rate_c12)
                k_c12_sp = int(c12_spline.n_knots)
                if th_c12_t.numel() != k_c12_sp:
                    raise ValueError(f"nu-14_C12 theta_rate_c12 length {int(th_c12_t.numel())} != c12_spline.n_knots={k_c12_sp}")
                b_c12 = c12_spline.eval_basis(e_mid)
                d_th_c12 = torch.as_tensor(b_c12, dtype=torch.float64, device=rt.device) @ th_c12_t
                h1, ls_b, delta_b = _sigma_and_delta_from_single_h1(channel, extra_shift=d_th_c12)
                log_sig_flat = torch.logsumexp(ls_b + torch.log(de_t.clamp_min(1e-30)), dim=0) - math.log(
                    max(de_sum, 1e-30)
                )
                return {
                    "mode": "c12_partner_rate_head",
                    "log_sigma_b": ls_b,
                    "delta_b": delta_b,
                    "e_hi_grid_t": torch.as_tensor(e_hi_b, dtype=torch.float64, device=rt.device),
                    "e_mid_t": e_mid_t,
                    "h1": h1,
                    "log_sigma_flat": log_sig_flat,
                    "sigma_flat_1e38": torch.exp(log_sig_flat),
                    "basis_c12": b_c12,
                }
            if (
                rate_shift_mode == "carried_ar40_spline"
                and theta_rate_ar40 is not None
                and getattr(rt, "rate_model", None) is not None
            ):
                from nutmeg.uq.external_ch_experiments import (
                    interpolate_ar40_spline_delta_to_grid,
                )

                k_ar = int(rt.rate_model.n_knots)
                th_ar_t = _as_torch_theta(theta_rate_ar40)
                if k_ar > 0 and th_ar_t is not None:
                    if th_ar_t.numel() != k_ar:
                        raise ValueError(f"nu-14_C12 carried theta_rate_ar40 length {int(th_ar_t.numel())} != rate_model.n_knots={k_ar}")
                    _, b_ar = interpolate_ar40_spline_delta_to_grid(
                        rt.rate_model, np.zeros(k_ar, dtype=np.float64), e_mid
                    )
                    d_th_ar = torch.as_tensor(b_ar, dtype=torch.float64, device=rt.device) @ th_ar_t
                    h1, ls_b, delta_b = _sigma_and_delta_from_single_h1(channel, extra_shift=d_th_ar)
                    log_sig_flat = torch.logsumexp(ls_b + torch.log(de_t.clamp_min(1e-30)), dim=0) - math.log(
                        max(de_sum, 1e-30)
                    )
                    return {
                        "mode": "ar40_partner_rate_head",
                        "log_sigma_b": ls_b,
                        "delta_b": delta_b,
                        "e_hi_grid_t": torch.as_tensor(e_hi_b, dtype=torch.float64, device=rt.device),
                        "e_mid_t": e_mid_t,
                        "h1": h1,
                        "log_sigma_flat": log_sig_flat,
                        "sigma_flat_1e38": torch.exp(log_sig_flat),
                        "basis_ar40": b_ar,
                    }

        if (
            channel == "nu14_p"
            and p_spline is not None
            and int(getattr(p_spline, "n_knots", 0)) > 0
            and theta_rate_p is not None
        ):
            th_p_t = _as_torch_theta(theta_rate_p)
            k_p_sp = int(p_spline.n_knots)
            if th_p_t is not None:
                if th_p_t.numel() != k_p_sp:
                    raise ValueError(f"nu14_p theta_rate_p length {int(th_p_t.numel())} != p_spline.n_knots={k_p_sp}")
                b_p = p_spline.eval_basis(e_mid)
                d_th_p = torch.as_tensor(b_p, dtype=torch.float64, device=rt.device) @ th_p_t
                h1, ls_b, delta_b = _sigma_and_delta_from_single_h1(channel, extra_shift=d_th_p)
                log_sig_flat = torch.logsumexp(ls_b + torch.log(de_t.clamp_min(1e-30)), dim=0) - math.log(
                    max(de_sum, 1e-30)
                )
                return {
                    "mode": "p_rate_head",
                    "log_sigma_b": ls_b,
                    "delta_b": delta_b,
                    "e_hi_grid_t": torch.as_tensor(e_hi_b, dtype=torch.float64, device=rt.device),
                    "e_mid_t": e_mid_t,
                    "h1": h1,
                    "log_sigma_flat": log_sig_flat,
                    "sigma_flat_1e38": torch.exp(log_sig_flat),
                    "basis_p": b_p,
                }

        # Fallback generic multi-channel partner using native C.rate_head + C.s_head
        h1, ls_b, delta_b = _sigma_and_delta_from_single_h1(channel, extra_shift=None)
        log_sig_flat = torch.logsumexp(ls_b + torch.log(de_t.clamp_min(1e-30)), dim=0) - math.log(max(de_sum, 1e-30))
        return {
            "mode": "generic_rate_head",
            "log_sigma_b": ls_b,
            "delta_b": delta_b,
            "e_hi_grid_t": torch.as_tensor(e_hi_b, dtype=torch.float64, device=rt.device),
            "e_mid_t": e_mid_t,
            "h1": h1,
            "log_sigma_flat": log_sig_flat,
            "sigma_flat_1e38": torch.exp(log_sig_flat),
        }

    def _eval_generic_channel_chunks(
        self,
        rt: Any,
        channel: str,
        geo_chunks: Sequence[Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]],
        z_t: Any,
        *,
        e_hi_grid_t: Any,
        delta_b: Any,
        log_z_norm: Any,
        want_z_scores: bool = False,
        d_delta_dz: Optional[np.ndarray] = None,
        g_lz_z: Optional[np.ndarray] = None,
        d_xi: int = 16,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """Evaluate exact log p_flat(x_i | ch, z') and optional per-event z' scores for any m2_multichan channel."""
        import torch

        from nutmeg.m2.fast_inference import (
            ensure_geo_chunk_on_device,
            exact_fp32_matmul_ctx,
            fast_score_channel_cached,
        )
        from nutmeg.m2.kinematics import (
            k_compile_policy,
            pack_k_encoded,
            set_lepton_chart,
        )

        tbl = rt.c.reactions[channel]
        zdim = int(rt.zdim)
        ndial = int(rt.ndial)
        lp_t_parts: List[Any] = []
        ok_t_parts: List[Any] = []
        g_ev_parts: List[Any] = []
        b_ix_parts: List[Any] = []
        n_b = int(delta_b.shape[0])
        is_direct_rh = (
            channel != "nu14_Ar40"
            and getattr(getattr(rt.c, "rate_head", None), "rate_mode", "s_head_residual")
            == "direct_log_sigma_over_e"
        )
        set_lepton_chart(rt.ucat, channel, rt.device)

        with exact_fp32_matmul_ctx(), k_compile_policy(rt.k, eager=True):
            for r_sub, phys, geo in geo_chunks:
                bsz = int(r_sub["W"].shape[0])
                rows_d, phys_d, geo_d = ensure_geo_chunk_on_device(r_sub, phys, geo, rt.device)
                rows_d["zp_world"] = torch.full((bsz,), -1, dtype=torch.long, device=rt.device)
                rows_d["zp_dial"] = torch.zeros((bsz, 1, ndial), dtype=torch.float32, device=rt.device)
                rows_d["zp_sfac"] = torch.ones((bsz,), dtype=torch.float64, device=rt.device)

                if want_z_scores:
                    z_ev = z_t.view(1, 1, zdim).expand(bsz, 1, zdim).clone().detach().requires_grad_(True)
                    rows_d["zp_free"] = z_ev
                    enc = pack_k_encoded(rt.context(channel, tbl, phys_d), rows_d, rt.zmap)
                    _, k_out = rt.k.nll(enc, geo_d, aux=0.0)
                    knll = k_out["nll59"] if "nll59" in k_out else -k_out["lp_split"].sum(1)
                    cnll, c_info = fast_score_channel_cached(
                        rt.c,
                        channel,
                        rows_d,
                        geo=geo,
                        geo_d=geo_d,
                        r_sub=r_sub,
                        device=rt.device,
                        include_s_loss=(not is_direct_rh),
                    )
                    ok = geo_d["row_ok"].bool() & torch.isfinite(knll) & torch.isfinite(cnll) & (~c_info["masked_truth"].bool())
                    e_ev = rows_d["initial_p4"][:, 0, 0].double().contiguous()
                    lp_raw = -(knll.double() + cnll.double())
                    if is_direct_rh:
                        lp_raw = lp_raw + torch.log(e_ev.clamp_min(1e-12))
                    g_ev_z = (
                        torch.autograd.grad(torch.where(ok, lp_raw, torch.zeros_like(lp_raw)).sum(), z_ev)[0]
                        .squeeze(1)
                        .detach()
                        .double()
                    )
                    b_ix = torch.searchsorted(e_hi_grid_t, e_ev, right=False).clamp(0, n_b - 1)
                    lp_full = torch.where(ok, lp_raw + delta_b[b_ix] - log_z_norm, torch.zeros_like(lp_raw))
                    g_ev_parts.append(g_ev_z)
                    b_ix_parts.append(b_ix)
                    lp_t_parts.append(lp_full.detach())
                    ok_t_parts.append(ok)
                else:
                    with torch.no_grad():
                        rows_d["zp_free"] = z_t.view(1, 1, zdim).expand(bsz, 1, zdim)
                        enc = pack_k_encoded(rt.context(channel, tbl, phys_d), rows_d, rt.zmap)
                        _, k_out = rt.k.nll(enc, geo_d, aux=0.0)
                        knll = k_out["nll59"] if "nll59" in k_out else -k_out["lp_split"].sum(1)
                        cnll, c_info = fast_score_channel_cached(
                            rt.c,
                            channel,
                            rows_d,
                            geo=geo,
                            geo_d=geo_d,
                            r_sub=r_sub,
                            device=rt.device,
                            include_s_loss=(not is_direct_rh),
                        )
                        ok = geo_d["row_ok"].bool() & torch.isfinite(knll) & torch.isfinite(cnll) & (~c_info["masked_truth"].bool())
                        e_ev = rows_d["initial_p4"][:, 0, 0].double().contiguous()
                        b_ix = torch.searchsorted(e_hi_grid_t, e_ev, right=False).clamp(0, n_b - 1)
                        lp_raw = -(knll.double() + cnll.double())
                        if is_direct_rh:
                            lp_raw = lp_raw + torch.log(e_ev.clamp_min(1e-12))
                        lp_full = torch.where(
                            ok, lp_raw + delta_b[b_ix] - log_z_norm, torch.zeros_like(knll.double())
                        )
                        lp_t_parts.append(lp_full.detach())
                        ok_t_parts.append(ok)

        lp_all = torch.cat(lp_t_parts, dim=0).cpu().numpy()
        ok_all = torch.cat(ok_t_parts, dim=0).cpu().numpy()
        if not want_z_scores:
            return lp_all, ok_all, None

        g_ev_all = torch.cat(g_ev_parts, dim=0).cpu().numpy()
        b_ix_all = torch.cat(b_ix_parts, dim=0).cpu().numpy()
        gz = g_ev_all.copy()
        if d_delta_dz is not None:
            gz = gz + d_delta_dz[b_ix_all]
        if g_lz_z is not None:
            gz = gz - g_lz_z[None, :]
        gz[~ok_all] = 0.0
        sc_full = np.zeros((int(ok_all.size), int(d_xi)), dtype=np.float64)
        sc_full[:, :zdim] = gz
        return lp_all, ok_all, sc_full

    def refresh_outer_pools(
        self,
        rt: Any,
        z_cur: np.ndarray,
        *,
        theta_rate_ar40: Optional[np.ndarray] = None,
        theta_rate_c12: Optional[np.ndarray] = None,
        c12_spline: Any = None,
        theta_rate_p: Optional[np.ndarray] = None,
        p_spline: Any = None,
        rate_shift_mode: str = "per_nucleus_spline",
        rate_cfg: Any = None,
        exp_pools: Optional[Mapping[str, Dict[str, Any]]] = None,
        seed: int = 20261206,
        sample_chunk: int = 32768,
        score_chunk: int = 2048,
    ) -> List[str]:
        """Refresh outer-round unweighted theory pools & fresh outer-anchor ``Sigma_Born`` per channel."""
        if not self.enabled or self.adapter is None:
            return []
        import torch
        from scripts.explore_zprime_physics_step2 import sample_channel_events

        self._round_state.clear()
        self.adapter.pools.clear()
        self.adapter.al_state.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if self.flux_mode == "exp" and exp_pools:
            for ch, ep in exp_pools.items():
                self.adapter.register_outer_pool(
                    ch,
                    ep["kin"],
                    ep["flux"],
                    ep["logq"],
                    ep["ok0"],
                    float(ep["sigma_tot_anchor"]),
                    min_cell_events=self.min_cell_events,
                )
                self._round_state[ch] = dict(ep, source="exp")
            return sorted(self._round_state.keys())

        allow_high_e = bool(
            self.allow_high_e_beyond_9_gev and getattr(rt, "allow_high_e_beyond_9_gev", True)
        )
        e_rt_lo = float(getattr(rt, "e_lo", getattr(rt, "e_lo_support", 0.11)))
        e_rt_hi_raw = float(
            getattr(rt, "e_hi", getattr(rt, "e_hi_support", 50.0 if allow_high_e else ENERGY_SUPPORT_HARD_MAX_GEV))
        )
        e_rt_hi = e_rt_hi_raw if allow_high_e else min(e_rt_hi_raw, ENERGY_SUPPORT_HARD_MAX_GEV)
        lo_eff = max(self.e_lo, e_rt_lo)
        hi_eff = min(self.e_hi, e_rt_hi)
        if hi_eff <= lo_eff + 0.25:
            lo_eff, hi_eff = e_rt_lo, min(e_rt_hi, 6.0)

        if hi_eff > 9.5 and lo_eff < 6.0 - 1e-6:
            edges_lo = np.linspace(lo_eff, 6.0, 80 + 1, dtype=np.float64)
            edges_hi = np.geomspace(6.0, hi_eff, 37 + 1, dtype=np.float64)
            edges_flat = np.concatenate([edges_lo[:-1], edges_hi])
        else:
            edges_flat = np.linspace(lo_eff, hi_eff, 117 + 1, dtype=np.float64)
        e_lo_flat = edges_flat[:-1]
        e_hi_flat = edges_flat[1:]
        z_t = torch.as_tensor(z_cur, dtype=torch.float32, device=rt.device)

        m_wrap = {
            "c": rt.c,
            "k": rt.k,
            "context": rt.context,
            "zmap": rt.zmap,
            "k_trainer": rt.k_trainer,
            "ucat": rt.ucat,
            "e_lo": e_rt_lo,
            "e_hi": e_rt_hi,
            "kmag_fn": rt.kmag_fn,
            "scalar_fn": rt.scalar_fn,
        }
        has_rate_head = getattr(rt.c, "rate_head", None) is not None

        for ci, ch in enumerate(self.requested_channels):
            if ch not in getattr(rt.c, "reactions", {}):
                continue
            if ch != "nu14_Ar40" and not (ch == "nu14_C12" and hasattr(rt, "c12_energy_log_probs_and_sigma")) and not has_rate_head:
                continue
            tmpl = self._load_template_row(ch, rt)
            if tmpl is None:
                continue

            with torch.no_grad():
                r_info = self._channel_flat_rate_info_torch(
                    rt,
                    ch,
                    z_t,
                    e_lo_b=e_lo_flat,
                    e_hi_b=e_hi_flat,
                    theta_rate_ar40=theta_rate_ar40,
                    theta_rate_c12=theta_rate_c12,
                    c12_spline=c12_spline,
                    theta_rate_p=theta_rate_p,
                    p_spline=p_spline,
                    rate_shift_mode=rate_shift_mode,
                )

            if r_info["mode"] == "ar40_bnb_grid":
                in_b = r_info["in_band"]
                lo_b = np.asarray(rt.bnb_e_lo, dtype=np.float64)[in_b]
                hi_b = np.asarray(rt.bnb_e_hi, dtype=np.float64)[in_b]
            elif r_info["mode"] == "c12_runtime":
                lo_b = np.asarray(r_info["flux_ext"].e_lo, dtype=np.float64)
                hi_b = np.asarray(r_info["flux_ext"].e_hi, dtype=np.float64)
            else:
                lo_b, hi_b = e_lo_flat, e_hi_flat

            de_b = hi_b - lo_b
            sig_b = np.exp(np.clip(r_info["log_sigma_b"].detach().cpu().numpy(), -20.0, 20.0))
            w_b = de_b * sig_b
            rng = np.random.default_rng(int(seed) + 4001 * (ci + 1))
            n_pool_ev = int(self.pool_events)
            e_mid_b = 0.5 * (lo_b + hi_b)
            lo_mask = e_mid_b < 6.0
            hi_mask = ~lo_mask
            w0_strat: Optional[np.ndarray] = None
            log_p_over_q: Optional[np.ndarray] = None
            if hi_eff > 9.5 and bool(np.any(lo_mask)) and bool(np.any(hi_mask)):
                n_lo_ev = n_pool_ev // 2
                n_hi_ev = n_pool_ev - n_lo_ev
                w_tot = max(float(np.sum(w_b)), 1e-300)
                w_lo_sum = max(float(np.sum(w_b[lo_mask])), 1e-300)
                w_hi_sum = max(float(np.sum(w_b[hi_mask])), 1e-300)
                idx_lo = np.flatnonzero(lo_mask)
                idx_hi = np.flatnonzero(hi_mask)
                bi_lo = rng.choice(idx_lo, size=n_lo_ev, p=w_b[lo_mask] / w_lo_sum)
                bi_hi = rng.choice(idx_hi, size=n_hi_ev, p=w_b[hi_mask] / w_hi_sum)
                bi_all = np.concatenate([bi_lo, bi_hi])
                r_lo = (w_lo_sum / w_tot) / (float(n_lo_ev) / float(n_pool_ev))
                r_hi = (w_hi_sum / w_tot) / (float(n_hi_ev) / float(n_pool_ev))
                r_all = np.concatenate([np.full(n_lo_ev, r_lo), np.full(n_hi_ev, r_hi)])
                perm = rng.permutation(n_pool_ev)
                bi_draw = bi_all[perm]
                w0_strat = r_all[perm]
                log_p_over_q = np.log(np.maximum(w0_strat, 1e-300))
            else:
                probs = w_b / max(float(np.sum(w_b)), 1e-300)
                bi_draw = rng.choice(len(lo_b), size=n_pool_ev, p=probs)
            e_draws = np.clip(
                lo_b[bi_draw] + rng.uniform(0.0, 1.0, size=n_pool_ev) * de_b[bi_draw],
                e_rt_lo + 1e-5,
                e_rt_hi - 1e-5,
            )

            smp = sample_channel_events(
                m_wrap,
                ch,
                tmpl,
                e_draws,
                z_cur,
                rt.device,
                seed=int(seed) + 4001 * (ci + 1),
                chunk=int(sample_chunk),
                keep_scoring_rows=True,
            )
            e_val = smp["initial_p4"][:, 0, 0]
            kin = extract_multichan_kinematics(smp["pdg"], smp["p4_lab"], smp["slot_mask"], e_val, ch)
            flux_ch = FluxSpec.flat(
                float(lo_b[0]),
                float(hi_b[-1]),
                name=f"broadband_flat_{ch}",
                allow_high_e=allow_high_e,
            )
            if hasattr(rt, "build_pool_geometry_chunks_channel"):
                geo_ch = rt.build_pool_geometry_chunks_channel(ch, smp["scoring_rows"], chunk=int(score_chunk))
            elif hasattr(rt, "build_pool_geometry_chunks") and "channel" in inspect.signature(rt.build_pool_geometry_chunks).parameters:
                geo_ch = rt.build_pool_geometry_chunks(ch, smp["scoring_rows"], chunk=int(score_chunk))
            elif ch == "nu14_Ar40" and hasattr(rt, "build_pool_geometry_chunks"):
                geo_ch = rt.build_pool_geometry_chunks(smp["scoring_rows"], chunk=int(score_chunk))
            else:
                geo_ch = self._build_generic_geo_chunks(rt, ch, smp["scoring_rows"], chunk=int(score_chunk))

            sig_anchor = float(r_info["sigma_flat_1e38"].item())
            lp0, ok0, _ = self._eval_generic_channel_chunks(
                rt,
                ch,
                geo_ch,
                z_t,
                e_hi_grid_t=r_info["e_hi_grid_t"],
                delta_b=r_info["delta_b"].detach(),
                log_z_norm=r_info["log_sigma_flat"].detach(),
                want_z_scores=False,
            )
            if log_p_over_q is not None:
                if "kept_indices" in smp:
                    kept = np.asarray(smp["kept_indices"], dtype=np.int64)
                    if kept.ndim != 1 or len(kept) != len(lp0):
                        raise ValueError(
                            f"Stratified broadband kept_indices shape mismatch ({kept.shape} vs {len(lp0)})"
                        )
                    w0_strat = w0_strat[kept]
                    log_p_over_q = log_p_over_q[kept]
                elif len(lp0) != len(log_p_over_q):
                    raise ValueError(
                        f"Stratified broadband pool size mismatch ({len(lp0)} vs {len(log_p_over_q)}) without smp['kept_indices']"
                    )
            logq_anchor = (lp0 - log_p_over_q) if log_p_over_q is not None else lp0
            self.adapter.register_outer_pool(
                ch,
                kin,
                flux_ch,
                logq_anchor,
                ok0,
                sig_anchor,
                min_cell_events=self.min_cell_events,
                w0_prior=w0_strat,
            )
            self._round_state[ch] = {
                "source": "broadband",
                "mode": r_info["mode"],
                "geo": geo_ch,
                "flux": flux_ch,
                "e_lo_b": lo_b,
                "e_hi_b": hi_b,
                "logq": logq_anchor,
                "ok0": ok0,
                "sigma_tot_anchor": sig_anchor,
            }
        return sorted(self._round_state.keys())

    @staticmethod
    def _build_generic_geo_chunks(
        rt: Any,
        channel: str,
        rows_dict: Mapping[str, Any],
        *,
        chunk: int = 2048,
        max_score_slots: int = 131_072,
    ) -> List[Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]]:
        import bld63
        import torch

        from nutmeg.m2.fast_inference import (
            DEFAULT_GEO_VRAM_RESERVE_GIB,
            maybe_move_geo_chunk_to_device,
        )
        from nutmeg.m2.kinematics import k_geometry_multichan, set_lepton_chart

        n_tot = int(rows_dict["W"].shape[0])
        proxy_tbl = rt.ucat["proxy_class"].long()
        chunks: List[Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]] = []
        slot_counts = rows_dict["slot_mask"].sum(1).long()
        move_gpu = bool(getattr(rt, "geo_on_gpu", True)) and str(getattr(rt, "device", "cpu")).startswith("cuda")
        reserve_gib = float(getattr(rt, "geo_vram_reserve_gib", DEFAULT_GEO_VRAM_RESERVE_GIB))
        off = 0
        while off < n_tot:
            hi = min(off + int(chunk), n_tot)
            if int(max_score_slots) > 0 and hi - off > 1:
                m_sub = int(slot_counts[off:hi].max().item())
                if (hi - off) * m_sub > int(max_score_slots):
                    hi = max(off + 1, off + int(max_score_slots) // max(m_sub, 1))
                    # Re-check exact max over shrunk slice so (hi-off)*m_exact <= max_score_slots holds
                    m_sub = int(slot_counts[off:hi].max().item())
                    if (hi - off) * m_sub > int(max_score_slots):
                        hi = max(off + 1, off + int(max_score_slots) // max(m_sub, 1))
            r_sub = {k: v[off:hi] for k, v in rows_dict.items()}
            off = hi
            b = int(r_sub["W"].shape[0])
            if "c63_perm" in r_sub and "p_c63" in r_sub:
                mb = int(r_sub["slot_mask"].sum(1).max())
                set_lepton_chart(rt.ucat, channel, "cpu")
                physical = r_sub["classes"][:, :mb].long()
                perm = r_sub["c63_perm"][:, :mb].long().clamp(0, mb - 1)
                pr = {
                    k: (v[:, :mb] if (k in bld63.SLOT_KEYS and v.ndim >= 2 and v.shape[1] >= mb) else v)
                    for k, v in r_sub.items()
                    if k not in ("p_c63", "c63_perm")
                }
                pr["classes"] = proxy_tbl[physical].to(r_sub["classes"].dtype)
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
                geo = rt.k_trainer.GF.geometry(
                    pr,
                    mb,
                    rt.k_trainer.C.rule_of("O65B"),
                    rt.k_trainer.C.switch_of("O65B"),
                )
                phys = dict(pr, classes=physical.gather(1, perm).to(r_sub["classes"].dtype))
            else:
                proxy_r = dict(r_sub)
                proxy_r["classes"] = proxy_tbl[r_sub["classes"].long()].to(r_sub["classes"].dtype)
                proxy_r["g61_top"] = torch.zeros((b, 1), dtype=torch.int64)
                proxy_r["g61_sub"] = torch.zeros((b, 1), dtype=torch.int64)
                phys, geo = k_geometry_multichan(
                    rt.k_trainer, rt.ucat, channel, r_sub, 0, parsed_proxy=proxy_r
                )
            chunk_item = (r_sub, phys, geo)
            if move_gpu:
                chunk_item, moved = maybe_move_geo_chunk_to_device(
                    r_sub, phys, geo, rt.device, reserve_gib=reserve_gib
                )
                if not moved:
                    move_gpu = False
            chunks.append(chunk_item)
        return chunks

    def _eval_all_channels(
        self,
        rt: Any,
        z_cur: np.ndarray,
        *,
        theta_rate_ar40: Optional[np.ndarray] = None,
        theta_rate_c12: Optional[np.ndarray] = None,
        c12_spline: Any = None,
        theta_rate_p: Optional[np.ndarray] = None,
        p_spline: Any = None,
        rate_shift_mode: str = "per_nucleus_spline",
        rate_cfg: Any = None,
        want_scores: bool = False,
        d_xi: int = 16,
    ) -> Dict[str, Any]:
        from nutmeg.m2.fast_inference import exact_fp32_matmul_ctx

        with exact_fp32_matmul_ctx():
            return self._eval_all_channels_impl(
                rt,
                z_cur,
                theta_rate_ar40=theta_rate_ar40,
                theta_rate_c12=theta_rate_c12,
                c12_spline=c12_spline,
                theta_rate_p=theta_rate_p,
                p_spline=p_spline,
                rate_shift_mode=rate_shift_mode,
                rate_cfg=rate_cfg,
                want_scores=want_scores,
                d_xi=d_xi,
            )

    def _eval_all_channels_impl(
        self,
        rt: Any,
        z_cur: np.ndarray,
        *,
        theta_rate_ar40: Optional[np.ndarray] = None,
        theta_rate_c12: Optional[np.ndarray] = None,
        c12_spline: Any = None,
        theta_rate_p: Optional[np.ndarray] = None,
        p_spline: Any = None,
        rate_shift_mode: str = "per_nucleus_spline",
        rate_cfg: Any = None,
        want_scores: bool = False,
        d_xi: int = 16,
    ) -> Dict[str, Any]:
        import torch

        zdim = int(rt.zdim)
        z_t = torch.as_tensor(z_cur, dtype=torch.float32, device=rt.device)
        logp_by_ch: Dict[str, np.ndarray] = {}
        ok_by_ch: Dict[str, np.ndarray] = {}
        sig_by_ch: Dict[str, float] = {}
        scores_by_ch: Dict[str, np.ndarray] = {}
        dls_by_ch: Dict[str, np.ndarray] = {}

        for ch, st in self._round_state.items():
            if not want_scores:
                with torch.no_grad():
                    r_info = self._channel_flat_rate_info_torch(
                        rt,
                        ch,
                        z_t,
                        e_lo_b=st["e_lo_b"],
                        e_hi_b=st["e_hi_b"],
                        theta_rate_ar40=theta_rate_ar40,
                        theta_rate_c12=theta_rate_c12,
                        c12_spline=c12_spline,
                        theta_rate_p=theta_rate_p,
                        p_spline=p_spline,
                        rate_shift_mode=rate_shift_mode,
                    )
                lp, ok, _ = self._eval_generic_channel_chunks(
                    rt,
                    ch,
                    st["geo"],
                    z_t,
                    e_hi_grid_t=r_info["e_hi_grid_t"],
                    delta_b=r_info["delta_b"].detach(),
                    log_z_norm=r_info["log_sigma_flat"].detach(),
                    want_z_scores=False,
                )
                logp_by_ch[ch] = lp
                ok_by_ch[ch] = ok & st["ok0"]
                sig_by_ch[ch] = float(r_info["sigma_flat_1e38"].item())
                continue

            # Exact autograd scores wrt xi = [z', theta_rate_ar40 (, theta_rate_c12)]
            z_g = z_t.clone().detach().requires_grad_(True)
            th_ar_g = (
                torch.as_tensor(theta_rate_ar40, dtype=torch.float64, device=rt.device).clone().detach().requires_grad_(True)
                if (theta_rate_ar40 is not None and len(theta_rate_ar40) > 0)
                else None
            )
            th_c12_g = (
                torch.as_tensor(theta_rate_c12, dtype=torch.float64, device=rt.device).clone().detach().requires_grad_(True)
                if (theta_rate_c12 is not None and len(theta_rate_c12) > 0)
                else None
            )
            th_p_g = (
                torch.as_tensor(theta_rate_p, dtype=torch.float64, device=rt.device).clone().detach().requires_grad_(True)
                if (theta_rate_p is not None and len(theta_rate_p) > 0)
                else None
            )
            r_info = self._channel_flat_rate_info_torch(
                rt,
                ch,
                z_g,
                e_lo_b=st["e_lo_b"],
                e_hi_b=st["e_hi_b"],
                theta_rate_ar40=th_ar_g,
                theta_rate_c12=th_c12_g,
                c12_spline=c12_spline,
                theta_rate_p=th_p_g,
                p_spline=p_spline,
                rate_shift_mode=rate_shift_mode,
            )
            sig_by_ch[ch] = float(r_info["sigma_flat_1e38"].item())
            ls_flat = r_info["log_sigma_flat"]
            req_vars = (
                [z_g]
                + ([th_ar_g] if th_ar_g is not None else [])
                + ([th_c12_g] if th_c12_g is not None else [])
                + ([th_p_g] if th_p_g is not None else [])
            )
            grads_flat = torch.autograd.grad(ls_flat, req_vars, retain_graph=True, allow_unused=True)
            g_ls_z = (
                np.zeros(zdim, dtype=np.float64)
                if grads_flat[0] is None
                else grads_flat[0].detach().cpu().double().numpy().reshape(zdim)
            )
            dls_xi = np.zeros(int(d_xi), dtype=np.float64)
            dls_xi[:zdim] = g_ls_z
            idx_v = 1
            g_ls_ar = None
            g_ls_c12 = None
            g_ls_p = None
            if th_ar_g is not None:
                g_ls_ar = (
                    np.zeros(len(theta_rate_ar40), dtype=np.float64)
                    if grads_flat[idx_v] is None
                    else grads_flat[idx_v].detach().cpu().double().numpy().reshape(-1)
                )
                idx_v += 1
                if rate_cfg is not None:
                    dls_xi[rate_cfg.slice_ar40] = g_ls_ar
                elif d_xi >= zdim + len(g_ls_ar):
                    dls_xi[zdim : zdim + len(g_ls_ar)] = g_ls_ar
            if th_c12_g is not None:
                g_ls_c12 = (
                    np.zeros(len(theta_rate_c12), dtype=np.float64)
                    if grads_flat[idx_v] is None
                    else grads_flat[idx_v].detach().cpu().double().numpy().reshape(-1)
                )
                idx_v += 1
                if rate_cfg is not None:
                    dls_xi[rate_cfg.slice_c12] = g_ls_c12
            if th_p_g is not None:
                g_ls_p = (
                    np.zeros(len(theta_rate_p), dtype=np.float64)
                    if grads_flat[idx_v] is None
                    else grads_flat[idx_v].detach().cpu().double().numpy().reshape(-1)
                )
                idx_v += 1
                if rate_cfg is not None and getattr(rate_cfg, "k_p", 0) > 0:
                    dls_xi[rate_cfg.slice_p] = g_ls_p
            dls_by_ch[ch] = dls_xi

            # Per-bin d(delta_b)/dz (and d/dtheta_rate for Ar40 / C12)
            delta_b = r_info["delta_b"]
            n_b = int(delta_b.shape[0])
            d_delta_dz = np.zeros((n_b, zdim), dtype=np.float64)
            if r_info["mode"] == "ar40_bnb_grid" and getattr(rt, "rate_model", None) is not None:
                z_wh = rt.w_wh @ (np.asarray(z_cur, dtype=np.float64) - rt.z_mean_wh)
                th_ar_eval = (
                    np.zeros(int(rt.rate_model.n_knots), dtype=np.float64)
                    if theta_rate_ar40 is None
                    else np.asarray(theta_rate_ar40, dtype=np.float64)
                )
                off_d = rt.rate_model.eval_offset_and_grads(z_wh, th_ar_eval)
                d_delta_dz = np.asarray(off_d["d_delta_dz_white"], dtype=np.float64) @ rt.w_wh
                d_delta_dth_ar = np.asarray(off_d["d_delta_dtheta_rate"], dtype=np.float64)
            else:
                d_delta_dth_ar = None
                rh = getattr(rt.c, "rate_head", None)
                h1_g = r_info.get("h1")
                e_mid_g_t = r_info.get("e_mid_t")
                if (
                    delta_b.requires_grad
                    and rh is not None
                    and hasattr(rh, "eval_b_perp")
                    and hasattr(rh, "rate_knots")
                    and h1_g is not None
                    and e_mid_g_t is not None
                ):
                    delta_i_g, theta_sh_g = rh(h1_g)
                    rh_raw = torch.cat([delta_i_g.unsqueeze(-1), theta_sh_g], dim=-1).double()[0]
                    k_rh = int(rh_raw.numel())
                    d_rh_raw_dz = np.zeros((k_rh, zdim), dtype=np.float64)
                    for j_rh in range(k_rh):
                        gj_rh = torch.autograd.grad(
                            rh_raw[j_rh], z_g, retain_graph=(j_rh + 1 < k_rh), allow_unused=True
                        )[0]
                        if gj_rh is not None:
                            d_rh_raw_dz[j_rh, :] = gj_rh.detach().cpu().double().numpy().reshape(zdim)
                    b_perp_np = rh.eval_b_perp(e_mid_g_t).detach().cpu().double().numpy()
                    b_full_rh = np.concatenate([np.ones((n_b, 1), dtype=np.float64), b_perp_np], axis=1)
                    d_delta_dz = b_full_rh @ d_rh_raw_dz
                elif delta_b.requires_grad:
                    for bi_i in range(n_b):
                        gb_i = torch.autograd.grad(delta_b[bi_i], z_g, retain_graph=(bi_i + 1 < n_b), allow_unused=True)[0]
                        if gb_i is not None:
                            d_delta_dz[bi_i] = gb_i.detach().cpu().double().numpy().reshape(zdim)

            lp, ok, sc_z = self._eval_generic_channel_chunks(
                rt,
                ch,
                st["geo"],
                z_t,
                e_hi_grid_t=r_info["e_hi_grid_t"],
                delta_b=delta_b.detach(),
                log_z_norm=ls_flat.detach(),
                want_z_scores=True,
                d_delta_dz=d_delta_dz,
                g_lz_z=g_ls_z,
                d_xi=int(d_xi),
            )
            assert sc_z is not None
            # Add theta_rate_ar40 / theta_rate_c12 score columns using exact piecewise bin basis
            def _bin_indices_all() -> np.ndarray:
                e_all = np.concatenate(
                    [r_sub["initial_p4"][:, 0, 0].detach().cpu().double().numpy() for r_sub, _, _ in st["geo"]],
                    axis=0,
                )
                e_hi_np = r_info["e_hi_grid_t"].detach().cpu().numpy()
                return np.clip(np.searchsorted(e_hi_np, e_all, side="left"), 0, n_b - 1)

            def _assign_rate_scores(basis_bins: Optional[np.ndarray], g_ls: Optional[np.ndarray], sl: Optional[slice], z_off: int) -> None:
                if basis_bins is None or g_ls is None or len(g_ls) == 0:
                    return
                g_th = np.asarray(basis_bins, dtype=np.float64)[_bin_indices_all()] - g_ls[None, :]
                g_th[~ok] = 0.0
                if rate_cfg is not None and sl is not None:
                    sc_z[:, sl] = g_th
                elif sl == (None if rate_cfg is None else rate_cfg.slice_ar40) or rate_cfg is None:
                    sc_z[:, z_off : z_off + len(g_ls)] = g_th

            mode_ch = r_info["mode"]
            if mode_ch == "ar40_bnb_grid" and d_delta_dth_ar is not None:
                _assign_rate_scores(d_delta_dth_ar, g_ls_ar, None if rate_cfg is None else rate_cfg.slice_ar40, zdim)
            elif mode_ch == "c12_runtime":
                if rate_shift_mode == "per_nucleus_spline":
                    _assign_rate_scores(r_info.get("basis_c12"), g_ls_c12, None if rate_cfg is None else rate_cfg.slice_c12, zdim)
                elif rate_shift_mode == "carried_ar40_spline":
                    _assign_rate_scores(r_info.get("basis_carried_ar40"), g_ls_ar, None if rate_cfg is None else rate_cfg.slice_ar40, zdim)
            elif mode_ch == "ar40_partner_rate_head":
                _assign_rate_scores(r_info.get("basis_ar40"), g_ls_ar, None if rate_cfg is None else rate_cfg.slice_ar40, zdim)
            elif mode_ch == "c12_partner_rate_head":
                _assign_rate_scores(r_info.get("basis_c12"), g_ls_c12, None if rate_cfg is None else rate_cfg.slice_c12, zdim)
            elif mode_ch == "p_rate_head":
                _assign_rate_scores(
                    r_info.get("basis_p"),
                    g_ls_p,
                    None if (rate_cfg is None or getattr(rate_cfg, "k_p", 0) <= 0) else rate_cfg.slice_p,
                    zdim,
                )

            logp_by_ch[ch] = lp
            ok_by_ch[ch] = ok & st["ok0"]
            scores_by_ch[ch] = sc_z

        return {
            "logp_by_ch": logp_by_ch,
            "ok_by_ch": ok_by_ch,
            "sigma_tot_by_ch": sig_by_ch,
            "scores_by_ch": scores_by_ch,
            "d_log_sigma_by_ch": dls_by_ch,
        }

    def eval_xi_gn_terms(
        self,
        rt: Any,
        z_cur: np.ndarray,
        *,
        theta_rate_ar40: Optional[np.ndarray] = None,
        theta_rate_c12: Optional[np.ndarray] = None,
        c12_spline: Any = None,
        theta_rate_p: Optional[np.ndarray] = None,
        p_spline: Any = None,
        rate_shift_mode: str = "per_nucleus_spline",
        rate_cfg: Any = None,
        d_xi: int = 16,
    ) -> Dict[str, Any]:
        """Return ``{penalty_total, g_th_xi, H_th_xi, diagnostics}`` for Stage-2 / Block-A GN."""
        if (not self.enabled) or (self.adapter is None) or (not self._round_state):
            return {"penalty_total": 0.0, "g_th_xi": None, "H_th_xi": None, "diagnostics": {}}
        ev = self._eval_all_channels(
            rt,
            z_cur,
            theta_rate_ar40=theta_rate_ar40,
            theta_rate_c12=theta_rate_c12,
            c12_spline=c12_spline,
            theta_rate_p=theta_rate_p,
            p_spline=p_spline,
            rate_shift_mode=rate_shift_mode,
            rate_cfg=rate_cfg,
            want_scores=True,
            d_xi=int(d_xi),
        )
        res = self.adapter.eval_xi_gn_terms(
            ev["logp_by_ch"],
            ev["ok_by_ch"],
            ev["scores_by_ch"],
            ev["sigma_tot_by_ch"],
            ev["d_log_sigma_by_ch"],
        )
        self.last_diagnostics = res["diagnostics"]
        return res

    def eval_penalty_only(
        self,
        rt: Any,
        z_cur: np.ndarray,
        *,
        theta_rate_ar40: Optional[np.ndarray] = None,
        theta_rate_c12: Optional[np.ndarray] = None,
        c12_spline: Any = None,
        theta_rate_p: Optional[np.ndarray] = None,
        p_spline: Any = None,
        rate_shift_mode: str = "per_nucleus_spline",
        rate_cfg: Any = None,
    ) -> Dict[str, Any]:
        """Fast no-grad theory penalty + min-ESS evaluation for backtracking line search."""
        if (not self.enabled) or (self.adapter is None) or (not self._round_state):
            return {"penalty_total": 0.0, "min_ess_frac": 1.0, "diagnostics": {}}
        ev = self._eval_all_channels(
            rt,
            z_cur,
            theta_rate_ar40=theta_rate_ar40,
            theta_rate_c12=theta_rate_c12,
            c12_spline=c12_spline,
            theta_rate_p=theta_rate_p,
            p_spline=p_spline,
            rate_shift_mode=rate_shift_mode,
            rate_cfg=rate_cfg,
            want_scores=False,
        )
        res = self.adapter.evaluate_penalty_and_event_weights(
            ev["logp_by_ch"],
            ev["ok_by_ch"],
            ev["sigma_tot_by_ch"],
            want_grad=False,
        )
        ch_ess = [float(d.get("ess_frac", 1.0)) for d in res["diagnostics"].get("channels", {}).values()]
        return {
            "penalty_total": float(res["penalty_total"]),
            "min_ess_frac": min(ch_ess) if ch_ess else 1.0,
            "diagnostics": res["diagnostics"],
        }

    def backward_neural(
        self,
        rt: Any,
        neural_params: Sequence[Any],
        z_cur: np.ndarray,
        *,
        theta_rate_ar40: Optional[np.ndarray] = None,
        theta_rate_c12: Optional[np.ndarray] = None,
        c12_spline: Any = None,
        theta_rate_p: Optional[np.ndarray] = None,
        p_spline: Any = None,
        rate_shift_mode: str = "per_nucleus_spline",
        rate_cfg: Any = None,
        k_params_subset: Optional[Sequence[Any]] = None,
    ) -> Dict[str, Any]:
        """Accumulate exact zero-sum soft-theory neural gradients onto ``neural_params`` (Stage-3 Block B)."""
        if (not self.enabled) or (self.adapter is None) or (not self._round_state):
            return {"penalty_total": 0.0, "diagnostics": {}}
        import torch

        from nutmeg.m2.fast_inference import (
            ensure_geo_chunk_on_device,
            exact_fp32_matmul_ctx,
            fast_score_channel_cached,
        )
        from nutmeg.m2.kinematics import (
            k_compile_policy,
            pack_k_encoded,
            set_lepton_chart,
        )

        ev = self._eval_all_channels(
            rt,
            z_cur,
            theta_rate_ar40=theta_rate_ar40,
            theta_rate_c12=theta_rate_c12,
            c12_spline=c12_spline,
            theta_rate_p=theta_rate_p,
            p_spline=p_spline,
            rate_shift_mode=rate_shift_mode,
            rate_cfg=rate_cfg,
            want_scores=False,
        )
        res = self.adapter.evaluate_penalty_and_event_weights(
            ev["logp_by_ch"],
            ev["ok_by_ch"],
            ev["sigma_tot_by_ch"],
            want_grad=True,
        )
        self.last_diagnostics = res["diagnostics"]
        if not res["neural_backprop_modules"]:
            return {"penalty_total": float(res["penalty_total"]), "diagnostics": res["diagnostics"]}

        z_t = torch.as_tensor(z_cur, dtype=torch.float32, device=rt.device)
        zdim = int(rt.zdim)
        ndial = int(rt.ndial)
        rh = getattr(rt.c, "rate_head", None)
        can_hoist_rh = (rh is not None) and hasattr(rh, "eval_b_perp") and hasattr(rh, "n_shape")
        # Guarantee rt.c.rate_head never receives theory gradients even if caller passed it in neural_params
        rh_params = list(rh.parameters()) if (rh is not None and hasattr(rh, "parameters")) else []
        rh_was_req = [bool(p.requires_grad) for p in rh_params]
        for p_ in rh_params:
            if p_.requires_grad:
                p_.requires_grad_(False)
        block_k = ("kinematics" not in res["neural_backprop_modules"]) and (k_params_subset is not None)
        k_was_req = [bool(p.requires_grad) for p in (k_params_subset or ())]
        if block_k:
            for p_ in k_params_subset or ():
                p_.requires_grad_(False)
        try:
            with exact_fp32_matmul_ctx(), k_compile_policy(rt.k, eager=True):
                for ch, st in self._round_state.items():
                    c_lsig = float(res["c_log_sigma_by_ch"].get(ch, 0.0))
                    if abs(c_lsig) > 0.0:
                        r_live = self._channel_flat_rate_info_torch(
                            rt,
                            ch,
                            z_t,
                            e_lo_b=st["e_lo_b"],
                            e_hi_b=st["e_hi_b"],
                            theta_rate_ar40=theta_rate_ar40,
                            theta_rate_c12=theta_rate_c12,
                            c12_spline=c12_spline,
                            theta_rate_p=theta_rate_p,
                            p_spline=p_spline,
                            rate_shift_mode=rate_shift_mode,
                        )
                        if r_live["log_sigma_flat"].requires_grad:
                            (c_lsig * r_live["log_sigma_flat"]).backward()

                    c_ev = res["c_events_neural_by_ch"].get(ch)
                    if c_ev is None or float(np.max(np.abs(c_ev))) == 0.0:
                        continue
                    tbl = rt.c.reactions[ch]
                    set_lepton_chart(rt.ucat, ch, rt.device)
                    need_rh_ev = ch != "nu14_Ar40" and rh is not None
                    if need_rh_ev:
                        e_lo_arr = np.asarray(
                            st["e_lo_b"] if "e_lo_b" in st else st["flux"].e_lo,
                            dtype=np.float64,
                        )
                        e_hi_arr = np.asarray(
                            st["e_hi_b"] if "e_hi_b" in st else st["flux"].e_hi,
                            dtype=np.float64,
                        )
                        e_hi_grid_t = torch.as_tensor(e_hi_arr, dtype=torch.float64, device=rt.device)
                        e_mid_b_t = torch.as_tensor(0.5 * (e_lo_arr + e_hi_arr), dtype=torch.float64, device=rt.device)
                        n_b_rh = int(e_mid_b_t.numel())
                        w_bin_rh = torch.zeros((n_b_rh,), dtype=torch.float64, device=rt.device)
                    off_ev = 0
                    for r_sub, phys, geo in st["geo"]:
                        bsz = int(r_sub["W"].shape[0])
                        c_slice = c_ev[off_ev : off_ev + bsz]
                        off_ev += bsz
                        if not np.any(c_slice != 0.0):
                            continue
                        c_ck = torch.as_tensor(c_slice, dtype=torch.float64, device=rt.device)
                        rows_d, phys_d, geo_d = ensure_geo_chunk_on_device(r_sub, phys, geo, rt.device)
                        rows_d["zp_world"] = torch.full((bsz,), -1, dtype=torch.long, device=rt.device)
                        rows_d["zp_dial"] = torch.zeros((bsz, 1, ndial), dtype=torch.float32, device=rt.device)
                        rows_d["zp_free"] = z_t.view(1, 1, zdim).expand(bsz, 1, zdim)
                        rows_d["zp_sfac"] = torch.ones((bsz,), dtype=torch.float64, device=rt.device)
                        enc = pack_k_encoded(rt.context(ch, tbl, phys_d), rows_d, rt.zmap)
                        _, k_out = rt.k.nll(enc, geo_d, aux=0.0)
                        knll = k_out["nll59"] if "nll59" in k_out else -k_out["lp_split"].sum(1)
                        is_direct_rh = (
                            ch != "nu14_Ar40"
                            and getattr(rh, "rate_mode", "s_head_residual") == "direct_log_sigma_over_e"
                        )
                        cnll, c_info = fast_score_channel_cached(
                            rt.c,
                            ch,
                            rows_d,
                            geo=geo,
                            geo_d=geo_d,
                            r_sub=r_sub,
                            device=rt.device,
                            include_s_loss=(not is_direct_rh),
                            capture_prep=False,
                        )
                        ok = geo_d["row_ok"].bool() & torch.isfinite(knll) & torch.isfinite(cnll) & (~c_info["masked_truth"].bool())
                        lp = -(knll.double() + cnll.double())
                        w_ok = torch.where(ok, c_ck, torch.zeros_like(c_ck))
                        if need_rh_ev:
                            e_ev = rows_d["initial_p4"][:, 0, 0].double().contiguous()
                            if is_direct_rh:
                                lp = lp + torch.log(e_ev.clamp_min(1e-12))
                            b_ix = torch.searchsorted(e_hi_grid_t, e_ev, right=False).clamp(0, n_b_rh - 1)
                            with torch.no_grad():
                                w_bin_rh.scatter_add_(0, b_ix, w_ok)
                        surr = (w_ok * lp).sum()
                        if surr.requires_grad:
                            surr.backward()

                    if need_rh_ev and float(w_bin_rh.abs().max().item()) > 0.0:
                        if can_hoist_rh:
                            n_sh = int(rh.n_shape)
                            w_sum_0 = w_bin_rh.sum()
                            h1_l = rt.c.prefix_h1(ch, z_t[None, :])
                            di_l, th_l = rh(h1_l)
                            sur_rh = w_sum_0 * (rh.log_i_ref.to(di_l.device) + di_l.double()[0])
                            if n_sh > 0:
                                w_bperp = (w_bin_rh[:, None] * rh.eval_b_perp(e_mid_b_t).double()).sum(dim=0)
                                sur_rh = sur_rh + (w_bperp * th_l.double()[0]).sum()
                            if sur_rh.requires_grad:
                                sur_rh.backward()
                        else:
                            h1_l = rt.c.prefix_h1(ch, z_t[None, :])
                            delta_b_l = rh.delta_log_sigma(h1_l, e_mid_b_t[None, :])[0].double()
                            sur_rh = (w_bin_rh * delta_b_l).sum()
                            if sur_rh.requires_grad:
                                sur_rh.backward()
        finally:
            for p_, rq in zip(rh_params, rh_was_req):
                p_.requires_grad_(rq)
            if block_k:
                for p_, rq in zip(k_params_subset or (), k_was_req):
                    p_.requires_grad_(rq)

        return {"penalty_total": float(res["penalty_total"]), "diagnostics": res["diagnostics"]}


__all__ = [
    "ENERGY_SUPPORT_HARD_MAX_GEV",
    "DEFAULT_ADAPTATION_THEORY_RECIPE",
    "DEFAULT_ADAPTATION_THEORY_LAM_SCALE",
    "DEFAULT_ADAPTATION_THEORY_FLUX_MODE",
    "DEFAULT_ADAPTATION_THEORY_E_LO",
    "DEFAULT_ADAPTATION_THEORY_E_HI",
    "DEFAULT_ADAPTATION_THEORY_MAX_DOF_SCALE",
    "DEFAULT_ADAPTATION_THEORY_POOL_EVENTS",
    "DEFAULT_ADAPTATION_THEORY_CHANNELS",
    "M_MUON_GEV",
    "M_ELECTRON_GEV",
    "M_NUCLEON_GEV",
    "ChannelPhysicsSpec",
    "get_channel_physics_spec",
    "enforce_energy_support",
    "FluxSpec",
    "extract_multichan_kinematics",
    "compute_within_cell_logw_sd",
    "evaluate_hadron_preservation_scorecard",
    "TheoryRecipeSpec",
    "RECIPE_REGISTRY",
    "list_recipes",
    "get_recipe",
    "resolve_adaptation_theory_recipe",
    "build_default_stage23_theory_adapter",
    "add_theory_adaptation_cli_args",
    "make_broadband_flat_external_flux",
    "discover_channel_template_shards",
    "build_ce_cell_ids",
    "HadronOrthogonalizer",
    "uniformize_event_weights_within_cells",
    "compose_pool_event_weights",
    "BornCellGeometry",
    "build_born_cell_geometry",
    "evaluate_born_and_cone_on_weights",
    "evaluate_multichan_pair_priors",
    "evaluate_azimuthal_n3_penalty",
    "RateShapeExperimentTarget",
    "TangentChannelBank",
    "build_default_log_e_rate_basis",
    "TheoryConstrained112DSolver",
    "Stage23TheoryPool",
    "Stage23TheoryAdapter",
    "Stage23RuntimeTheoryHook",
    "build_3block_orthogonal_whitener",
]
