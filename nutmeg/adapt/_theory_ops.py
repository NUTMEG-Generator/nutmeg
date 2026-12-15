"""Scattering-theory cell operators, kinematics, and M2 pool helpers for ``nutmeg.adapt.theory``.

Delegates Legendre polynomials, kinematic energy floors, exact finite-``m_l`` positivity-cone
envelopes/z-scores, helicity projections, ``q``-frame azimuths, and Born weight composition to
``nutmeg.theory.{born_basis,positivity_cone,multichan_priors}``.
"""
from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import scipy.linalg as sla
import torch

from nutmeg.theory.born_basis import (
    M_E_GEV,
    M_MU_GEV,
    MAX_ALLOWED_E_HI,
    compose_born_weights,
    energy_floor,
    legendre_poly,
)
from nutmeg.theory.multichan_priors import q_frame_azimuth
from nutmeg.theory.positivity_cone import (
    cba_to_helicity,
    cone_violation_zscores,
    exact_cone_envelope,
)

ENERGY_SUPPORT_HARD_MAX_GEV: float = float(MAX_ALLOWED_E_HI)
M_MUON_GEV, M_ELECTRON_GEV = float(M_MU_GEV), float(M_E_GEV)
M_NUCLEON_GEV, M_PROTON_GEV, M_NEUTRON_GEV = 0.93891875, 0.938272088, 0.939565420
M_PION_CH_GEV, M_PION_0_GEV = 0.13957039, 0.1349768

_SLOT_KEYS: Tuple[str, ...] = ("classes", "modes", "fixed_mass", "variable", "slot_mask", "fixed_mass64", "mass_lower", "reference", "p")
_RAGGED_SLOT_KEYS: Tuple[str, ...] = ("classes", "modes", "fixed_mass", "fixed_mass64", "mass_lower", "reference", "variable", "p")
_TARGET_TABLE: Dict[str, Tuple[int, int]] = {"Ar40": (40, 18), "C12": (12, 6), "O16": (16, 8), "p": (1, 1), "n": (1, 0)}
_PROJ_TABLE: Dict[str, Tuple[int, int, float, bool, bool, Optional[str], Optional[str]]] = {
    "nu14": (14, 13, M_MUON_GEV, False, False, "nu12", "nu-14"),
    "nu-14": (-14, -13, M_MUON_GEV, True, False, "nu-12", "nu14"),
    "nu12": (12, 11, M_ELECTRON_GEV, False, False, "nu14", "nu-12"),
    "nu-12": (-12, -11, M_ELECTRON_GEV, True, False, "nu-14", "nu12"),
    "e11": (11, 11, M_ELECTRON_GEV, False, True, None, None),
}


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


def get_channel_physics_spec(channel: str) -> ChannelPhysicsSpec:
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
    lfu_partner = None if (lfu_p is None or (tgt_name == "n" and f"{lfu_p}_{tgt_name}" in ("nu12_n", "nu-12_n"))) else f"{lfu_p}_{tgt_name}"
    return ChannelPhysicsSpec(
        str(channel), proj_name, tgt_name, proj_pdg, cc_lep_pdg, m_l, tgt_A, tgt_Z,
        is_anti, is_e_beam, lfu_partner, (None if chg_p is None else f"{chg_p}_{tgt_name}"),
    )


def enforce_energy_support(e_nu_gev: np.ndarray, *, e_lo: float = 0.11, e_hi: float = ENERGY_SUPPORT_HARD_MAX_GEV, allow_high_e: bool = False) -> np.ndarray:
    e_lo_f, e_hi_f = float(e_lo), float(e_hi)
    if not allow_high_e and e_hi_f > ENERGY_SUPPORT_HARD_MAX_GEV + 1e-9:
        raise ValueError(f"Requested e_hi={e_hi_f:.4f} GeV violates strict 9-10 GeV exclusion (max {ENERGY_SUPPORT_HARD_MAX_GEV:.1f} GeV).")
    if e_hi_f <= e_lo_f:
        raise ValueError(f"Invalid energy window [{e_lo_f}, {e_hi_f})")
    e = np.asarray(e_nu_gev, dtype=np.float64)
    return np.isfinite(e) & (e >= e_lo_f) & (e < e_hi_f)


@dataclass
class FluxSpec:
    """Known neutrino flux ``Phi(E)`` on ``[e_lo, e_hi) GeV`` (<= 9.0 GeV unless ``allow_high_e=True``)."""

    name: str
    kind: str
    e_lo: float
    e_hi: float
    e_edges: Optional[np.ndarray] = None
    phi_vals: Optional[np.ndarray] = None
    discrete_energies: Optional[np.ndarray] = None
    discrete_weights: Optional[np.ndarray] = None
    allow_high_e: bool = False

    def __post_init__(self) -> None:
        if (not self.allow_high_e) and self.e_hi > ENERGY_SUPPORT_HARD_MAX_GEV + 1e-9:
            raise ValueError(f"FluxSpec {self.name!r} has e_hi={self.e_hi} > 9.0 GeV")
        if self.e_hi <= self.e_lo:
            raise ValueError(f"FluxSpec {self.name!r} has invalid range [{self.e_lo}, {self.e_hi})")

    @classmethod
    def flat(cls, e_lo: float = 0.11, e_hi: float = ENERGY_SUPPORT_HARD_MAX_GEV, name: str = "flat", *, allow_high_e: bool = False) -> "FluxSpec":
        return cls(name=name, kind="flat", e_lo=float(e_lo), e_hi=float(e_hi), allow_high_e=bool(allow_high_e))

    @classmethod
    def from_tabulated(cls, e_edges: np.ndarray, phi_vals: np.ndarray, *, name: str, e_lo: float = 0.11, e_hi: float = ENERGY_SUPPORT_HARD_MAX_GEV, allow_high_e: bool = False) -> "FluxSpec":
        edges, vals = np.asarray(e_edges, dtype=np.float64).reshape(-1), np.maximum(np.asarray(phi_vals, dtype=np.float64).reshape(-1), 0.0)
        if edges.size != vals.size + 1:
            raise ValueError(f"Expected len(e_edges)==len(phi_vals)+1, got {edges.size} vs {vals.size}")
        lo, hi = max(float(e_lo), float(edges[0])), min(float(e_hi) if allow_high_e else min(float(e_hi), ENERGY_SUPPORT_HARD_MAX_GEV), float(edges[-1]))
        keep_edges, keep_vals = [lo], []
        for i in range(vals.size):
            a, b = max(float(edges[i]), lo), min(float(edges[i + 1]), hi)
            if b > a + 1e-12:
                keep_edges.append(b)
                keep_vals.append(float(vals[i]))
        if not keep_vals:
            raise ValueError(f"Tabulated flux {name!r} has no support inside [{lo}, {hi})")
        return cls(name, "tabulated", lo, hi, np.asarray(keep_edges, dtype=np.float64), np.asarray(keep_vals, dtype=np.float64), allow_high_e=bool(allow_high_e))

    @classmethod
    def from_discrete(cls, energies: Sequence[float], weights: Optional[Sequence[float]] = None, *, name: str = "discrete", e_lo: Optional[float] = None, e_hi: Optional[float] = None, allow_high_e: bool = False) -> "FluxSpec":
        e_arr = np.asarray(energies, dtype=np.float64).reshape(-1)
        if e_arr.size == 0 or ((not allow_high_e) and np.any(e_arr >= ENERGY_SUPPORT_HARD_MAX_GEV)):
            raise ValueError(f"Discrete energies must be non-empty and < {ENERGY_SUPPORT_HARD_MAX_GEV} GeV")
        w_arr = np.ones_like(e_arr) if weights is None else np.maximum(np.asarray(weights, dtype=np.float64).reshape(-1), 0.0)
        w_arr = w_arr / max(float(np.sum(w_arr)), 1e-300)
        lo, hi_raw = (float(np.min(e_arr) - 1e-3) if e_lo is None else float(e_lo)), (float(np.max(e_arr) + 1e-3) if e_hi is None else float(e_hi))
        return cls(name, "discrete", max(lo, 1e-3), (hi_raw if allow_high_e else min(ENERGY_SUPPORT_HARD_MAX_GEV, hi_raw)), discrete_energies=e_arr, discrete_weights=w_arr, allow_high_e=bool(allow_high_e))

    @classmethod
    def from_bnb(cls, path: str | Path, *, e_lo: float = 0.11, e_hi: float = ENERGY_SUPPORT_HARD_MAX_GEV) -> "FluxSpec":
        from nutmeg.uq.rate_flux import BNBFluxSpectrum
        fl = BNBFluxSpectrum.from_txt(path)
        return cls.from_tabulated(np.concatenate([fl.e_lo, fl.e_hi[-1:]]), fl.flux_density, name="bnb", e_lo=e_lo, e_hi=e_hi)

    @classmethod
    def _from_binned_loader(cls, loader_name: str, name: str, path: str | Path, e_lo: float, e_hi: float) -> "FluxSpec":
        from nutmeg.uq.rate_flux import BinnedFluxSpectrum
        p = Path(path)
        fl = getattr(BinnedFluxSpectrum, loader_name)(p.parent if p.is_file() else p, e_min_support=float(e_lo), e_max_support=float(e_hi))
        return cls.from_tabulated(np.concatenate([fl.e_lo, fl.e_hi[-1:]]), fl.phi_bin / np.maximum(fl.de, 1e-12), name=name, e_lo=e_lo, e_hi=e_hi)

    @classmethod
    def from_minerva_le(cls, path: str | Path, *, e_lo: float = 0.11, e_hi: float = ENERGY_SUPPORT_HARD_MAX_GEV) -> "FluxSpec":
        return cls._from_binned_loader("load_minerva_le_2016", "minerva_le", path, e_lo, e_hi)

    @classmethod
    def from_t2k_nd280(cls, path: str | Path, *, e_lo: float = 0.11, e_hi: float = ENERGY_SUPPORT_HARD_MAX_GEV) -> "FluxSpec":
        return cls._from_binned_loader("load_t2k_2016", "t2k_nd280", path, e_lo, e_hi)

    def eval(self, e_gev: np.ndarray) -> np.ndarray:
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
            out = np.zeros_like(e, dtype=np.float64)
            d = np.abs(e[..., None] - self.discrete_energies)
            nearest = np.argmin(d, axis=-1)
            ok = np.take_along_axis(d, nearest[..., None], axis=-1)[..., 0] < 5e-3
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
            return float(np.sum(self.phi_vals * np.maximum(np.minimum(self.e_edges[1:], b) - np.maximum(self.e_edges[:-1], a), 0.0)))
        if self.kind == "discrete":
            assert self.discrete_energies is not None and self.discrete_weights is not None
            return float(np.sum(self.discrete_weights[(self.discrete_energies >= a) & (self.discrete_energies <= b)]))
        raise ValueError(f"Unknown FluxSpec kind={self.kind!r}")

    def pdf(self, e_gev: np.ndarray) -> np.ndarray:
        return self.eval(e_gev) / max(self.integral(), 1e-300)

    def __call__(self, e_gev: np.ndarray) -> np.ndarray:
        return self.eval(e_gev)

    def quadrature_nodes(self, lo: float, hi: float, n_quad: int = 96) -> Tuple[np.ndarray, np.ndarray]:
        a, b = max(float(lo), self.e_lo), min(float(hi), self.e_hi)
        if b <= a:
            return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
        if self.kind == "discrete":
            assert self.discrete_energies is not None and self.discrete_weights is not None
            m = (self.discrete_energies >= a - 1e-9) & (self.discrete_energies <= b + 1e-9)
            return self.discrete_energies[m].copy(), self.discrete_weights[m].copy()
        if self.kind == "tabulated":
            assert self.e_edges is not None and self.phi_vals is not None
            gl_x = np.array([-1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0)], dtype=np.float64)
            lo_b, hi_b = np.maximum(self.e_edges[:-1], a), np.minimum(self.e_edges[1:], b)
            de = hi_b - lo_b
            keep = (de > 1e-12) & (self.phi_vals > 0.0)
            if not np.any(keep):
                return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
            mid, half = 0.5 * (lo_b[keep] + hi_b[keep]), 0.5 * de[keep]
            return (mid[:, None] + half[:, None] * gl_x[None, :]).reshape(-1), np.repeat(half * self.phi_vals[keep], 2)
        x, w = np.polynomial.legendre.leggauss(int(n_quad))
        la, lb = math.log(a), math.log(b)
        e_nodes = np.exp(0.5 * (lb - la) * x + 0.5 * (lb + la))
        return e_nodes, 0.5 * (lb - la) * w * e_nodes

    def sample_energies(self, n: int, rng: np.random.Generator) -> np.ndarray:
        if self.kind == "flat":
            return rng.uniform(self.e_lo, self.e_hi, size=int(n))
        if self.kind == "tabulated":
            assert self.e_edges is not None and self.phi_vals is not None
            de = self.e_edges[1:] - self.e_edges[:-1]
            b_idx = rng.choice(self.phi_vals.size, size=int(n), p=(self.phi_vals * de) / max(float(np.sum(self.phi_vals * de)), 1e-300))
            return self.e_edges[b_idx] + rng.uniform(0.0, 1.0, size=int(n)) * de[b_idx]
        if self.kind == "discrete":
            assert self.discrete_energies is not None and self.discrete_weights is not None
            return rng.choice(self.discrete_energies, size=int(n), p=self.discrete_weights)
        raise ValueError(f"Unknown FluxSpec kind={self.kind!r}")


def make_broadband_flat_external_flux(
    *, e_lo: float = 0.15, e_hi: float = 6.0, n_bins: int = 117, allow_high_e: bool = False,
    allow_high_e_beyond_9_gev: Optional[bool] = None,
    e_lo_bins: Optional[Sequence[float]] = None, e_hi_bins: Optional[Sequence[float]] = None,
) -> Any:
    """Build a flat-flux ``BinnedFluxSpectrum`` on ``[e_lo, e_hi]`` GeV via ``nutmeg.uq.rate_flux``."""
    from nutmeg.uq.rate_flux import BinnedFluxSpectrum
    eff_allow = bool(allow_high_e) or bool(allow_high_e_beyond_9_gev)
    lo, hi = float(e_lo), (float(e_hi) if eff_allow else min(float(e_hi), ENERGY_SUPPORT_HARD_MAX_GEV))
    if hi <= lo:
        raise ValueError(f"Invalid broadband theory energy window [{lo}, {hi})")
    if e_lo_bins is not None and e_hi_bins is not None and eff_allow:
        e_lo_arr, e_hi_arr = np.asarray(e_lo_bins, dtype=np.float64).reshape(-1), np.asarray(e_hi_bins, dtype=np.float64).reshape(-1)
        if e_lo_arr.size == 0 or e_lo_arr.size != e_hi_arr.size:
            raise ValueError("Invalid explicit e_lo_bins / e_hi_bins passed to make_broadband_flat_external_flux")
        lo, hi = float(e_lo_arr[0]), float(e_hi_arr[-1])
    else:
        edges = np.linspace(lo, hi, int(n_bins) + 1, dtype=np.float64)
        e_lo_arr, e_hi_arr = edges[:-1], edges[1:]
    de = e_hi_arr - e_lo_arr
    return BinnedFluxSpectrum.from_binned_flux(
        name=f"broadband_flat_{lo:.2f}_{hi:.1f}", beamline="broadband_theory_flat",
        e_lo_full=e_lo_arr, e_hi_full=e_hi_arr, phi_bin_full=de / max(float(np.sum(de)), 1e-30),
        e_min_support=lo, e_max_support=hi, subdivide_gev=None, source_file="<broadband_flat_theory>",
    )


def extract_multichan_kinematics(
    pdg: np.ndarray, p4_lab: np.ndarray, slot_mask: np.ndarray, e_nu_gev: np.ndarray,
    channel: str, *, beam_dir: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Extract multi-channel lepton, transfer ``(|q|, omega, Q^2, y, W, phi_q)``, and CC0pi hadron kinematics."""
    spec = get_channel_physics_spec(channel)
    pdg_a, p4, mask = np.asarray(pdg, dtype=np.int64), np.asarray(p4_lab, dtype=np.float64), np.asarray(slot_mask, dtype=bool)
    e_nu = np.asarray(e_nu_gev, dtype=np.float64).reshape(-1)
    n_ev = pdg_a.shape[0]
    if beam_dir is None:
        b_hat = np.zeros((n_ev, 3), dtype=np.float64)
        b_hat[:, 2] = 1.0
    else:
        b_hat = np.asarray(beam_dir, dtype=np.float64)
        b_hat = np.broadcast_to(b_hat[None, :], (n_ev, 3)).copy() if b_hat.ndim == 1 else b_hat
        b_hat = b_hat / np.maximum(np.linalg.norm(b_hat, axis=1, keepdims=True), 1e-12)

    p_nu_vec, p3 = e_nu[:, None] * b_hat, p4[:, :, 1:4]
    p_mag = np.linalg.norm(p3, axis=2)
    is_cc_lep = mask & (pdg_a == spec.cc_lepton_pdg)
    has_cc = np.any(is_cc_lep, axis=1)
    lep_cand = is_cc_lep | (mask & (pdg_a == spec.proj_pdg) & (~has_cc[:, None]))
    lep_idx, has_lep, ar = np.argmax(np.where(lep_cand, p_mag, -1.0), axis=1), np.any(lep_cand, axis=1), np.arange(n_ev)
    lep_p4 = np.where(has_lep[:, None], p4[ar, lep_idx], np.nan)
    lep_p3, e_lep = lep_p4[:, 1:4], lep_p4[:, 0]
    p_lep = np.linalg.norm(lep_p3, axis=1)
    cos_lep = np.where(has_lep & (p_lep > 1e-12), np.clip(np.sum(lep_p3 * b_hat, axis=1) / np.maximum(p_lep, 1e-12), -1.0, 1.0), np.nan)
    omega, q_vec = e_nu - e_lep, p_nu_vec - lep_p3
    q_mag = np.linalg.norm(q_vec, axis=1)
    q2 = np.maximum(q_mag ** 2 - omega ** 2, 0.0)
    y = np.where(e_nu > 1e-12, omega / np.maximum(e_nu, 1e-12), np.nan)
    w2 = M_NUCLEON_GEV ** 2 + 2.0 * M_NUCLEON_GEV * omega - q2
    w_rec = np.where(np.isfinite(w2), np.sqrt(np.maximum(w2, 0.0)), np.nan)
    domega = omega - (np.sqrt(M_NUCLEON_GEV ** 2 + q_mag ** 2) - M_NUCLEON_GEV)

    is_p, is_n = mask & (pdg_a == 2212), mask & (pdg_a == 2112)
    is_pi_ch, is_pi_0, is_gamma = mask & (np.abs(pdg_a) == 211), mask & (pdg_a == 111), mask & (pdg_a == 22)
    is_had = mask & (np.abs(pdg_a) > 20) & (pdg_a < 1000000000)
    n_p, n_n, n_pi = is_p.sum(1).astype(np.int32), is_n.sum(1).astype(np.int32), (is_pi_ch | is_pi_0).sum(1).astype(np.int32)
    p1_idx, has_p = np.argmax(np.where(is_p, p_mag, -1.0), axis=1), (n_p >= 1)
    p1_p4 = np.where(has_p[:, None], p4[ar, p1_idx], np.nan)
    p1_p3 = p1_p4[:, 1:4]
    p_p1 = np.where(has_p, np.linalg.norm(p1_p3, axis=1), np.nan)
    t_p1 = np.where(has_p, np.maximum(p1_p4[:, 0] - M_PROTON_GEV, 0.0), np.nan)
    cos_p1 = np.where(has_p & (p_p1 > 1e-12), np.clip(np.sum(p1_p3 * b_hat, axis=1) / np.maximum(p_p1, 1e-12), -1.0, 1.0), np.nan)

    lep_pt_vec = lep_p3 - np.sum(lep_p3 * b_hat, axis=1, keepdims=True) * b_hat
    p1_pt_vec = p1_p3 - np.sum(p1_p3 * b_hat, axis=1, keepdims=True) * b_hat
    dpt_vec = lep_pt_vec + p1_pt_vec
    lep_pt, p1_pt, dpt_norm = np.linalg.norm(lep_pt_vec, axis=1), np.linalg.norm(p1_pt_vec, axis=1), np.linalg.norm(dpt_vec, axis=1)
    dpt = np.where(has_cc & has_p, dpt_norm, np.nan)
    dalpha_t = np.where(has_cc & has_p, np.degrees(np.arccos(np.clip(-np.sum(lep_pt_vec * dpt_vec, axis=1) / np.maximum(lep_pt * dpt_norm, 1e-12), -1.0, 1.0))), np.nan)
    dphi_t = np.where(has_cc & has_p, np.degrees(np.arccos(np.clip(-np.sum(lep_pt_vec * p1_pt_vec, axis=1) / np.maximum(lep_pt * p1_pt, 1e-12), -1.0, 1.0))), np.nan)
    e_all = p4[:, :, 0]
    e_avail = (np.where(is_p, np.maximum(e_all - M_PROTON_GEV, 0.0), 0.0) + np.where(is_pi_ch, np.maximum(e_all - M_PION_CH_GEV, 0.0), 0.0) + np.where(is_pi_0 | is_gamma, np.maximum(e_all, 0.0), 0.0)).sum(axis=1)

    h1_idx, has_h1 = np.argmax(np.where(is_p, p_mag + 100.0, np.where(is_had, p_mag, -1.0)), axis=1), np.any(is_had, axis=1)
    if beam_dir is None:
        cos1, sin1, sin_th = q_frame_azimuth(
            torch.as_tensor(e_nu, dtype=torch.float64), torch.as_tensor(np.where(has_lep[:, None], lep_p4, 0.0), dtype=torch.float64),
            torch.as_tensor(np.where(has_h1[:, None], p4[ar, h1_idx], 0.0)[:, None, :], dtype=torch.float64), torch.as_tensor((has_lep & has_h1)[:, None], dtype=torch.bool), eps=1e-10,
        )
        phi_q = np.where(has_lep & has_h1 & (sin_th[:, 0].numpy() > 0.0) & (q_mag > 1e-10), np.arctan2(sin1[:, 0].numpy(), cos1[:, 0].numpy()), np.nan)
    else:
        h1_p3, q_hat, n_plane = np.where(has_h1[:, None], p3[ar, h1_idx], np.nan), q_vec / np.maximum(q_mag[:, None], 1e-12), np.cross(p_nu_vec, lep_p3)
        n_norm = np.linalg.norm(n_plane, axis=1, keepdims=True)
        y_q = n_plane / np.maximum(n_norm, 1e-12)
        phi_q = np.where(has_lep & has_h1 & (n_norm[:, 0] > 1e-10) & (q_mag > 1e-10), np.arctan2(np.sum(h1_p3 * y_q, 1), np.sum(h1_p3 * np.cross(y_q, q_hat), 1)), np.nan)

    return {
        "e_nu": e_nu, "has_cc": has_cc, "is_nc": has_lep & (~has_cc), "has_lep": has_lep, "e_lep": e_lep, "p_lep": p_lep, "cos_lep": cos_lep,
        "omega": omega, "q_mag": q_mag, "q2": q2, "y": y, "w_rec": w_rec, "domega": domega, "phi_q": phi_q, "n_p": n_p, "n_n": n_n, "n_pi": n_pi,
        "p_p1": p_p1, "t_p1": t_p1, "cos_p1": cos_p1, "dpt": dpt, "dalpha_t": dalpha_t, "dphi_t": dphi_t, "e_avail": e_avail,
    }


def _weighted_hist_l1(x: np.ndarray, w_a: np.ndarray, w_b: np.ndarray, mask: np.ndarray, n_bins: int = 20) -> Dict[str, float]:
    m = mask & np.isfinite(x) & (w_a >= 0.0) & (w_b >= 0.0)
    nan_d = {"l1": float("nan"), "mean_a": float("nan"), "mean_b": float("nan"), "delta_mean": float("nan")}
    if int(np.sum(m)) < 30:
        return nan_d
    xv, wa, wb = x[m], w_a[m], w_b[m]
    sa, sb = float(np.sum(wa)), float(np.sum(wb))
    if sa <= 1e-300 or sb <= 1e-300:
        return nan_d
    wa, wb = wa / sa, wb / sb
    ma, mb = float(np.sum(wa * xv)), float(np.sum(wb * xv))
    q_lo, q_hi = np.quantile(xv, [0.01, 0.99])
    if q_hi <= q_lo + 1e-9:
        return {"l1": 0.0, "mean_a": ma, "mean_b": mb, "delta_mean": 0.0}
    edges = np.linspace(q_lo, q_hi, int(n_bins) + 1)
    ha, _ = np.histogram(xv, bins=edges, weights=wa)
    hb, _ = np.histogram(xv, bins=edges, weights=wb)
    ha, hb = ha / max(float(np.sum(ha)), 1e-300), hb / max(float(np.sum(hb)), 1e-300)
    return {"l1": float(0.5 * np.sum(np.abs(ha - hb))), "mean_a": ma, "mean_b": mb, "delta_mean": ma - mb}


def compute_within_cell_logw_sd(w_cand: np.ndarray, w_base: np.ndarray, ce_ids: np.ndarray, *, min_cell_count: int = 8) -> Dict[str, float]:
    wc, wb, ce = np.asarray(w_cand, dtype=np.float64).reshape(-1), np.asarray(w_base, dtype=np.float64).reshape(-1), np.asarray(ce_ids, dtype=np.int64).reshape(-1)
    ok = (wc > 1e-300) & (wb > 1e-300) & (ce >= 0)
    if int(np.sum(ok)) < min_cell_count:
        return {"median_sd_logr": 0.0, "mean_sd_logr": 0.0, "n_cells": 0}
    log_r = np.log(wc[ok] / wb[ok])
    uniq, inv, counts = np.unique(ce[ok], return_inverse=True, return_counts=True)
    good = counts >= int(min_cell_count)
    if not np.any(good):
        return {"median_sd_logr": 0.0, "mean_sd_logr": 0.0, "n_cells": 0}
    mean_x = np.bincount(inv, weights=log_r, minlength=uniq.size)[good] / counts[good]
    sd_arr = np.sqrt(np.maximum(np.bincount(inv, weights=log_r * log_r, minlength=uniq.size)[good] / counts[good] - mean_x * mean_x, 0.0))
    return {"median_sd_logr": float(np.median(sd_arr)), "mean_sd_logr": float(np.mean(sd_arr)), "n_cells": int(sd_arr.size)}


def evaluate_hadron_preservation_scorecard(
    kin: Mapping[str, np.ndarray], w_cand: np.ndarray, w_ref: np.ndarray, *,
    w_base: Optional[np.ndarray] = None, w_unconstrained: Optional[np.ndarray] = None, ce_ids: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    cc0pi = np.asarray(kin["has_cc"], dtype=bool) & (np.asarray(kin["n_pi"]) == 0)
    cc0pi_1p = cc0pi & (np.asarray(kin["n_p"]) >= 1)
    per_obs: Dict[str, Dict[str, float]] = {}
    l1_vals: List[float] = []
    for name, m in (("p_p1", cc0pi_1p), ("cos_p1", cc0pi_1p), ("dpt", cc0pi_1p), ("dalpha_t", cc0pi_1p), ("dphi_t", cc0pi_1p), ("e_avail", cc0pi)):
        if name in kin:
            st = _weighted_hist_l1(np.asarray(kin[name], dtype=np.float64), w_cand, w_ref, m)
            per_obs[name] = st
            if math.isfinite(st["l1"]):
                l1_vals.append(st["l1"])
    out: Dict[str, Any] = {"mean_hadron_l1": float(np.mean(l1_vals)) if l1_vals else float("nan"), "max_hadron_l1": float(np.max(l1_vals)) if l1_vals else float("nan"), "per_observable": per_obs}
    if ce_ids is not None and w_base is not None:
        st_cand = compute_within_cell_logw_sd(w_cand, w_base, ce_ids)
        out["within_cell_logr"] = st_cand
        if w_unconstrained is not None:
            st_unc = compute_within_cell_logw_sd(w_unconstrained, w_base, ce_ids)
            out["within_cell_flattening_ratio"] = float(st_cand["median_sd_logr"] / max(float(st_unc["median_sd_logr"]), 1e-9))
            out["within_cell_unconstrained_median_sd"] = float(st_unc["median_sd_logr"])
    return out


def build_ce_cell_ids(
    q_mag: np.ndarray, omega: np.ndarray, has_cc: np.ndarray, e_nu: np.ndarray, *,
    cell_ids: Optional[np.ndarray] = None, dq: float = 0.20, dw: float = 0.10, n_ebins: int = 16,
    e_lo: float = 0.11, e_hi: float = ENERGY_SUPPORT_HARD_MAX_GEV, allow_high_e: bool = False,
) -> np.ndarray:
    e, q, w, cc = np.asarray(e_nu, dtype=np.float64), np.asarray(q_mag, dtype=np.float64), np.asarray(omega, dtype=np.float64), np.asarray(has_cc, dtype=bool)
    ok = enforce_energy_support(e, e_lo=e_lo, e_hi=e_hi, allow_high_e=allow_high_e) & np.isfinite(q) & np.isfinite(w) & (q > 0.0) & (w >= 0.0)
    if cell_ids is None:
        c_id = np.where(ok, (cc.astype(np.int64) * 10000) + np.clip(np.floor(q / float(dq)).astype(np.int64), 0, 99) * 100 + np.clip(np.floor(w / float(dw)).astype(np.int64), 0, 99), -1)
    else:
        ci_a = np.asarray(cell_ids, dtype=np.int64)
        c_id = np.where(ok & (ci_a >= 0), ci_a, -1)
    log_edges = np.linspace(math.log(max(e_lo, 1e-3)), math.log(e_hi), int(n_ebins) + 1)
    eb = np.clip(np.searchsorted(log_edges, np.log(np.maximum(e, 1e-6)), side="right") - 1, 0, int(n_ebins) - 1)
    return np.where(c_id >= 0, c_id * int(n_ebins) + eb, -1)


@dataclass
class HadronOrthogonalizer:
    """Fisher-split within-cell hadron orthogonalization operator for the ``K`` tangent block."""

    k_slice: slice
    proj_k: np.ndarray
    f_had_k: np.ndarray
    f_tot_k: np.ndarray
    hadron_eigenvals: np.ndarray
    mode: str
    hard_tau: float
    n_cells_used: int
    basis_lep: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float64))
    basis_had: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float64))
    inv_lep: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float64))
    inv_had: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float64))

    @classmethod
    def from_scores(
        cls, psi: np.ndarray, w0: np.ndarray, ce_ids: np.ndarray, k_slice: slice, *,
        mode: str = "soft_fisher", hard_tau: float = 0.50, min_cell_count: int = 4, ridge: float = 1e-6,
    ) -> "HadronOrthogonalizer":
        psi_k, w, ce = np.asarray(psi[:, k_slice], dtype=np.float64), np.maximum(np.asarray(w0, dtype=np.float64).reshape(-1), 0.0), np.asarray(ce_ids, dtype=np.int64).reshape(-1)
        n_k, ok = psi_k.shape[1], (w > 0.0) & (ce >= 0)
        eye = np.eye(n_k, dtype=np.float64)
        if n_k == 0 or int(np.sum(ok)) < min_cell_count:
            return cls(k_slice, eye, np.zeros((n_k, n_k)), eye, np.zeros(n_k), mode, float(hard_tau), 0, eye, np.zeros((n_k, 0)), eye, np.zeros((0, n_k)))
        wk, pk = w[ok] / max(float(np.sum(w[ok])), 1e-300), psi_k[ok]
        pk_c = pk - (wk @ pk)[None, :]
        f_tot = 0.5 * ((pk_c * wk[:, None]).T @ pk_c + ((pk_c * wk[:, None]).T @ pk_c).T) + float(ridge) * eye
        uniq, inv, counts = np.unique(ce[ok], return_inverse=True, return_counts=True)
        good_cells = counts >= int(min_cell_count)
        n_cells_used = int(np.sum(good_cells))
        if n_cells_used == 0:
            return cls(k_slice, eye, np.zeros((n_k, n_k)), f_tot, np.zeros(n_k), mode, float(hard_tau), 0, eye, np.zeros((n_k, 0)), eye, np.zeros((0, n_k)))
        w_cell, cell_sum = np.bincount(inv, weights=wk, minlength=uniq.size), np.zeros((uniq.size, n_k), dtype=np.float64)
        np.add.at(cell_sum, inv, pk * wk[:, None])
        ev_good = good_cells[inv]
        w_eff = wk[ev_good] / max(float(np.sum(wk[ev_good])), 1e-300)
        pk_within = pk[ev_good] - np.divide(cell_sum, np.maximum(w_cell[:, None], 1e-300))[inv[ev_good]]
        f_had = 0.5 * ((pk_within * w_eff[:, None]).T @ pk_within + ((pk_within * w_eff[:, None]).T @ pk_within).T)
        L_tot = sla.cholesky(f_tot, lower=True)
        L_inv = sla.solve_triangular(L_tot, eye, lower=True)
        evals, evecs = np.linalg.eigh(0.5 * (L_inv @ f_had @ L_inv.T + (L_inv @ f_had @ L_inv.T).T))
        evals = np.clip(evals, 0.0, 1.0)
        if mode not in ("hard_proj", "soft_fisher"):
            raise ValueError(f"Unknown hadron_orth_mode={mode!r}")
        keep_hard = evals < float(hard_tau)
        keep_w = keep_hard.astype(np.float64) if mode == "hard_proj" else np.clip(1.0 - evals, 0.0, 1.0)
        v_lep, v_had = evecs[:, keep_hard], evecs[:, ~keep_hard]
        return cls(k_slice, L_tot @ (evecs * keep_w[None, :]) @ evecs.T @ L_inv, f_had, f_tot, evals, mode, float(hard_tau), n_cells_used, L_inv.T @ v_lep, L_inv.T @ v_had, v_lep.T @ L_tot.T, v_had.T @ L_tot.T)

    def project_grad(self, grad_alpha: np.ndarray) -> np.ndarray:
        g = np.array(grad_alpha, dtype=np.float64, copy=True)
        g[self.k_slice] = self.proj_k @ g[self.k_slice]
        return g

    def project_jacobian(self, jac_alpha: np.ndarray) -> np.ndarray:
        J = np.array(jac_alpha, dtype=np.float64, copy=True)
        J[:, self.k_slice] = J[:, self.k_slice] @ self.proj_k.T
        return J

    def hadron_leakage_fraction(self, grad_alpha: np.ndarray) -> float:
        gk = np.asarray(grad_alpha[self.k_slice], dtype=np.float64)
        denom = float(gk @ (self.f_tot_k @ gk))
        return 0.0 if denom <= 1e-30 else float(np.clip(float(gk @ (self.f_had_k @ gk)) / denom, 0.0, 1.0))


def uniformize_event_weights_within_cells(c_events: np.ndarray, ce_ids: np.ndarray, *, valid_mask: Optional[np.ndarray] = None) -> np.ndarray:
    c_in, ce = np.asarray(c_events, dtype=np.float64).reshape(-1), np.asarray(ce_ids, dtype=np.int64).reshape(-1)
    ok = (ce >= 0) if valid_mask is None else (np.asarray(valid_mask, dtype=bool) & (ce >= 0))
    c_out = np.zeros_like(c_in)
    if not np.any(ok):
        return c_out
    uniq, inv, counts = np.unique(ce[ok], return_inverse=True, return_counts=True)
    c_out[ok] = (np.bincount(inv, weights=c_in[ok], minlength=uniq.size) / np.maximum(counts.astype(np.float64), 1.0))[inv]
    unassigned = (~ok) & (np.abs(c_in) > 0.0)
    if np.any(unassigned):
        c_out[unassigned] = c_in[unassigned]
    return c_out


def _legendre_poly_np(u: np.ndarray, k_max: int) -> np.ndarray:
    return legendre_poly(torch.as_tensor(np.asarray(u, dtype=np.float64).reshape(-1), dtype=torch.float64), int(k_max)).numpy()


def _build_cone_supporting_facets(q_mag: float, omega: float, m_l: float, *, dedup_cos: float = 0.995) -> np.ndarray:
    """Unit-norm supporting half-space normals ``n_r`` (``n_r @ (C, B, A) >= 0``) via ``exact_cone_envelope``."""
    q, w = float(q_mag), float(omega)
    q2, m2 = max(q * q - w * w, 1e-12), float(m_l) * float(m_l)
    m_eff, c = (0.0 if m2 <= 1e-12 * q2 else float(m_l)), 0.5 * (q2 + m2)
    b0 = -(2.0 * w * c) / q2
    a_plus, a_minus = (c * q * q - c * c + w * c * q) / q2, (c * q * q - c * c - w * c * q) / q2
    raw_normals: List[np.ndarray] = [np.array([1.0, 0.0, 0.0], dtype=np.float64)]

    def _from_line_x(x0: float, y0: float, slope: float) -> np.ndarray:
        v = np.array([slope * x0 - y0, -slope, 1.0], dtype=np.float64)
        return v / max(float(np.linalg.norm(v)), 1e-30)

    if m2 <= 2.0 * q2:
        raw_normals.extend([_from_line_x(b0 - q, a_plus, -c * (q + w) / q2), _from_line_x(b0 + q, a_minus, c * (q - w) / q2)])
        m2_c = m2 / max(c, 1e-30)
        for sgn, a_pt in ((-1.0, a_plus), (1.0, a_minus)):
            al = -(m2 * w) / q2 + sgn * q * (2.0 - m2 / q2)
            v = np.array([al * (sgn * q + b0) - m2_c * a_pt, -al, m2_c], dtype=np.float64)
            raw_normals.append(v / max(float(np.linalg.norm(v)), 1e-30))
        if m2 > 1e-3 * q2:
            u3 = q * (m2 / q2)
            x_ts = torch.tensor([b0 - 0.5 * u3, b0, b0 + 0.5 * u3], dtype=torch.float64)
            y_ts, s_ts, _ = exact_cone_envelope(x_ts, q, w, m_eff)
            raw_normals.extend(_from_line_x(xt, yt, st) for xt, yt, st in zip(x_ts.tolist(), y_ts.tolist(), s_ts.tolist()))
    else:
        raw_normals.extend([_from_line_x(b0 - q, a_plus, (a_minus - a_plus) / max(2.0 * q, 1e-12)), _from_line_x(b0 - q, a_plus, -c * (w + q) / q2), _from_line_x(b0 + q, a_minus, c * (q - w) / q2)])
    if m2 <= 1e-12 * q2:
        vu = np.array([0.25 * q2, -0.5 * w, -1.0], dtype=np.float64)
        raw_normals.append(vu / max(float(np.linalg.norm(vu)), 1e-30))
    kept: List[np.ndarray] = []
    for n_vec in raw_normals:
        if np.all(np.isfinite(n_vec)) and not any(float(n_vec @ prev) > float(dedup_cos) for prev in kept):
            kept.append(n_vec)
    return np.vstack(kept)


def _exact_finite_ml_cone_margins_and_grads(cba: np.ndarray, cov_cba: np.ndarray, q_mag: float, omega: float, m_l: float) -> Dict[str, Any]:
    """Single-cell exact finite-``m_l`` PSD cone margins/gradients via ``nutmeg.theory.positivity_cone``."""
    C, B, A = float(cba[0]), float(cba[1]), float(cba[2])
    q, w = float(q_mag), float(omega)
    q2 = max(q * q - w * w, 1e-12)
    is_massless = (float(m_l) ** 2) <= 1e-12 * q2
    se_C = math.sqrt(max(float(cov_cba[0, 0]), 1e-30))
    z_C, g_C_grad = C / se_C, np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if C > max(1e-6 * se_C, 1e-12):
        x = B / C
        y_t, dy_t, _ = exact_cone_envelope(torch.tensor([x], dtype=torch.float64), q, w, 0.0 if is_massless else float(m_l))
        yv, yp = float(y_t[0].item()), float(dy_t[0].item())
        g_env, g_env_grad = A - C * yv, np.array([-(yv - x * yp), -yp, 1.0], dtype=np.float64)
    else:
        g_env, g_env_grad = A, np.array([0.0, 0.0, 1.0], dtype=np.float64)
    se_env = math.sqrt(max(float(g_env_grad @ (cov_cba @ g_env_grad)), 1e-30))
    z_env = g_env / se_env
    if is_massless:
        g_upper_grad = np.array([0.25 * q2, -0.5 * w, -1.0], dtype=np.float64)
        g_upper = float(g_upper_grad @ np.array([C, B, A], dtype=np.float64))
        se_upper = math.sqrt(max(float(g_upper_grad @ (cov_cba @ g_upper_grad)), 1e-30))
        z_upper = g_upper / se_upper
        min_z = float(min(z_C, z_env, z_upper))
    else:
        g_upper_grad, g_upper, se_upper, z_upper, min_z = np.zeros(3, dtype=np.float64), float("inf"), 1.0, float("inf"), float(min(z_C, z_env))
    return {"is_massless": bool(is_massless), "z_C": float(z_C), "z_env": float(z_env), "z_upper": float(z_upper), "g_C": float(C), "g_env": float(g_env), "g_upper": float(g_upper), "se_C": float(se_C), "se_env": float(se_env), "se_upper": float(se_upper), "g_C_grad": g_C_grad, "g_env_grad": g_env_grad, "g_upper_grad": g_upper_grad, "min_z": min_z}


def _batch_cone_diagnostic_zscores(cba_all: np.ndarray, cov_stack: np.ndarray, q_mean: np.ndarray, w_mean: np.ndarray, m_l: np.ndarray) -> Tuple[np.ndarray, int, float]:
    """Delegate multi-cell cone diagnostic z-scores to ``nutmeg.theory.positivity_cone.cone_violation_zscores``."""
    if cba_all.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float64), 0, 0.0
    is_massless = (m_l * m_l) <= 1e-12 * np.maximum(q_mean * q_mean - w_mean * w_mean, 1e-12)
    info = cone_violation_zscores(torch.as_tensor(cba_all, dtype=torch.float64), torch.as_tensor(cov_stack, dtype=torch.float64), torch.as_tensor(q_mean, dtype=torch.float64), torch.as_tensor(w_mean, dtype=torch.float64), m_l=torch.as_tensor(np.where(is_massless, 0.0, m_l), dtype=torch.float64))
    cone_z = np.column_stack([-info["z_C"].detach().numpy(), -info["z_env"].detach().numpy(), np.where(is_massless, -info["z_upper"].detach().numpy(), np.inf)])
    min_per_cell = np.min(cone_z, axis=1)
    min_z = float(np.min(min_per_cell))
    return cone_z, int(np.sum(min_per_cell < -3.0)), (min_z if math.isfinite(min_z) else 0.0)


def compose_pool_event_weights(pool_measure: str, *, logp_cur: np.ndarray, logp_anchor: np.ndarray, ok: np.ndarray, sigma_tot_cur: Optional[float] = None, sigma_tot_anchor: float = 1.0, delta_rate_cur: Optional[np.ndarray] = None, delta_rate_anchor: Optional[np.ndarray] = None, flux_vals: Optional[np.ndarray] = None, q_e_vals: Optional[np.ndarray] = None, sigma_e_cur: Optional[np.ndarray] = None, clip_logw: float = 8.0) -> Tuple[np.ndarray, float, float]:
    """Compose unbiased Born event weights & cross-section scale via ``nutmeg.theory.born_basis.compose_born_weights``."""
    _ = delta_rate_anchor
    lp, lq = np.asarray(logp_cur, dtype=np.float64).reshape(-1), np.asarray(logp_anchor, dtype=np.float64).reshape(-1)
    m = np.asarray(ok, dtype=bool).reshape(-1) & np.isfinite(lp) & np.isfinite(lq)
    n_ev = lp.size
    if not np.any(m):
        return np.zeros(n_ev, dtype=np.float64), float(sigma_tot_anchor), 0.0
    mode = str(pool_measure).strip().lower()
    if mode == "flux_weighted":
        dl, bm = np.clip(lp[m] - lq[m], -clip_logw, clip_logw), None
        scale_fn = lambda dl_max, s_un: float(sigma_tot_anchor if sigma_tot_cur is None else sigma_tot_cur)
    elif mode == "native_free_s":
        if flux_vals is None:
            raise ValueError("native_free_s requires flux_vals = Phi(E_i)")
        d_cur = np.zeros(n_ev, dtype=np.float64) if delta_rate_cur is None else np.asarray(delta_rate_cur, dtype=np.float64).reshape(n_ev)
        dl = np.clip((lp[m] - lq[m]) + d_cur[m], -clip_logw, clip_logw)
        bm = torch.as_tensor(np.maximum(np.asarray(flux_vals, dtype=np.float64).reshape(n_ev)[m], 0.0), dtype=torch.float64)
        scale_fn = lambda dl_max, s_un: float(sigma_tot_anchor) * math.exp(dl_max) * (s_un / max(float(np.sum(m)), 1.0))
    elif mode == "fixed_e_grid":
        if flux_vals is None or q_e_vals is None or sigma_e_cur is None:
            raise ValueError("fixed_e_grid requires flux_vals, q_e_vals, and sigma_e_cur")
        dl = np.clip(lp[m] - lq[m], -clip_logw, clip_logw)
        bm = torch.as_tensor((np.maximum(np.asarray(flux_vals, dtype=np.float64).reshape(n_ev)[m], 0.0) / np.maximum(np.asarray(q_e_vals, dtype=np.float64).reshape(n_ev)[m], 1e-300)) * np.maximum(np.asarray(sigma_e_cur, dtype=np.float64).reshape(n_ev)[m], 0.0), dtype=torch.float64)
        scale_fn = lambda dl_max, s_un: math.exp(dl_max) * (s_un / max(float(np.sum(m)), 1.0))
    else:
        raise ValueError(f"Unknown pool_measure={pool_measure!r}")
    dl_max = float(np.max(dl))
    unnorm = compose_born_weights(log_r_cond=torch.as_tensor(dl - dl_max, dtype=torch.float64), base_measure_weight=bm, mode="shape_only", clip_logw=None).numpy()
    s_un = max(float(np.sum(unnorm)), 1e-300)
    w = np.zeros(n_ev, dtype=np.float64)
    w[m] = unnorm / s_un
    return w, scale_fn(dl_max, s_un), float((1.0 / max(float(np.sum(w[m] ** 2)), 1e-300)) / max(float(np.sum(m)), 1.0))


def _eval_robust_loss_and_grad(r: np.ndarray, lam: float, loss_shape: str, huber_delta: float, *, deadzone_tau: float = 0.0, al_mult: Optional[np.ndarray] = None, al_budget_z: float = 2.0, al_rho: float = 0.5, one_sided: bool = False) -> Tuple[float, np.ndarray]:
    if loss_shape == "quadratic":
        return 0.5 * float(lam) * float(r @ r), float(lam) * r
    d = max(float(huber_delta), 1e-6)
    if loss_shape == "huber" or (one_sided and loss_shape == "deadzone_huber"):
        ar = np.abs(r)
        return float(lam) * float(np.sum(np.where(ar <= d, 0.5 * r * r, d * (ar - 0.5 * d)))), float(lam) * np.where(ar <= d, r, d * np.sign(r))
    if loss_shape == "deadzone_huber":
        tau, ar = max(float(deadzone_tau), 0.0), np.abs(r)
        exc = np.maximum(ar - tau, 0.0) * np.sign(r)
        ae = np.abs(exc)
        return float(lam) * float(np.sum(np.where(ae <= d, 0.5 * exc * exc, d * (ae - 0.5 * d)))), float(lam) * np.where(ae <= d, exc, d * np.sign(exc)) * (ar > tau).astype(np.float64)
    if loss_shape == "augmented_lagrangian":
        ar = r if one_sided else np.abs(r)
        exc = np.maximum(ar - float(al_budget_z), 0.0) * (1.0 if one_sided else np.sign(r))
        ae = np.abs(exc)
        lv, gh = float(np.sum(np.where(ae <= d, 0.5 * exc * exc, d * (ae - 0.5 * d)))), np.where(ae <= d, exc, d * np.sign(exc))
        al_v = np.zeros_like(r) if al_mult is None else al_mult
        return float(lam) * (float(al_rho) * lv + float(al_v @ exc)), float(lam) * (float(al_rho) * gh + al_v) * (ar > float(al_budget_z)).astype(np.float64)
    raise ValueError(f"Unknown loss_shape={loss_shape!r}")


@dataclass
class BornCellGeometry:
    """Precomputed ``(|q|, omega, is_cc)`` cell & Legendre Born operators anchored on ``r_i = 1``."""

    channel: str
    spec: ChannelPhysicsSpec
    flux: FluxSpec
    k_max: int
    n_cells: int
    n_ev: int
    cell_q_center: np.ndarray
    cell_w_center: np.ndarray
    cell_q_mean: np.ndarray
    cell_w_mean: np.ndarray
    cell_m_l: np.ndarray
    cell_is_cc: np.ndarray
    cell_e_lo: np.ndarray
    cell_e_hi: np.ndarray
    cell_count: np.ndarray
    event_cell: np.ndarray
    event_pk: np.ndarray
    pi_perp_list: List[np.ndarray]
    sigma_perp_inv_sqrt_list: List[np.ndarray]
    sigma_perp_inv_list: List[np.ndarray]
    cba_map_list: List[np.ndarray]
    cba_cov_list: List[np.ndarray]
    hel_map_list: List[np.ndarray]
    hel_se_list: List[np.ndarray]
    hel_cov_list: List[np.ndarray]
    cell_event_indices: List[np.ndarray]
    cell_mass_anchor: np.ndarray
    cell_cba_anchor: np.ndarray
    cell_cone_se_anchor: np.ndarray
    cell_cone_normals_list: List[np.ndarray]
    cell_cone_se_list: List[np.ndarray]
    n_cone_facets: int
    n_born_dof: int
    sigma_tot_anchor: float


def build_born_cell_geometry(kin: Mapping[str, np.ndarray], channel: str, flux: FluxSpec, *, w0: Optional[np.ndarray] = None, sigma_tot_anchor: float = 1.0, k_max: int = 6, dq: float = 0.25, dw: float = 0.125, q_max: float = 2.5, w_max: float = 2.0, min_cell_events: int = 200, cc_only: bool = True, e_thr_safety: float = 1.05, min_e_span_ratio: float = 1.45, cov_ridge: float = 1e-4, p_cut: float = 0.0) -> BornCellGeometry:
    """Build flux-aware cell geometry & fresh-draw anchor covariance delegating primitives to ``nutmeg.theory``."""
    spec = get_channel_physics_spec(channel)
    e_nu, q_mag, omega, has_cc = np.asarray(kin["e_nu"], dtype=np.float64), np.asarray(kin["q_mag"], dtype=np.float64), np.asarray(kin["omega"], dtype=np.float64), np.asarray(kin["has_cc"], dtype=bool)
    n_ev = int(e_nu.size)
    if w0 is None:
        w_base = np.full(n_ev, 1.0 / max(n_ev, 1), dtype=np.float64)
    else:
        w_base = np.maximum(np.asarray(w0, dtype=np.float64).reshape(n_ev), 0.0)
        w_base = w_base / max(float(np.sum(w_base)), 1e-300)

    in_e = enforce_energy_support(e_nu, e_lo=flux.e_lo, e_hi=flux.e_hi, allow_high_e=bool(getattr(flux, "allow_high_e", False)))
    valid_ev = in_e & np.isfinite(q_mag) & np.isfinite(omega) & (q_mag > omega + 1e-4) & (q_mag < q_max) & (omega >= 0.0) & (omega < w_max) & (has_cc if cc_only else np.asarray(kin.get("has_lep", has_cc), dtype=bool))
    nq, nw = max(1, int(math.ceil(q_max / dq))), max(1, int(math.ceil(w_max / dw)))
    iq, iw = np.clip(np.floor(q_mag / dq).astype(np.int64), 0, nq - 1), np.clip(np.floor(omega / dw).astype(np.int64), 0, nw - 1)
    event_cell, event_pk = np.full(n_ev, -1, dtype=np.int64), np.zeros((n_ev, int(k_max) + 1), dtype=np.float64)
    cells: List[Dict[str, Any]] = []
    phi_int, sig_scale, n_eff_global = max(flux.integral(), 1e-300), float(sigma_tot_anchor), 1.0 / max(float(np.sum(w_base ** 2)), 1e-300)
    eye3_t, eta_hel = torch.eye(3, dtype=torch.float64), (-1.0 if spec.is_antineutrino else 1.0)

    for cc_flag in ([True] if cc_only else [True, False]):
        m_l = spec.lepton_mass_gev if cc_flag else 0.0
        for jq in range(nq):
            q_lo, q_hi = jq * dq, (jq + 1) * dq
            for jw in range(nw):
                w_lo, w_hi = jw * dw, (jw + 1) * dw
                if q_lo <= w_hi + 0.02:
                    continue
                e_thr = np.asarray(energy_floor(np.array([q_lo, q_hi, q_lo, q_hi]), np.array([w_lo, w_lo, w_hi, w_hi]), m_l, p_cut=p_cut, e_bank_min=flux.e_lo, allow_invalid=True), dtype=np.float64)
                e_lo_c, e_hi_c = max(float(e_thr_safety * np.max(e_thr)), flux.e_lo), float(flux.e_hi)
                if not math.isfinite(e_lo_c) or e_hi_c <= e_lo_c * float(min_e_span_ratio):
                    continue
                idx_c = np.flatnonzero(valid_ev & (has_cc == cc_flag) & (iq == jq) & (iw == jw) & (e_nu >= e_lo_c) & (e_nu < e_hi_c))
                if idx_c.size < int(min_cell_events):
                    continue
                e_nodes, w_nodes = flux.quadrature_nodes(e_lo_c, e_hi_c, n_quad=96)
                if e_nodes.size < 4 or float(np.sum(w_nodes)) <= 1e-300:
                    continue
                ln_lo, ln_hi = math.log(e_lo_c), math.log(e_hi_c)
                P_nodes = _legendre_poly_np(2.0 * (np.log(e_nodes) - ln_lo) / (ln_hi - ln_lo) - 1.0, int(k_max))
                D_mat = (P_nodes.T * w_nodes[None, :]) @ np.stack([np.ones_like(e_nodes), 1.0 / e_nodes, 1.0 / (e_nodes ** 2)], axis=1) / phi_int
                U_d, s_d, _ = np.linalg.svd(D_mat, full_matrices=True)
                if s_d.size < 3 or s_d[2] < 1e-10 * s_d[0] or U_d.shape[1] <= 3:
                    continue
                pi_perp, n_perp = U_d[:, 3:].T, int(U_d.shape[1] - 3)
                P_ev, w_c = _legendre_poly_np(2.0 * (np.log(e_nu[idx_c]) - ln_lo) / (ln_hi - ln_lo) - 1.0, int(k_max)), w_base[idx_c]
                wc_sum = max(float(np.sum(w_c)), 1e-300)
                q_mean_c, w_mean_c = float(np.sum(w_c * q_mag[idx_c]) / wc_sum), float(np.sum(w_c * omega[idx_c]) / wc_sum)
                if q_mean_c <= w_mean_c + 1e-4:
                    q_mean_c, w_mean_c = 0.5 * (q_lo + q_hi), 0.5 * (w_lo + w_hi)

                M0_c = sig_scale * (w_c @ P_ev)
                cov_raw = 0.5 * ((sig_scale ** 2) * ((P_ev * (w_c * w_c)[:, None]).T @ P_ev) + ((sig_scale ** 2) * ((P_ev * (w_c * w_c)[:, None]).T @ P_ev)).T)
                ev_m, U_m = np.linalg.eigh(0.5 * ((cov_raw - np.outer(M0_c, M0_c) / max(n_eff_global, 1.0)) + (cov_raw - np.outer(M0_c, M0_c) / max(n_eff_global, 1.0)).T))
                cov_M_reg = (U_m * np.maximum(ev_m, float(cov_ridge) * max(float(np.trace(cov_raw)) / float(k_max + 1), 1e-30))[None, :]) @ U_m.T
                cov_M_reg = 0.5 * (cov_M_reg + cov_M_reg.T)
                cov_perp = pi_perp @ cov_raw @ pi_perp.T
                ev_p, U_p = np.linalg.eigh(0.5 * (cov_perp + cov_perp.T) + float(cov_ridge) * max(float(np.trace(cov_perp)) / float(max(n_perp, 1)), 1e-30) * np.eye(n_perp))
                ev_p = np.maximum(ev_p, 1e-18 * max(float(np.max(ev_p)), 1e-30))
                sis_raw, si_raw = (U_p / np.sqrt(ev_p)[None, :]) @ U_p.T, (U_p / ev_p[None, :]) @ U_p.T
                sig_inv_sqrt, sig_inv = 0.5 * (sis_raw + sis_raw.T), 0.5 * (si_raw + si_raw.T)

                cho_M = sla.cho_factor(cov_M_reg, lower=True, check_finite=False)
                W_M_D = sla.cho_solve(cho_M, D_mat, check_finite=False)
                DtWD = D_mat.T @ W_M_D
                cho_cba = sla.cho_factor(0.5 * (DtWD + DtWD.T) + 1e-12 * np.eye(3), lower=True, check_finite=False)
                cba_cov = sla.cho_solve(cho_cba, np.eye(3), check_finite=False)
                cba_cov = 0.5 * (cba_cov + cba_cov.T)
                cba_map = sla.cho_solve(cho_cba, W_M_D.T, check_finite=False)
                cba0_c = cba_map @ M0_c
                cm0 = _exact_finite_ml_cone_margins_and_grads(cba0_c, cba_cov, q_mean_c, w_mean_c, float(m_l))
                se_fl = 0.25 * math.sqrt(max(float(cba_cov[2, 2]), 1e-30))
                facets_c = _build_cone_supporting_facets(q_mean_c, w_mean_c, float(m_l))
                se_facets_c = np.maximum(np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", facets_c, cba_cov, facets_c), 1e-30)), 1e-12)
                hel_map = cba_to_helicity(eye3_t, q_mean_c, w_mean_c, m_l=0.0, eta=eta_hel).T.numpy() @ cba_map
                hel_cov = 0.5 * (hel_map @ cov_M_reg @ hel_map.T + (hel_map @ cov_M_reg @ hel_map.T).T)
                event_cell[idx_c], event_pk[idx_c] = len(cells), P_ev
                cells.append({"qc": 0.5 * (q_lo + q_hi), "wc": 0.5 * (w_lo + w_hi), "qm": q_mean_c, "wm": w_mean_c, "ml": float(m_l), "cc": bool(cc_flag), "elo": e_lo_c, "ehi": e_hi_c, "cnt": int(idx_c.size), "pi": pi_perp, "sis": sig_inv_sqrt, "si": sig_inv, "cmap": cba_map, "ccov": cba_cov, "hmap": hel_map, "hse": np.sqrt(np.maximum(np.diag(hel_cov), 1e-30)), "hcov": hel_cov, "idx": idx_c, "m0": float(sig_scale * wc_sum), "cba0": cba0_c, "cse0": np.array([cm0["se_C"], max(cm0["se_env"], se_fl), max(cm0["se_upper"], se_fl)], dtype=np.float64), "fn": facets_c, "fse": se_facets_c})

    return BornCellGeometry(
        channel=channel, spec=spec, flux=flux, k_max=int(k_max), n_cells=len(cells), n_ev=n_ev,
        cell_q_center=np.asarray([c["qc"] for c in cells], dtype=np.float64), cell_w_center=np.asarray([c["wc"] for c in cells], dtype=np.float64),
        cell_q_mean=np.asarray([c["qm"] for c in cells], dtype=np.float64), cell_w_mean=np.asarray([c["wm"] for c in cells], dtype=np.float64),
        cell_m_l=np.asarray([c["ml"] for c in cells], dtype=np.float64), cell_is_cc=np.asarray([c["cc"] for c in cells], dtype=bool),
        cell_e_lo=np.asarray([c["elo"] for c in cells], dtype=np.float64), cell_e_hi=np.asarray([c["ehi"] for c in cells], dtype=np.float64),
        cell_count=np.asarray([c["cnt"] for c in cells], dtype=np.int64), event_cell=event_cell, event_pk=event_pk,
        pi_perp_list=[c["pi"] for c in cells], sigma_perp_inv_sqrt_list=[c["sis"] for c in cells], sigma_perp_inv_list=[c["si"] for c in cells],
        cba_map_list=[c["cmap"] for c in cells], cba_cov_list=[c["ccov"] for c in cells], hel_map_list=[c["hmap"] for c in cells],
        hel_se_list=[c["hse"] for c in cells], hel_cov_list=[c["hcov"] for c in cells], cell_event_indices=[c["idx"] for c in cells],
        cell_mass_anchor=np.asarray([c["m0"] for c in cells], dtype=np.float64),
        cell_cba_anchor=np.stack([c["cba0"] for c in cells], axis=0) if cells else np.zeros((0, 3), dtype=np.float64),
        cell_cone_se_anchor=np.stack([c["cse0"] for c in cells], axis=0) if cells else np.zeros((0, 3), dtype=np.float64),
        cell_cone_normals_list=[c["fn"] for c in cells], cell_cone_se_list=[c["fse"] for c in cells],
        n_cone_facets=int(sum(int(c["fn"].shape[0]) for c in cells)), n_born_dof=int(sum(int(c["pi"].shape[0]) for c in cells)), sigma_tot_anchor=sig_scale,
    )


def evaluate_born_and_cone_on_weights(geom: BornCellGeometry, w_events: np.ndarray, sigma_tot_scale: float, *, born_mode: str = "rate_coupled", use_cone: bool = True, lam_born: float = 1.0, lam_cone: float = 1.0, loss_shape: str = "quadratic", huber_delta: float = 3.0, born_deadzone_tau: float = 0.0, cone_margin: float = 0.0, al_multipliers_born: Optional[np.ndarray] = None, al_multipliers_cone: Optional[np.ndarray] = None, al_budget_z: float = 2.0, al_rho: float = 0.5, scale_invariant_cells: bool = True, want_grad: bool = True) -> Dict[str, Any]:
    """Differentiable evaluation of Full-Born Legendre + Exact Finite-``m_l`` PSD Cone penalties."""
    w = np.asarray(w_events, dtype=np.float64).reshape(geom.n_ev)
    S = float(sigma_tot_scale) if born_mode == "rate_coupled" else float(geom.sigma_tot_anchor)
    dP_dw = np.zeros(geom.n_ev, dtype=np.float64) if want_grad else None
    dP_dlog_sig, born_chi2_raw, born_pen, cone_chi2_raw, cone_pen, born_off, cone_off = 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0
    s_hel_all, cba_all = np.zeros((geom.n_cells, 3), dtype=np.float64), np.zeros((geom.n_cells, 3), dtype=np.float64)
    whitened_born_res, cone_hinge_z_list = [], []

    for c in range(geom.n_cells):
        idx_c = geom.cell_event_indices[c]
        P_c, wc = geom.event_pk[idx_c], w[idx_c]
        s_c = max(float(np.sum(wc)), 1e-300)
        m0_c, p_bar_c = (float(geom.cell_mass_anchor[c]), (wc @ P_c) / s_c) if scale_invariant_cells else (0.0, None)
        M_c = (m0_c * p_bar_c) if scale_invariant_cells else (S * (wc @ P_c))  # type: ignore[operator]
        pi_p = geom.pi_perp_list[c]
        n_p = int(pi_p.shape[0])
        z_born = geom.sigma_perp_inv_sqrt_list[c] @ (pi_p @ M_c)
        whitened_born_res.append(z_born)
        born_chi2_raw += float(z_born @ z_born)
        dP_dM = np.zeros_like(M_c)
        if float(lam_born) > 0.0 and born_mode != "none":
            al_b = None if al_multipliers_born is None else al_multipliers_born[born_off : born_off + n_p]
            bp_c, dz = _eval_robust_loss_and_grad(z_born, lam_born, loss_shape, huber_delta, deadzone_tau=born_deadzone_tau, al_mult=al_b, al_budget_z=al_budget_z, al_rho=al_rho)
            born_pen += bp_c
            dP_dM += pi_p.T @ (geom.sigma_perp_inv_sqrt_list[c].T @ dz)
        born_off += n_p

        cba_c = geom.cba_map_list[c] @ M_c
        cba_all[c], s_hel_all[c] = cba_c, geom.hel_map_list[c] @ M_c
        F_c, se_f = geom.cell_cone_normals_list[c], geom.cell_cone_se_list[c]
        k_f = int(F_c.shape[0])
        viol = np.maximum(-((F_c @ cba_c) / se_f + float(cone_margin)), 0.0)
        cone_hinge_z_list.append(viol)
        cone_chi2_raw += float(viol @ viol)
        if use_cone and float(lam_cone) > 0.0:
            al_c = None if al_multipliers_cone is None else al_multipliers_cone[cone_off : cone_off + k_f]
            cp_c, dviol = _eval_robust_loss_and_grad(viol, lam_cone, loss_shape, huber_delta, al_mult=al_c, al_budget_z=al_budget_z, al_rho=al_rho, one_sided=True)
            cone_pen += cp_c
            dP_dM += geom.cba_map_list[c].T @ (-((dviol * (viol > 0.0).astype(np.float64) / se_f) @ F_c))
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

    cov_stack = np.stack(geom.cba_cov_list, axis=0) if geom.n_cells > 0 else np.zeros((0, 3, 3), dtype=np.float64)
    cone_z_all, n_cone_viol_3s, min_cone_z = _batch_cone_diagnostic_zscores(cba_all, cov_stack, geom.cell_q_mean, geom.cell_w_mean, geom.cell_m_l)
    dof = max(int(geom.n_born_dof), 1)
    return {
        "penalty_total": float(born_pen + cone_pen), "penalty_born": float(born_pen), "penalty_cone": float(cone_pen), "dP_dw": dP_dw, "dP_dlog_sigma": float(dP_dlog_sig),
        "born_chi2": float(born_chi2_raw), "born_dof": int(geom.n_born_dof), "born_chi2_per_dof": float(born_chi2_raw / dof) if geom.n_born_dof > 0 else 0.0,
        "born_z_score": float((born_chi2_raw - float(geom.n_born_dof)) / math.sqrt(2.0 * float(dof))) if geom.n_born_dof > 0 else 0.0,
        "cone_chi2": float(cone_chi2_raw), "cone_n_cells": int(geom.n_cells), "cone_n_viol_3sigma": int(n_cone_viol_3s), "cone_min_z": float(min_cone_z),
        "cone_z": cone_z_all, "s_hel": s_hel_all, "cba": cba_all,
        "z_born_vec": np.concatenate(whitened_born_res) if whitened_born_res else np.zeros(0, dtype=np.float64),
        "cone_viol_vec": np.concatenate(cone_hinge_z_list) if cone_hinge_z_list else np.zeros(0, dtype=np.float64),
    }


def _pair_cell_operator(geom_a: BornCellGeometry, i: int, geom_b: BornCellGeometry, j: int, relation: str, *, extra_rel_slack: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
    cov_sum = geom_a.cba_cov_list[i] + geom_b.cba_cov_list[j]
    q_c, w_c = 0.5 * (float(geom_a.cell_q_mean[i]) + float(geom_b.cell_q_mean[j])), 0.5 * (float(geom_a.cell_w_mean[i]) + float(geom_b.cell_w_mean[j]))
    q2_c, c_scale = max(q_c * q_c - w_c * w_c, 0.04), max(0.5 * (abs(float(geom_a.cell_cba_anchor[i, 0])) + abs(float(geom_b.cell_cba_anchor[j, 0]))), 1e-8)
    if relation == "lfu":
        R_mat, m_max = np.eye(3, dtype=np.float64), max(float(geom_a.cell_m_l[i]), float(geom_b.cell_m_l[j]))
        ml_sl = float(extra_rel_slack) if extra_rel_slack is not None else min((m_max * m_max) / (q2_c + m_max * m_max), 0.30)
        slack_diag = np.array([0.01 * c_scale, ml_sl * q_c * c_scale, ml_sl * q_c * q_c * c_scale], dtype=np.float64)
    else:
        m_l = 0.5 * (float(geom_a.cell_m_l[i]) + float(geom_b.cell_m_l[j]))
        R_mat = np.array([[1.0, 0.0, 0.0], [0.0, w_c * (q2_c + m_l * m_l) / (2.0 * q2_c), 1.0]], dtype=np.float64)
        iso_sl = float(extra_rel_slack) if extra_rel_slack is not None else (max(abs(geom_a.spec.isospin_asym), abs(geom_b.spec.isospin_asym)) + 0.01)
        slack_diag = np.array([iso_sl * c_scale, iso_sl * (q_c * q_c) * c_scale], dtype=np.float64)
    cov_r = R_mat @ cov_sum @ R_mat.T + np.diag(slack_diag ** 2)
    ev_c, U_c = np.linalg.eigh(0.5 * (cov_r + cov_r.T))
    return R_mat, (U_c / np.sqrt(np.maximum(ev_c, 1e-18 * max(float(np.max(ev_c)), 1e-30)))[None, :]) @ U_c.T


def evaluate_multichan_pair_priors(geom_a: BornCellGeometry, w_a: np.ndarray, sigma_a: float, geom_b: BornCellGeometry, w_b: np.ndarray, sigma_b: float, *, relation: str, lam: float = 1.0, loss_shape: str = "huber", huber_delta: float = 3.5, extra_rel_slack: Optional[float] = None, anchor_paired: bool = False, want_grad: bool = True) -> Dict[str, Any]:
    if relation not in ("lfu", "charge_sym"):
        raise ValueError(f"Unknown relation={relation!r}")
    key_b = {(round(float(geom_b.cell_q_center[j]), 4), round(float(geom_b.cell_w_center[j]), 4), bool(geom_b.cell_is_cc[j])): j for j in range(geom_b.n_cells)}
    wa, wb, Sa, Sb = np.asarray(w_a, dtype=np.float64).reshape(geom_a.n_ev), np.asarray(w_b, dtype=np.float64).reshape(geom_b.n_ev), float(sigma_a), float(sigma_b)
    dP_dwa, dP_dwb = (np.zeros(geom_a.n_ev, dtype=np.float64) if want_grad else None), (np.zeros(geom_b.n_ev, dtype=np.float64) if want_grad else None)
    dP_dlog_sa, dP_dlog_sb, chi2_raw, pen_val, n_matched, dof_tot = 0.0, 0.0, 0.0, 0.0, 0, 0
    eff_shape = "quadratic" if loss_shape == "quadratic" else "huber"

    for i in range(geom_a.n_cells):
        k = (round(float(geom_a.cell_q_center[i]), 4), round(float(geom_a.cell_w_center[i]), 4), bool(geom_a.cell_is_cc[i]))
        if k not in key_b:
            continue
        j, n_matched = key_b[k], n_matched + 1
        idx_a, idx_b = geom_a.cell_event_indices[i], geom_b.cell_event_indices[j]
        Ma, Mb = Sa * (wa[idx_a] @ geom_a.event_pk[idx_a]), Sb * (wb[idx_b] @ geom_b.event_pk[idx_b])
        cba_da = (geom_a.cba_map_list[i] @ Ma) - (geom_a.cell_cba_anchor[i] if anchor_paired else 0.0)
        cba_db = (geom_b.cba_map_list[j] @ Mb) - (geom_b.cell_cba_anchor[j] if anchor_paired else 0.0)
        R_mat, L_inv = _pair_cell_operator(geom_a, i, geom_b, j, relation, extra_rel_slack=extra_rel_slack)
        dof_tot += int(R_mat.shape[0])
        z_diff = L_inv @ (R_mat @ (cba_da - cba_db))
        chi2_raw += float(z_diff @ z_diff)
        if float(lam) > 0.0:
            pv, dz = _eval_robust_loss_and_grad(z_diff, lam, eff_shape, huber_delta)
            pen_val += pv
            if want_grad:
                assert dP_dwa is not None and dP_dwb is not None
                d_cba = R_mat.T @ (L_inv.T @ dz)
                dMa, dMb = geom_a.cba_map_list[i].T @ d_cba, -(geom_b.cba_map_list[j].T @ d_cba)
                dP_dwa[idx_a] += Sa * (geom_a.event_pk[idx_a] @ dMa)
                dP_dwb[idx_b] += Sb * (geom_b.event_pk[idx_b] @ dMb)
                dP_dlog_sa, dP_dlog_sb = dP_dlog_sa + float(dMa @ Ma), dP_dlog_sb + float(dMb @ Mb)

    z_glob = (chi2_raw - float(dof_tot)) / math.sqrt(2.0 * max(float(dof_tot), 1.0)) if dof_tot > 0 else 0.0
    return {"relation": relation, "channels": (geom_a.channel, geom_b.channel), "penalty": float(pen_val), "chi2": float(chi2_raw), "dof": int(dof_tot), "chi2_per_dof": float(chi2_raw / max(dof_tot, 1)) if dof_tot > 0 else 0.0, "z_score": float(z_glob), "n_matched_cells": int(n_matched), "dP_dwa": dP_dwa, "dP_dwb": dP_dwb, "dP_dlog_sa": float(dP_dlog_sa), "dP_dlog_sb": float(dP_dlog_sb)}


def evaluate_azimuthal_n3_penalty(kin: Mapping[str, np.ndarray], w_events: np.ndarray, *, w0: Optional[np.ndarray] = None, lam_az: float = 1.0, harmonics: Tuple[int, ...] = (3, 4), want_grad: bool = True) -> Dict[str, Any]:
    phi, w = np.asarray(kin["phi_q"], dtype=np.float64), np.asarray(w_events, dtype=np.float64).reshape(-1)
    ok, n_ev = np.asarray(kin["has_cc"], dtype=bool) & np.isfinite(phi), w.size
    wb = np.full(n_ev, 1.0 / max(n_ev, 1), dtype=np.float64) if w0 is None else np.asarray(w0, dtype=np.float64).reshape(-1)
    dP_dw = np.zeros(n_ev, dtype=np.float64) if want_grad else None
    if int(np.sum(ok)) < 50:
        return {"penalty": 0.0, "chi2": 0.0, "dof": 0, "z_score": 0.0, "dP_dw": dP_dw, "moments": {}}
    w_ok, phi_ok = w[ok], phi[ok]
    s_ok, wb_ok = max(float(np.sum(w_ok)), 1e-300), wb[ok] / max(float(np.sum(wb[ok])), 1e-300)
    chi2, pen, dof, moments = 0.0, 0.0, 0, {}
    for n in harmonics:
        for trig_name, fn in ((f"cos{n}", np.cos), (f"sin{n}", np.sin)):
            f_v = fn(float(n) * phi_ok)
            mu, var0 = float(np.sum(w_ok * f_v)) / s_ok, max(float(np.sum((wb_ok ** 2) * (f_v ** 2))), 1e-18)
            z = mu / math.sqrt(var0)
            moments[trig_name], chi2, dof = z, chi2 + z * z, dof + 1
            if float(lam_az) > 0.0:
                pen += 0.5 * float(lam_az) * z * z
                if want_grad:
                    assert dP_dw is not None
                    dP_dw[ok] += float(lam_az) * (z / math.sqrt(var0)) * (f_v - mu) / s_ok
    return {"penalty": float(pen), "chi2": float(chi2), "dof": int(dof), "z_score": float((chi2 - dof) / math.sqrt(2.0 * max(dof, 1))), "dP_dw": dP_dw, "moments": moments}


def _gather_ragged_row0(d: Mapping[str, Any], max_slots: int = 33) -> Dict[str, Any]:
    """Extract padded single-event row 0 from an ``ar_mix_*.pt`` ragged shard dict without ``fastsc``."""
    if "slot_mask" in d or "n" not in d or "off" not in d:
        return {k: (v[:1].cpu() if torch.is_tensor(v) and v.ndim >= 1 else v) for k, v in d.items()}
    n0, off0 = int(d["n"][0].item()), int(d["off"][0].item())
    m_eff = max(int(max_slots), n0)
    ar = torch.arange(m_eff, dtype=torch.long)
    valid = ar < n0
    pos, skip = torch.where(valid, off0 + ar, torch.zeros_like(ar)), {"n", "off", "meta", "props_ids", "props"}
    out: Dict[str, Any] = {k: v[0:1].cpu() for k, v in d.items() if k not in _RAGGED_SLOT_KEYS and k not in skip and torch.is_tensor(v)}
    for k in _RAGGED_SLOT_KEYS:
        if k in d and torch.is_tensor(d[k]):
            g = d[k].cpu()[pos].unsqueeze(0)
            out[k] = torch.where(valid.view(1, m_eff, *([1] * (g.ndim - 2))), g, torch.zeros((), dtype=g.dtype))
    out["slot_mask"] = valid.unsqueeze(0)
    if "initial_properties" not in out and "props_ids" in d and "props" in d:
        ids, props_src = d["props_ids"].cpu().long(), d["props"].cpu()
        props = torch.zeros((int(ids.max().item()) + 1, props_src.shape[-1]), dtype=props_src.dtype)
        props[ids] = props_src
        out["initial_properties"] = props[out["initial_species_id"].long()]
    return out


def _to_device_tree(obj: Any, device: Any) -> Any:
    if torch.is_tensor(obj):
        return obj.to(device)
    if isinstance(obj, Mapping):
        return {k: _to_device_tree(v, device) for k, v in obj.items()}
    return tuple(_to_device_tree(v, device) for v in obj) if isinstance(obj, tuple) else ([_to_device_tree(v, device) for v in obj] if isinstance(obj, list) else obj)


def _rows_with_s(rows: Mapping[str, Any], s: torch.Tensor, kmag_fn: Any = None, scalar_fn: Any = None) -> Dict[str, Any]:
    r, p, pi = dict(rows), rows["initial_p4"].double().clone(), rows["projectile_index"].long()
    ar = torch.arange(len(p), device=p.device)
    tgt = 1 - pi
    if float(p[ar, tgt, 1:].abs().max().item()) != 0.0:
        raise ValueError("free s requires the target particle at rest")
    m2 = (p[ar, tgt, 0].square() - p[ar, tgt, 1:].square().sum(-1)).clamp_min(0.0).sqrt()
    m1 = (p[ar, pi, 0].square() - p[ar, pi, 1:].square().sum(-1)).clamp_min(0.0).sqrt()
    e_beam = (s.double().to(p.device) - m1.square() - m2.square()) / (2.0 * m2)
    p[ar, pi, 0] = e_beam
    p[ar, pi, 1:] = (e_beam.square() - m1.square()).clamp_min(0.0).sqrt()[:, None] * (p[ar, pi, 1:] / p[ar, pi, 1:].norm(dim=-1, keepdim=True).clamp_min(1e-300))
    r["initial_p4"] = p.to(rows["initial_p4"].dtype)
    pf = r["initial_p4"].double()
    beam, p_tot = pf[ar, pi], pf.sum(1)
    w_tot = (p_tot[:, 0].square() - p_tot[:, 1:].square().sum(-1)).clamp_min(0.0).sqrt()
    r["beam"], r["P"], r["W"] = beam.to(rows["beam"].dtype), p_tot.to(rows["P"].dtype), w_tot.to(rows["W"].dtype)
    r["kmag"] = (((beam[:, 0] * p_tot[:, 0] - (beam[:, 1:] * p_tot[:, 1:]).sum(-1)) / w_tot) if kmag_fn is None else kmag_fn(beam, p_tot, w_tot)).to(rows["kmag"].dtype)
    r["scalars"] = (torch.stack((pf[ar, pi, 0].clamp_min(1e-6).log(), w_tot.clamp_min(1e-6).log()), dim=-1).float() if scalar_fn is None else scalar_fn(pf[ar, pi, 0], w_tot)).to(rows["scalars"].dtype)
    return r


def _cm_to_lab(p_cm: torch.Tensor, p_sys: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    w_m = (p_sys[:, 0].square() - p_sys[:, 1:].square().sum(-1)).clamp_min(1e-30).sqrt()
    rot = torch.cat((p_cm[..., :1], torch.einsum("bij,bkj->bki", basis, p_cm[..., 1:])), dim=-1)
    g, gb, eye = p_sys[:, 0] / w_m, p_sys[:, 1:] / w_m[:, None], torch.eye(3, device=p_sys.device, dtype=p_sys.dtype).expand(len(p_sys), 3, 3)
    boost = torch.cat((torch.cat((g[:, None], gb), -1)[:, None, :], torch.cat((gb[:, :, None], eye + gb[:, :, None] * gb[:, None, :] / (1.0 + g)[:, None, None]), -1)), dim=1)
    return torch.einsum("bij,bkj->bki", boost, rot)


def _signed_mass_margin(p: torch.Tensor, floor: torch.Tensor) -> torch.Tensor:
    vals = torch.cat((p, floor[:, None]), dim=1)
    sq, sp = vals.square(), (2 ** 27 + 1.0) * vals
    hi = sp - (sp - vals)
    lo = vals - hi
    res = ((hi.square() - sq) + 2.0 * hi * lo) + lo.square()
    tot, err = sq[:, 0].clone(), res[:, 0].clone()
    for j in range(1, vals.shape[1]):
        it = -sq[:, j]
        rnd = tot + it
        oth = rnd - tot
        err, tot = err + (((tot - (rnd - oth)) + (it - oth)) - res[:, j]), rnd
    return tot + err


@contextlib.contextmanager
def _nan_safe_multinomial() -> Iterator[None]:
    orig = torch.multinomial

    def _safe(probs: torch.Tensor, num_samples: int, replacement: bool = False, *, generator: Any = None, out: Any = None) -> torch.Tensor:
        bad = (~torch.isfinite(probs)) | (probs < 0)
        if bad.any() or (probs.sum(-1) <= 0).any():
            p = torch.where(bad, torch.zeros_like(probs), probs)
            return orig(torch.where(p.sum(-1, keepdim=True) <= 0, torch.ones_like(p), p), num_samples, replacement=replacement, generator=generator, out=out)
        return orig(probs, num_samples, replacement=replacement, generator=generator, out=out)

    torch.multinomial = _safe
    try:
        yield
    finally:
        torch.multinomial = orig


@torch.no_grad()
def sample_channel_events_for_theory(
    m: Mapping[str, Any], channel: str, template_row: Mapping[str, torch.Tensor], e_nu_gev: np.ndarray,
    z_vec: np.ndarray, device: Any, *, seed: int = 20261204, chunk: int = 16384, keep_scoring_rows: bool = False,
) -> Dict[str, Any]:
    """Generate unweighted M2 events at incoming energies ``e_nu_gev`` via ``nutmeg.m2.{fast_inference,kinematics}``."""
    from nutmeg.m2.fast_inference import (
        DEFAULT_K_MAX_SLOTS,
        sample_k_bucketed_multichan,
        tf32_sampling_ctx,
    )
    from nutmeg.m2.kinematics import (
        build_sampled_rows_multichan,
        k_compile_policy,
        set_lepton_chart,
    )

    c, k, context, zmap, k_trainer, ucat = m["c"], m["k"], m["context"], m["zmap"], m["k_trainer"], m["ucat"]
    tbl, zdim, ndial = c.reactions[channel], int(zmap.zdim), int(getattr(zmap, "ndial", 0))
    z_cpu, dev = torch.as_tensor(z_vec, dtype=torch.float32).view(zdim).cpu(), torch.device(device)
    set_lepton_chart(ucat, channel, dev)
    proxy_tbl, pdg_tbl, q_tbl, init_q = ucat["proxy_class"].to(dev).long(), ucat["pdg"].to(dev).long(), ucat["q"].to(dev).long(), tbl.init_tensor.to(dev)
    m_tgt, e_lo_m, e_hi_m = float(tbl.target_mass), float(m["e_lo"]), float(m["e_hi"])
    tmpl_m = int(template_row["slot_mask"].shape[1]) if ("slot_mask" in template_row and torch.is_tensor(template_row["slot_mask"]) and template_row["slot_mask"].ndim >= 2) else 33
    mg, n_req = max(int(getattr(tbl, "slot_cap", 33)), tmpl_m), int(len(e_nu_gev))
    p4_p, pdg_p, mask_p, init_p, rem_m_p, rem_f_p, var_p, kept_p, sc_chunks = [], [], [], [], [], [], [], [], []
    n_c_dead, n_k_fail, max_lab_close, max_on_shell = 0, 0, 0.0, 0.0
    slot_keys = ("classes", "slot_mask", "modes", "variable", "fixed_mass", "fixed_mass64", "mass_lower", "reference", "p", "p_true")
    keep_keys = ("P", "W", "basis", "beam", "initial_mask", "initial_masses", "initial_p4", "initial_pdg", "initial_species_id", "kmag", "lep_ok", "lep_slot", "projectile_index", "scalars", "classes", "slot_mask", "modes", "variable", "fixed_mass", "fixed_mass64", "mass_lower", "reference")

    with tf32_sampling_ctx(), k_compile_policy(k, eager=True):
        for off in range(0, n_req, int(chunk)):
            end = min(off + int(chunk), n_req)
            b = end - off
            base = {kk: (vv.repeat(b, *([1] * (vv.ndim - 1))).clone() if torch.is_tensor(vv) and vv.ndim >= 1 and vv.shape[0] == 1 else vv) for kk, vv in template_row.items()}
            e_arr = np.clip(np.asarray(e_nu_gev[off:end], dtype=np.float64), e_lo_m + 1e-5, e_hi_m - 1e-5)
            rows_cpu = _rows_with_s(base, torch.tensor(m_tgt * m_tgt + 2.0 * m_tgt * e_arr, dtype=np.float64), m.get("kmag_fn"), m.get("scalar_fn"))
            rows_cpu.update(zp_world=torch.full((b,), -1, dtype=torch.long), zp_dial=torch.zeros((b, 1, ndial), dtype=torch.float32), zp_free=z_cpu.view(1, 1, zdim).float().expand(b, 1, zdim).contiguous(), zp_sfac=torch.zeros((b,), dtype=torch.float64))
            rows_d = _to_device_tree(rows_cpu, dev)
            bsz, idx_c = int(len(rows_d["W"])), torch.arange(off, end, device=dev, dtype=torch.long)
            ip4 = rows_d["initial_p4"].double()
            p_in = (ip4 * rows_d["initial_mask"].bool()[..., None]).sum(1) if "initial_mask" in rows_d else ip4.sum(1)
            init_d = {"sid": rows_d["initial_species_id"].long(), "mass": (ip4[..., 0].square() - ip4[..., 1:].square().sum(-1)).clamp_min(0.0).sqrt(), "s": p_in[:, 0].square() - p_in[:, 1:].square().sum(-1), "W": rows_d["W"].double(), "zp_world": rows_d["zp_world"], "zp_dial": rows_d["zp_dial"], "zp_free": rows_d["zp_free"]}
            with c.reaction(channel):
                top = c.sample(init_d, torch.Generator(device=dev).manual_seed(int(seed) + off * 17 + 3), free_s=False)
            c_dead = top["dead"].bool()
            n_c_dead += int(c_dead.sum().item())
            live = (~c_dead).nonzero().flatten()
            if len(live) == 0:
                continue
            idx_c = idx_c[live]
            phys_d = build_sampled_rows_multichan(tbl, ucat, channel, {kk: vv[live] for kk, vv in rows_d.items() if torch.is_tensor(vv) and vv.ndim and len(vv) == bsz}, {kk: vv[live] for kk, vv in top.items() if torch.is_tensor(vv) and vv.ndim and len(vv) == bsz}, Mg=mg)
            n_slots, mask_d = phys_d["slot_mask"].sum(1), phys_d["slot_mask"].bool()
            good_n = (n_slots >= 2) & ((phys_d["W"].double() - (torch.where(phys_d["variable"].bool(), phys_d["mass_lower"].double(), phys_d["fixed_mass64"].double()) * mask_d.double()).sum(1)) > 1e-5)
            if not bool(good_n.all()):
                n_c_dead += int((~good_n).sum().item())
                keep_g = good_n.nonzero().flatten()
                phys_d = {kk: vv[keep_g] for kk, vv in phys_d.items() if torch.is_tensor(vv) and vv.ndim and len(vv) == len(n_slots)}
                n_slots, idx_c = n_slots[keep_g], idx_c[keep_g]
            if len(n_slots) == 0:
                continue

            phys_m, p_cm, st, m_max = sample_k_bucketed_multichan(k, k_trainer, context, zmap, channel, tbl, phys_d, n_slots, proxy_tbl, device=dev, seed_base=int(seed) + off * 31 + 100, slot_keys=slot_keys, max_slots=DEFAULT_K_MAX_SLOTS, nan_safe_ctx=_nan_safe_multinomial)
            physical_cls, mask = phys_m["classes"].long(), phys_m["slot_mask"].bool()
            b_cur, n, a, perm = int(len(p_cm)), mask.sum(1), torch.arange(len(p_cm), device=dev), st["c63_perm"].long()
            safe = perm.clamp(0, m_max - 1)
            cls = physical_cls.gather(1, safe)
            roster = (perm.sort(1).values == torch.arange(m_max, device=dev)[None].expand(b_cur, m_max)).all(1) & (perm[a, n - 1] == n - 1) & ((proxy_tbl[cls] == st["c63_cls"].long()) | ~mask).all(1)
            fixed, var_all, floor_all = phys_m["fixed_mass64"].gather(1, safe).double(), phys_m["variable"].gather(1, safe).bool(), phys_m["mass_lower"].gather(1, safe).double()
            remm, var_last, floor_last = p_cm[a, n - 1].double(), var_all[a, n - 1], floor_all[a, n - 1]
            shell_max = (p_cm[..., 0].double().square() - p_cm[..., 1:].double().square().sum(2) - fixed.square()).abs().masked_fill(~mask | var_all, 0.0).amax(1)
            cm_res = p_cm.double().masked_fill(~mask[..., None], 0.0).sum(1)
            cm_res[:, 0] -= phys_m["W"].double()
            p_lab = _cm_to_lab(p_cm.double(), phys_m["P"].double(), phys_m["basis"].double()).masked_fill(~mask[..., None], 0.0)
            lab_close = (p_lab.sum(1) - phys_m["initial_p4"].double().sum(1)).abs().amax(1)
            fail = st["fail"].bool() | (~(torch.isfinite(p_cm).all(2) | ~mask).all(1)) | (~roster) | (~((~var_last | (_signed_mass_margin(remm, floor_last) > 0)) & (remm[:, 0] > 0))) | (~((p_cm[..., 0] > 0) | ~mask).all(1)) | (~(shell_max <= 2e-6)) | (~((q_tbl[cls] * mask[..., None]).sum(1) == init_q[None]).all(1)) | (~(cm_res.abs().amax(1) <= 1e-6)) | (~(lab_close <= 1e-6)) | (~((p_lab[..., 0] > 0) | ~mask).all(1)) | (st["vm_exhausted"] > 0)
            n_k_fail += int(fail.sum().item())
            valid = (~fail).nonzero().flatten()
            if len(valid) == 0:
                continue
            max_lab_close, max_on_shell = max(max_lab_close, float(lab_close[valid].max().item())), max(max_on_shell, float(shell_max[valid].max().item()))
            rem_p4 = remm[valid]
            p4_p.append(p_lab[valid].cpu().numpy())
            pdg_p.append(pdg_tbl[cls].masked_fill(~mask, 0)[valid].cpu().numpy())
            mask_p.append(mask[valid].cpu().numpy())
            init_p.append(phys_m["initial_p4"][valid].double().cpu().numpy())
            rem_m_p.append(torch.sqrt((rem_p4[:, 0].square() - rem_p4[:, 1:].square().sum(1)).clamp_min(0.0)).cpu().numpy())
            rem_f_p.append(torch.where(var_last[valid], floor_last[valid], fixed[a, n - 1][valid]).cpu().numpy())
            var_p.append(var_last[valid].cpu().numpy())
            kept_p.append(idx_c[valid].cpu().numpy())
            if keep_scoring_rows:
                p_cm_v, perm_v = p_cm[valid].double(), safe[valid]
                p_canon = torch.zeros_like(p_cm_v).scatter_(1, perm_v.unsqueeze(-1).expand_as(p_cm_v), p_cm_v)
                packed = {kk: (torch.cat((t, torch.zeros((t.shape[0], mg - t.shape[1], *t.shape[2:]), dtype=t.dtype)), dim=1) if (kk in slot_keys and t.ndim >= 2 and t.shape[1] < mg) else t) for kk in keep_keys for t in (phys_m[kk][valid].detach().cpu(),)}
                pc, p63, pm = p_canon.detach().cpu(), p_cm_v.detach().cpu(), perm_v.detach().cpu().long()
                if pc.shape[1] < mg:
                    pad_p = torch.zeros((pc.shape[0], mg - pc.shape[1], 4), dtype=pc.dtype)
                    pc, p63, pm = torch.cat((pc, pad_p), dim=1), torch.cat((p63, pad_p.clone()), dim=1), torch.cat((pm, torch.arange(pm.shape[1], mg, dtype=torch.long)[None, :].expand(pm.shape[0], -1)), dim=1)
                packed.update(p=pc, p_c63=p63, c63_perm=pm)
                sc_chunks.append(packed)

    if not init_p:
        out_e: Dict[str, Any] = {"p4_lab": np.zeros((0, 0, 4)), "pdg": np.zeros((0, 0), dtype=np.int64), "slot_mask": np.zeros((0, 0), dtype=bool), "initial_p4": np.zeros((0, 2, 4)), "rem_mass": np.zeros(0), "rem_floor": np.zeros(0), "rem_variable": np.zeros(0, dtype=bool), "kept_indices": np.zeros(0, dtype=np.int64), "n_requested": n_req, "n_valid": 0, "n_c_dead": n_c_dead, "n_k_fail": n_k_fail, "max_lab_closure_GeV": 0.0, "max_on_shell_GeV2": 0.0}
        if keep_scoring_rows:
            out_e["scoring_rows"] = {}
        return out_e

    def _pad_cat(xs: List[np.ndarray], fill: Any = 0) -> np.ndarray:
        mm = max(x.shape[1] for x in xs)
        return np.concatenate([np.pad(x, [(0, 0), (0, mm - x.shape[1])] + [(0, 0)] * (x.ndim - 2), constant_values=fill) if x.shape[1] < mm else x for x in xs], axis=0)

    out: Dict[str, Any] = {"p4_lab": _pad_cat(p4_p, 0.0), "pdg": _pad_cat(pdg_p, 0), "slot_mask": _pad_cat(mask_p, False), "initial_p4": np.concatenate(init_p, axis=0), "rem_mass": np.concatenate(rem_m_p, axis=0), "rem_floor": np.concatenate(rem_f_p, axis=0), "rem_variable": np.concatenate(var_p, axis=0), "kept_indices": np.concatenate(kept_p, axis=0).astype(np.int64, copy=False), "n_requested": n_req, "n_valid": int(sum(len(x) for x in init_p)), "n_c_dead": n_c_dead, "n_k_fail": n_k_fail, "max_lab_closure_GeV": max_lab_close, "max_on_shell_GeV2": max_on_shell}
    if keep_scoring_rows:
        out["scoring_rows"] = {kk: torch.cat([cd[kk] for cd in sc_chunks], dim=0) for kk in sc_chunks[0]}
    return out
