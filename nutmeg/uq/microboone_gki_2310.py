"""MicroBooNE arXiv:2310.06082 / Phys. Rev. D 109, 092007 (CC1p0pi GKI on 40Ar) Evaluator.

Implements the exact truth-level CC1p0pi signal selection, Generalized Kinematic
Imbalance (GKI) observables, BNB flux spectrum loading, Wiener-SVD additional
smearing (``A_C``), full experimental covariance scoring, and ``ExperimentBlockSpec``
export for:

    P. Abratenko et al. (MicroBooNE Collaboration),
    "Measurement of nuclear effects in neutrino-argon interactions using
    generalized kinematic imbalance variables with the MicroBooNE detector",
    Phys. Rev. D 109, 092007 (2024), arXiv:2310.06082.

Verified DataRelease.root conventions:
  - 7 single-differential observables (``DeltaPn``, ``DeltaAlpha3Dq``, ``DeltaPhi3D``,
    ``DeltaPnPar``, ``DeltaPnPerp``, ``DeltaPnPerpx``, ``DeltaPnPerpy``):
      * ``TotalUnc_<name>`` is already divided by bin width (``10^{-38} cm^2 / Ar / unit``).
      * ``Cov_<name>`` is already divided by ``width_i * width_j`` (verified
        ``sqrt(diag(Cov_<name>)) == TotalUnc_<name>.errors()`` to ``< 3e-16``).
      * ``Ac_<name>`` maps bin-integrated truth cross sections (``10^{-38} cm^2 / Ar``)
        into regularized bin-integrated space; divide by bin widths afterwards to obtain
        differential predictions: ``y_pred = (Ac @ sigma_bin_int) / widths``.
  - 2 double-differential serialized observables (``SerialDeltaPn_DeltaAlpha3Dq``,
    ``SerialDeltaAlpha3Dq_DeltaPn``):
      * ``TotalUnc_Serial*`` and ``Cov_Serial*`` in ``DataRelease.root`` are stored
        bin-integrated (``10^{-38} cm^2 / Ar`` and ``10^{-76} cm^4 / Ar^2``); dividing
        both by ``bin_area = width * slice_width`` recovers the ``XSec_DataRelease.tex``
        double-differential values with invariant ``chi2``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from nutmeg.uq.external_ch_experiments import (
    NormShapeBlockTransform,
    _indicator_from_bin_ids,
    _resolve_beam_unit,
    build_norm_shape_block_transform,
    build_wphys_nsbd_from_var_d,
    compute_shared_event_kish_cov,
    corr_spd_projection,
    whitened_quad_nll_and_coverage,
)
from nutmeg.uq.joint_rate_shape import ExperimentBlockSpec
from nutmeg.uq.microboone_2609_40237 import (
    MUON_PDG,
    PROTON_MASS_GEV,
    PROTON_PDG,
    BNBFluxSpectrum,
    is_meson_pdg_array,
)

# Physical constants & CC1p0pi signal-definition cuts (arXiv:2301.03706 / PRD 109, 092007)
ARGON_REMOVAL_ENERGY_GEV: float = 0.0309  # 30.9 MeV (Bodek & Cai 2019, PRD 109 Eq. 4)
CHARGED_PION_PDG: int = 211
PI0_PDG: int = 111
MUON_P_MIN_GEV: float = 0.10
MUON_P_MAX_GEV: float = 1.20
PROTON_P_MIN_GEV: float = 0.30
PROTON_P_MAX_GEV: float = 1.00
CHARGED_PION_VETO_P_GEV: float = 0.070

GKI_1D_OBSERVABLES: Tuple[str, ...] = (
    "DeltaPn",
    "DeltaAlpha3Dq",
    "DeltaPhi3D",
    "DeltaPnPar",
    "DeltaPnPerp",
    "DeltaPnPerpx",
    "DeltaPnPerpy",
)
GKI_2D_SERIAL_OBSERVABLES: Tuple[str, ...] = (
    "SerialDeltaPn_DeltaAlpha3Dq",
    "SerialDeltaAlpha3Dq_DeltaPn",
)
GKI_ALL_OBSERVABLES: Tuple[str, ...] = GKI_1D_OBSERVABLES + GKI_2D_SERIAL_OBSERVABLES

GKI_OBSERVABLE_META: Dict[str, Tuple[str, str]] = {
    "DeltaPn": (r"$p_n$ [GeV/$c$]", "1e-38 cm^2 / (GeV/c) / Ar"),
    "DeltaAlpha3Dq": (r"$\alpha_{3D}$ [deg]", "1e-38 cm^2 / deg / Ar"),
    "DeltaPhi3D": (r"$\phi_{3D}$ [deg]", "1e-38 cm^2 / deg / Ar"),
    "DeltaPnPar": (r"$p_{n\parallel}$ [GeV/$c$]", "1e-38 cm^2 / (GeV/c) / Ar"),
    "DeltaPnPerp": (r"$p_{n\perp}$ [GeV/$c$]", "1e-38 cm^2 / (GeV/c) / Ar"),
    "DeltaPnPerpx": (r"$p_{n\perp,x}$ [GeV/$c$]", "1e-38 cm^2 / (GeV/c) / Ar"),
    "DeltaPnPerpy": (r"$p_{n\perp,y}$ [GeV/$c$]", "1e-38 cm^2 / (GeV/c) / Ar"),
    "SerialDeltaPn_DeltaAlpha3Dq": (
        r"$(p_n, \alpha_{3D})$ bin",
        "1e-38 cm^2 / (GeV/c * deg) / Ar",
    ),
    "SerialDeltaAlpha3Dq_DeltaPn": (
        r"$(\alpha_{3D}, p_n)$ bin",
        "1e-38 cm^2 / (deg * GeV/c) / Ar",
    ),
}

# Published PRD 109, 092007 chi2 / ndf benchmarks (from paper Figures 29-40)
GKI_PUBLISHED_CHI2_REFS: Dict[str, Dict[str, float]] = {
    "DeltaPn": {
        "ndof": 10,
        "G21": 5.8,
        "G18T": 13.1,
        "G18": 22.4,
        "NuWro": 27.5,
        "GiBUU": 29.1,
        "NEUT": 42.1,
        "Gv2": 119.2,
    },
    "DeltaAlpha3Dq": {
        "ndof": 8,
        "GiBUU": 4.7,
        "NEUT": 10.3,
        "G18": 26.0,
        "G18T": 31.3,
        "G21": 42.3,
        "NuWro": 49.0,
        "Gv2": 228.4,
    },
    "DeltaPhi3D": {
        "ndof": 10,
        "G21": 4.4,
        "G18T": 5.5,
        "G18": 12.0,
        "NuWro": 14.2,
        "NEUT": 16.4,
        "GiBUU": 20.2,
        "Gv2": 65.0,
    },
    "DeltaPnPar": {
        "ndof": 10,
        "GiBUU": 15.1,
        "NEUT": 24.3,
        "G18T": 31.3,
        "G18": 34.7,
        "G21": 46.9,
        "NuWro": 49.4,
        "Gv2": 73.3,
    },
}


def compute_gki_kinematics(
    p4_mu: np.ndarray,
    p4_p: np.ndarray,
    *,
    beam_dir: Optional[np.ndarray] = None,
    removal_energy_gev: float = ARGON_REMOVAL_ENERGY_GEV,
) -> Dict[str, np.ndarray]:
    """Compute exact MicroBooNE PRD 109, 092007 Eqs. (4)-(13) Generalized Kinematic Imbalance variables.

    Parameters
    ----------
    p4_mu, p4_p : ``(N, 4)`` arrays ``[E, px, py, pz]`` in GeV.
    beam_dir    : optional ``(3,)`` or ``(N, 3)`` incoming neutrino direction (default ``(0, 0, 1)``).
    removal_energy_gev : Argon removal energy ``B`` (default ``0.0309`` GeV).
    """
    pmu = np.asarray(p4_mu, dtype=np.float64)
    pp = np.asarray(p4_p, dtype=np.float64)
    if pmu.ndim != 2 or pp.ndim != 2 or pmu.shape != pp.shape or pmu.shape[1] != 4:
        raise ValueError(f"Expected p4_mu and p4_p of shape (N, 4), got {pmu.shape} and {pp.shape}")
    n = int(pmu.shape[0])
    keys = (
        "e_cal",
        "p_l",
        "dpt",
        "pn",
        "alpha_3d_deg",
        "phi_3d_deg",
        "pn_par",
        "pn_perp",
        "pn_perpx",
        "pn_perpy",
    )
    if n == 0:
        return {k: np.zeros(0, dtype=np.float64) for k in keys}

    u_nu = _resolve_beam_unit(n, beam_dir)
    v_mu = pmu[:, 1:4]
    e_mu = pmu[:, 0]
    v_p = pp[:, 1:4]

    p_p_mag = np.linalg.norm(v_p, axis=1)
    # Use on-shell proton kinetic energy sqrt(p^2 + m_p^2) - m_p to guard tiny energy rounding
    k_p = np.sqrt(p_p_mag * p_p_mag + PROTON_MASS_GEV * PROTON_MASS_GEV) - PROTON_MASS_GEV
    e_cal = e_mu + k_p + float(removal_energy_gev)

    p_l_mu = np.einsum("ij,ij->i", v_mu, u_nu)
    p_l_p = np.einsum("ij,ij->i", v_p, u_nu)
    p_l = p_l_mu + p_l_p - e_cal

    pt_mu = v_mu - p_l_mu[:, None] * u_nu
    pt_p = v_p - p_l_p[:, None] * u_nu
    dpt_vec = pt_mu + pt_p
    dpt = np.linalg.norm(dpt_vec, axis=1)

    vec_pn = dpt_vec + p_l[:, None] * u_nu
    pn = np.sqrt(p_l * p_l + dpt * dpt)

    vec_q = e_cal[:, None] * u_nu - v_mu
    q_mag = np.linalg.norm(vec_q, axis=1)
    q_hat = vec_q / np.maximum(q_mag[:, None], 1e-30)

    q_t = -pt_mu
    q_t_mag = np.linalg.norm(q_t, axis=1)
    q_t_hat = q_t / np.maximum(q_t_mag[:, None], 1e-30)

    # Opening angles phi_3D and alpha_3D in degrees (PRD 109 Eqs. 7-8)
    cos_phi3d = np.where(
        (q_mag > 1e-15) & (p_p_mag > 1e-15),
        np.clip(np.einsum("ij,ij->i", vec_q, v_p) / np.maximum(q_mag * p_p_mag, 1e-30), -1.0, 1.0),
        1.0,
    )
    phi_3d_deg = np.degrees(np.arccos(cos_phi3d))

    cos_alpha3d = np.where(
        (q_mag > 1e-15) & (pn > 1e-15),
        np.clip(np.einsum("ij,ij->i", vec_q, vec_pn) / np.maximum(q_mag * pn, 1e-30), -1.0, 1.0),
        0.0,
    )
    alpha_3d_deg = np.degrees(np.arccos(cos_alpha3d))

    # 3D projections parallel & perpendicular to q (PRD 109 Eqs. 9-12)
    e_perp_x = np.cross(q_t_hat, u_nu)
    ex_norm = np.linalg.norm(e_perp_x, axis=1, keepdims=True)
    e_perp_x = e_perp_x / np.maximum(ex_norm, 1e-30)

    e_perp_y_raw = np.cross(q_hat, e_perp_x)
    ey_norm = np.linalg.norm(e_perp_y_raw, axis=1, keepdims=True)
    e_perp_y = e_perp_y_raw / np.maximum(ey_norm, 1e-30)

    pn_par = np.einsum("ij,ij->i", q_hat, vec_pn)
    pn_perpx = np.einsum("ij,ij->i", e_perp_x, vec_pn)
    pn_perpy = np.einsum("ij,ij->i", e_perp_y, vec_pn)
    pn_perp = np.sqrt(pn_perpx * pn_perpx + pn_perpy * pn_perpy)

    return {
        "e_cal": e_cal,
        "p_l": p_l,
        "dpt": dpt,
        "pn": pn,
        "alpha_3d_deg": alpha_3d_deg,
        "phi_3d_deg": phi_3d_deg,
        "pn_par": pn_par,
        "pn_perp": pn_perp,
        "pn_perpx": pn_perpx,
        "pn_perpy": pn_perpy,
    }


def select_microboone_gki_cc1p0pi(
    final_pdg: np.ndarray,
    final_p4: np.ndarray,
    slot_mask: Optional[np.ndarray] = None,
    *,
    beam_dir: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Select exact MicroBooNE CC1p0pi signal events (arXiv:2301.03706 / PRD 109, 092007).

    Signal definition:
      - Exactly 1 final-state ``mu-`` (PDG=13) with ``0.1 < p_mu < 1.2 GeV/c``, 0 other leptons
      - Exactly 1 final-state proton (PDG=2212) with ``0.3 < p_p < 1.0 GeV/c``
        (additional protons outside ``[0.3, 1.0] GeV/c`` and neutrons at any momentum allowed)
      - 0 final-state ``pi0`` at any momentum, 0 ``pi+-`` with ``p >= 0.070 GeV/c``, 0 other mesons
    """
    pdg = np.asarray(final_pdg, dtype=np.int64)
    p4 = np.asarray(final_p4, dtype=np.float64)
    if pdg.ndim != 2 or p4.ndim != 3 or p4.shape[:2] != pdg.shape or p4.shape[2] != 4:
        raise ValueError(f"Incompatible shapes: final_pdg={pdg.shape}, final_p4={p4.shape}")
    n_ev = int(pdg.shape[0])
    mask = (pdg != 0) if slot_mask is None else np.asarray(slot_mask, dtype=bool)
    active = mask & (pdg != 0) & (np.abs(pdg) < 1_000_000_000)

    abs_pdg = np.abs(pdg)
    pmag = np.linalg.norm(p4[..., 1:4], axis=-1)

    is_mu_minus = active & (pdg == MUON_PDG)
    is_any_lepton = active & (
        (abs_pdg == 11)
        | (abs_pdg == 12)
        | (abs_pdg == 13)
        | (abs_pdg == 14)
        | (abs_pdg == 15)
        | (abs_pdg == 16)
    )
    n_mu = np.sum(is_mu_minus, axis=1)
    n_lep = np.sum(is_any_lepton, axis=1)

    is_pi0 = active & (pdg == PI0_PDG)
    is_cpi_above = active & (abs_pdg == CHARGED_PION_PDG) & (pmag >= CHARGED_PION_VETO_P_GEV)
    is_other_meson = active & is_meson_pdg_array(pdg) & (pdg != PI0_PDG) & (abs_pdg != CHARGED_PION_PDG)
    meson_ok = (np.sum(is_pi0, axis=1) == 0) & (np.sum(is_cpi_above, axis=1) == 0) & (np.sum(is_other_meson, axis=1) == 0)

    is_prot_win = active & (pdg == PROTON_PDG) & (pmag > PROTON_P_MIN_GEV) & (pmag < PROTON_P_MAX_GEV)
    n_prot_win = np.sum(is_prot_win, axis=1)

    row_idx = np.arange(n_ev, dtype=np.int64)
    mu_slot = np.argmax(np.where(is_mu_minus, pmag, -1.0), axis=1)
    has_mu = n_mu == 1
    p4_mu = np.where(has_mu[:, None], p4[row_idx, mu_slot], 0.0)
    p_mu_mag = np.linalg.norm(p4_mu[:, 1:4], axis=1)
    mu_ok = has_mu & (n_lep == 1) & (p_mu_mag > MUON_P_MIN_GEV) & (p_mu_mag < MUON_P_MAX_GEV)

    has_1p = n_prot_win == 1
    p_slot = np.argmax(np.where(is_prot_win, pmag, -1.0), axis=1)
    p4_p = np.where(has_1p[:, None], p4[row_idx, p_slot], 0.0)

    sig = mu_ok & has_1p & meson_ok
    kin = compute_gki_kinematics(p4_mu, p4_p, beam_dir=beam_dir)
    return {
        "signal_mask": sig,
        "p4_mu": p4_mu,
        "p4_p": p4_p,
        "kinematics": kin,
    }


def _bin_1d_overflow_underflow(vals: np.ndarray, edges: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Assign each ``mask`` event to ``[0, M-1]`` clamping underflow to ``0`` and overflow to ``M-1``."""
    v = np.asarray(vals, dtype=np.float64).reshape(-1)
    m = np.asarray(mask, dtype=bool).reshape(-1)
    n_bins = int(edges.size - 1)
    out = np.full(v.size, -1, dtype=np.int32)
    valid = m & np.isfinite(v)
    if not np.any(valid):
        return out
    idx = np.searchsorted(edges, v[valid], side="right") - 1
    idx = np.clip(idx, 0, n_bins - 1).astype(np.int32)
    out[valid] = idx
    return out


def _parse_bin_scheme(path: Path) -> Dict[str, List[Dict[str, float]]]:
    """Parse 2D double-differential global bin edges & slice widths from ``BinScheme.txt``."""
    text = path.read_text(encoding="utf-8")
    sections: Dict[str, List[Dict[str, float]]] = {
        "SerialDeltaPn_DeltaAlpha3Dq": [],
        "SerialDeltaAlpha3Dq_DeltaPn": [],
    }
    cur_key: Optional[str] = None
    for raw in text.splitlines():
        s = raw.strip()
        if s.startswith("SerialDeltaPn_DeltaAlpha3Dq"):
            cur_key = "SerialDeltaPn_DeltaAlpha3Dq"
            continue
        if s.startswith("SerialDeltaAlpha3Dq_DeltaPn"):
            cur_key = "SerialDeltaAlpha3Dq_DeltaPn"
            continue
        if not s or "&" not in s or not s[0].isdigit() or cur_key is None:
            continue
        parts = [p.strip() for p in s.split("&")]
        gbin = int(parts[0]) - 1
        sl_str = parts[1]
        lo = float(parts[2])
        hi = float(parts[3])
        if cur_key == "SerialDeltaPn_DeltaAlpha3Dq":
            if "< 45" in sl_str and "45^{o} <" not in sl_str:
                sl_lo, sl_hi = 0.0, 45.0
            elif "45^{o} < #alpha_{3D} < 90" in sl_str:
                sl_lo, sl_hi = 45.0, 90.0
            elif "90^{o} < #alpha_{3D} < 135" in sl_str:
                sl_lo, sl_hi = 90.0, 135.0
            else:
                sl_lo, sl_hi = 135.0, 180.0
        else:
            if "< 0.2" in sl_str and "0.2 <" not in sl_str:
                sl_lo, sl_hi = 0.0, 0.2
            elif "0.2 < p_{n} < 0.4" in sl_str:
                sl_lo, sl_hi = 0.2, 0.4
            else:
                sl_lo, sl_hi = 0.4, 0.85
        sections[cur_key].append(
            {
                "bin": gbin,
                "slice_lo": sl_lo,
                "slice_hi": sl_hi,
                "lo": lo,
                "hi": hi,
                "width": hi - lo,
                "slice_width": sl_hi - sl_lo,
                "area": (hi - lo) * (sl_hi - sl_lo),
            }
        )
    return sections


@dataclass(frozen=True)
class MicroBooNEGKIObservableData:
    """Single MicroBooNE GKI observable with Wiener-SVD ``A_C`` and full covariance."""

    name: str
    label: str
    unit: str
    is_serial_2d: bool
    edges: Optional[np.ndarray]          # (M+1,) for 1D; None for 2D serial
    widths: np.ndarray                   # (M,) bin width (1D) or bin area (2D)
    slice_bounds: Optional[List[Dict[str, float]]]
    y_data_diff_1e38: np.ndarray         # (M,) differential cross section (1e-38 cm^2/Ar/unit)
    err_tot_diff_1e38: np.ndarray        # (M,)
    cov_diff_1e38: np.ndarray            # (M, M) differential covariance
    y_data_int_1e38: np.ndarray          # (M,) bin-integrated (1e-38 cm^2/Ar)
    cov_int_1e38: np.ndarray             # (M, M) bin-integrated covariance
    ac_matrix: np.ndarray                # (M, M) Wiener-SVD A_C (acts on bin-integrated truth)
    corr_tot: np.ndarray
    q_proj: np.ndarray
    c_proj: np.ndarray                   # differential SPD projected covariance
    y_proj: np.ndarray
    corr_eigvals: np.ndarray
    n_null_dropped: int
    min_eig_c_proj: float
    cond_c_proj: float
    source_file: str

    @property
    def n_bins(self) -> int:
        return int(self.y_data_diff_1e38.size)

    @property
    def ndof(self) -> int:
        return int(self.y_proj.size)

    def m_diff_from_inc_prob(self) -> np.ndarray:
        """Linear map ``(M, M)`` converting ``<sigma_Ar40> * r_inc`` -> ``A_C``-smeared differential prediction."""
        return self.ac_matrix / self.widths[:, None]

    def fold_truth_bin_integrated(self, sigma_true_int_1e38: np.ndarray) -> np.ndarray:
        """Apply Wiener-SVD ``A_C`` to bin-integrated truth cross section, then divide by bin widths."""
        s = np.asarray(sigma_true_int_1e38, dtype=np.float64).reshape(-1)
        if s.shape != (self.n_bins,):
            raise ValueError(f"{self.name}: expected shape ({self.n_bins},), got {s.shape}")
        return (self.ac_matrix @ s) / self.widths

    def _poisson_ref_var_d(self, *, n_ref: float = 10000.0) -> np.ndarray:
        y = np.asarray(self.y_data_diff_1e38, dtype=np.float64).reshape(-1)
        bw = np.maximum(np.asarray(self.widths, dtype=np.float64).reshape(-1), 1e-12)
        s_raw = np.maximum(y, 0.0) * bw
        sum_ref = max(float(np.sum(s_raw)), float(np.sum(np.abs(y) * bw)), 1e-12)
        s_pos = np.maximum(s_raw, 0.05 * sum_ref / max(y.size, 1))
        p_b = s_pos / float(np.sum(s_pos))
        return (p_b * (sum_ref * sum_ref) / float(n_ref)) / (bw * bw)

    def build_wphys_matrix(self, *, n_ref: float = 10000.0, pure_shape: bool = True) -> np.ndarray:
        """Exposure-invariant pure-physics Poisson ``W_phys`` in ``Q_proj`` space."""
        var_d = self._poisson_ref_var_d(n_ref=n_ref)
        if pure_shape and self.n_bins > 1:
            ns = self.norm_shape_transform()
            w_u = build_wphys_nsbd_from_var_d(ns, var_d, pure_shape=True)
            j_q = ns.jacobian(self.y_data_diff_1e38) @ self.q_proj
            w_q = j_q.T @ w_u @ j_q
            return 0.5 * (w_q + w_q.T)
        w_raw_diag = 1.0 / np.maximum(var_d, 1e-30)
        w_q = (self.q_proj.T * w_raw_diag[None, :]) @ self.q_proj
        return 0.5 * (w_q + w_q.T)

    def norm_shape_transform(
        self,
        *,
        shape_eig_tol: float = 1e-10,
        eta_unfold: float = 0.0,
    ) -> NormShapeBlockTransform:
        """Build Block-Diagonal Norm-Shape (``NSbd``) transform + covariances around ``y_data_diff_1e38``."""
        return build_norm_shape_block_transform(
            self.widths,
            self.y_data_diff_1e38,
            self.cov_diff_1e38,
            shape_eig_tol=shape_eig_tol,
            eta_unfold=eta_unfold,
            label=f"microboone_gki_2310/{self.name}",
        )

    def build_wphys_nsbd_matrix(
        self,
        *,
        n_ref: float = 10000.0,
        shape_eig_tol: float = 1e-10,
        pure_shape: bool = True,
    ) -> np.ndarray:
        """Pure-physics Poisson precision ``W_phys`` pushed forward into ``NSbd`` coordinates."""
        ns = self.norm_shape_transform(shape_eig_tol=shape_eig_tol)
        return build_wphys_nsbd_from_var_d(ns, self._poisson_ref_var_d(n_ref=n_ref), pure_shape=pure_shape)

    def to_norm_shape_block_spec(
        self,
        *,
        beamline: str = "bnb_fhc",
        channel: str = "nu14_Ar40",
        n_ref_wphys: float = 10000.0,
        block_name: Optional[str] = None,
        shape_eig_tol: float = 1e-10,
        eta_unfold: float = 0.0,
    ) -> ExperimentBlockSpec:
        """Convert to Block-Diagonal Norm-Shape (``NSbd``) ``ExperimentBlockSpec`` (PPP-immune)."""
        ns = self.norm_shape_transform(shape_eig_tol=shape_eig_tol, eta_unfold=eta_unfold)
        return ExperimentBlockSpec(
            name=block_name or f"microboone_gki_2310_{self.name}",
            beamline=str(beamline),
            channel=str(channel),
            y_data=ns.u_data.copy(),
            c_tot=ns.c_nsbd.copy(),
            j_flux=None,
            w_phys=self.build_wphys_nsbd_matrix(n_ref=n_ref_wphys, shape_eig_tol=shape_eig_tol),
            unit_scale_to_1e38=1.0,
            metadata={
                "experiment": "microboone_gki_2310",
                "observable": self.name,
                "unit": self.unit,
                "is_serial_2d": self.is_serial_2d,
                "has_wiener_svd_ac": True,
                "objective_mode": "norm_shape_bd",
                "ndof_shape": int(ns.ndof_shape),
                "sigma_log_rate": float(math.sqrt(max(ns.sigma_log_s2, 0.0))),
                "eta_unfold": float(eta_unfold),
            },
        )

    def score_prediction(self, y_pred_diff_1e38: np.ndarray) -> Dict[str, Any]:
        """Score an already ``A_C``-smeared differential prediction against published data."""
        yp = np.asarray(y_pred_diff_1e38, dtype=np.float64).reshape(-1)
        if yp.shape != (self.n_bins,):
            raise ValueError(f"{self.name}: expected shape ({self.n_bins},), got {yp.shape}")
        r_phys = self.y_data_diff_1e38 - yp
        r_q = self.q_proj.T @ r_phys
        sc = whitened_quad_nll_and_coverage(
            r_q,
            self.c_proj,
            None,
            residual_phys=r_phys,
            sd_pred_phys=self.err_tot_diff_1e38,
        )
        int_data = float(np.sum(self.y_data_diff_1e38 * self.widths))
        int_pred = float(np.sum(yp * self.widths))
        sc.update(
            {
                "experiment": "microboone_gki_2310",
                "observable": self.name,
                "n_bins": self.n_bins,
                "cov": self.cov_diff_1e38,
                "y_data": self.y_data_diff_1e38,
                "y_pred": yp,
                "y_pred_1e38": yp,
                "y_pred_proj": self.q_proj.T @ yp,
                "ac_matrix": self.ac_matrix,
                "integrated_data_1e38": int_data,
                "integrated_pred_1e38": int_pred,
                "rate_ratio": int_pred / max(int_data, 1e-30),
            }
        )
        return sc

    def to_experiment_block_spec(
        self,
        *,
        beamline: str = "bnb_fhc",
        channel: str = "nu14_Ar40",
        n_ref_wphys: float = 10000.0,
        block_name: Optional[str] = None,
    ) -> ExperimentBlockSpec:
        """Convert to ``ExperimentBlockSpec`` for multi-experiment UQ / tension pipelines."""
        return ExperimentBlockSpec(
            name=block_name or f"microboone_gki_2310_{self.name}",
            beamline=str(beamline),
            channel=str(channel),
            y_data=self.y_proj.copy(),
            c_tot=self.c_proj.copy(),
            j_flux=None,
            w_phys=self.build_wphys_matrix(n_ref=n_ref_wphys),
            unit_scale_to_1e38=1.0,
            metadata={
                "experiment": "microboone_gki_2310",
                "observable": self.name,
                "unit": self.unit,
                "is_serial_2d": self.is_serial_2d,
                "has_wiener_svd_ac": True,
            },
        )


class MicroBooNEGKI2310Evaluator:
    """Evaluator for MicroBooNE arXiv:2310.06082 (PRD 109, 092007) CC1p0pi GKI observables on 40Ar."""

    def __init__(
        self,
        data_dir: str | Path,
        *,
        corr_eig_tol: float = 1e-11,
    ) -> None:
        import uproot

        self.data_dir = Path(data_dir)
        self.corr_eig_tol = float(corr_eig_tol)
        root_path = self.data_dir / "DataRelease.root"
        bin_scheme_path = self.data_dir / "BinScheme.txt"
        flux_path = self.data_dir / "bnb_numu_flux.txt"
        if not root_path.exists():
            raise FileNotFoundError(f"MicroBooNE GKI DataRelease.root not found: {root_path}")
        if not bin_scheme_path.exists():
            raise FileNotFoundError(f"MicroBooNE GKI BinScheme.txt not found: {bin_scheme_path}")
        if not flux_path.exists():
            raise FileNotFoundError(f"MicroBooNE GKI BNB flux not found: {flux_path}")

        self.flux = BNBFluxSpectrum.from_txt(flux_path)
        self.bin_scheme = _parse_bin_scheme(bin_scheme_path)
        self.observables: Dict[str, MicroBooNEGKIObservableData] = {}

        with uproot.open(root_path) as rf:
            for name in GKI_ALL_OBSERVABLES:
                label, unit = GKI_OBSERVABLE_META[name]
                h = rf[f"TotalUnc_{name}"]
                vals_raw = np.asarray(h.values(flow=False), dtype=np.float64)
                errs_raw = np.asarray(h.errors(flow=False), dtype=np.float64)
                cov_raw = np.asarray(rf[f"Cov_{name}"].values(flow=False), dtype=np.float64)
                cov_raw = 0.5 * (cov_raw + cov_raw.T)
                ac = np.asarray(rf[f"Ac_{name}"].values(flow=False), dtype=np.float64)

                # Verify sqrt(diag(Cov)) matches TotalUnc.errors() in DataRelease.root
                sd_raw = np.sqrt(np.maximum(np.diag(cov_raw), 0.0))
                rel_diag = float(np.max(np.abs(sd_raw - errs_raw) / np.maximum(errs_raw, 1e-30)))
                if rel_diag > 1e-10:
                    raise ValueError(f"MicroBooNE GKI {name}: Cov diagonal disagrees with TotalUnc ({rel_diag:.3e})")

                is_serial = name in GKI_2D_SERIAL_OBSERVABLES
                if not is_serial:
                    edges = np.asarray(h.axis(0).edges(flow=False), dtype=np.float64)
                    widths = np.diff(edges)
                    slice_bounds = None
                    y_diff = vals_raw
                    err_diff = errs_raw
                    cov_diff = cov_raw
                    y_int = vals_raw * widths
                    cov_int = (widths[:, None] * cov_raw) * widths[None, :]
                else:
                    edges = None
                    slice_bounds = self.bin_scheme[name]
                    widths = np.asarray([b["area"] for b in slice_bounds], dtype=np.float64)
                    y_int = vals_raw
                    cov_int = cov_raw
                    y_diff = vals_raw / widths
                    err_diff = errs_raw / widths
                    cov_diff = cov_raw / np.outer(widths, widths)
                cov_diff = 0.5 * (cov_diff + cov_diff.T)
                cov_int = 0.5 * (cov_int + cov_int.T)

                proj = corr_spd_projection(cov_diff, corr_eig_tol=self.corr_eig_tol)
                self.observables[name] = MicroBooNEGKIObservableData(
                    name=name,
                    label=label,
                    unit=unit,
                    is_serial_2d=is_serial,
                    edges=edges,
                    widths=widths,
                    slice_bounds=slice_bounds,
                    y_data_diff_1e38=y_diff,
                    err_tot_diff_1e38=err_diff,
                    cov_diff_1e38=cov_diff,
                    y_data_int_1e38=y_int,
                    cov_int_1e38=cov_int,
                    ac_matrix=ac,
                    corr_tot=proj["corr"],
                    q_proj=proj["q_proj"],
                    c_proj=proj["c_proj"],
                    y_proj=proj["q_proj"].T @ y_diff,
                    corr_eigvals=proj["corr_eigvals"],
                    n_null_dropped=proj["n_null_dropped"],
                    min_eig_c_proj=proj["min_eig_c_proj"],
                    cond_c_proj=proj["cond_c_proj"],
                    source_file=str(root_path),
                )

    @classmethod
    def load(cls, data_dir: str | Path, **kwargs: Any) -> "MicroBooNEGKI2310Evaluator":
        return cls(data_dir, **kwargs)

    @property
    def observable_names(self) -> Tuple[str, ...]:
        return GKI_ALL_OBSERVABLES

    def observable(self, name: str) -> MicroBooNEGKIObservableData:
        return self.observables[name]

    def _bin_serial_2d(
        self,
        name: str,
        kin: Dict[str, np.ndarray],
        sig: np.ndarray,
    ) -> np.ndarray:
        obs = self.observables[name]
        assert obs.slice_bounds is not None
        n_ev = int(sig.size)
        b_ids = np.full(n_ev, -1, dtype=np.int32)
        if name == "SerialDeltaPn_DeltaAlpha3Dq":
            sl_var = kin["alpha_3d_deg"]
            x_var = kin["pn"]
            slices = [(0.0, 45.0), (45.0, 90.0), (90.0, 135.0), (135.0, 180.0)]
        elif name == "SerialDeltaAlpha3Dq_DeltaPn":
            sl_var = kin["pn"]
            x_var = kin["alpha_3d_deg"]
            slices = [(0.0, 0.2), (0.2, 0.4), (0.4, float("inf"))]
        else:
            raise KeyError(name)

        for s_idx, (sl_lo, sl_hi) in enumerate(slices):
            matching = [i for i, b in enumerate(obs.slice_bounds) if abs(b["slice_lo"] - sl_lo) < 1e-6]
            g_start = matching[0]
            edges_s = np.asarray(
                [obs.slice_bounds[i]["lo"] for i in matching] + [obs.slice_bounds[matching[-1]]["hi"]],
                dtype=np.float64,
            )
            if s_idx == 0:
                in_sl = sig & (sl_var >= sl_lo) & (sl_var < sl_hi)
            elif s_idx == len(slices) - 1:
                in_sl = sig & (sl_var >= sl_lo) & (sl_var <= sl_hi)
            else:
                in_sl = sig & (sl_var >= sl_lo) & (sl_var < sl_hi)
            loc = _bin_1d_overflow_underflow(x_var, edges_s, in_sl)
            hit = loc >= 0
            if np.any(hit):
                b_ids[hit] = (g_start + loc[hit]).astype(np.int32)
        return b_ids

    def event_inclusive_bin_indicators(
        self,
        final_pdg: np.ndarray,
        final_p4: np.ndarray,
        slot_mask: Optional[np.ndarray] = None,
        *,
        observable_names: Sequence[str] = GKI_ALL_OBSERVABLES,
        weights: Optional[np.ndarray] = None,
        beam_dir: Optional[np.ndarray] = None,
        compute_kish_cov: bool = True,
    ) -> Dict[str, Any]:
        """Compute per-event binary bin indicators ``(N_inc, M_k)`` and exact Kish covariances."""
        sel = select_microboone_gki_cc1p0pi(final_pdg, final_p4, slot_mask, beam_dir=beam_dir)
        sig = sel["signal_mask"]
        kin = sel["kinematics"]
        var_1d_map = {
            "DeltaPn": kin["pn"],
            "DeltaAlpha3Dq": kin["alpha_3d_deg"],
            "DeltaPhi3D": kin["phi_3d_deg"],
            "DeltaPnPar": kin["pn_par"],
            "DeltaPnPerp": kin["pn_perp"],
            "DeltaPnPerpx": kin["pn_perpx"],
            "DeltaPnPerpy": kin["pn_perpy"],
        }
        out_obs: Dict[str, Dict[str, Any]] = {}
        for oname in observable_names:
            obs = self.observables[oname]
            if not obs.is_serial_2d:
                assert obs.edges is not None
                b_ids = _bin_1d_overflow_underflow(var_1d_map[oname], obs.edges, sig)
            else:
                b_ids = self._bin_serial_2d(oname, kin, sig)
            ind = _indicator_from_bin_ids(b_ids, obs.n_bins)
            entry: Dict[str, Any] = {"indicator": ind, "bin_ids": b_ids, "n_in_range": int(np.sum(b_ids >= 0))}
            if compute_kish_cov:
                r_inc, cov_r, ess = compute_shared_event_kish_cov(ind, weights=weights)
                entry["r_inc"] = r_inc
                entry["cov_r_inc"] = cov_r
                entry["ess"] = ess
            else:
                if weights is None:
                    entry["r_inc"] = np.mean(ind, axis=0) if ind.shape[0] > 0 else np.zeros(obs.n_bins)
                else:
                    w = np.asarray(weights, dtype=np.float64)
                    entry["r_inc"] = (w @ ind) / max(float(np.sum(w)), 1e-30)
            out_obs[oname] = entry
        return {
            "n_events": int(sig.size),
            "n_signal": int(np.sum(sig)),
            "signal_fraction": float(np.mean(sig)) if sig.size > 0 else 0.0,
            "signal_mask": sig,
            "observables": out_obs,
        }

    def evaluate_events(
        self,
        final_pdg: np.ndarray,
        final_p4: np.ndarray,
        slot_mask: Optional[np.ndarray] = None,
        *,
        mean_sigma_tot_ar40_1e38: float,
        observable_names: Sequence[str] = ("DeltaPn", "DeltaAlpha3Dq", "DeltaPnPar", "DeltaPhi3D"),
        weights: Optional[np.ndarray] = None,
        beam_dir: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Evaluate unweighted/weighted ``nu14_Ar40`` events with Wiener-SVD ``A_C`` smearing."""
        inds = self.event_inclusive_bin_indicators(
            final_pdg,
            final_p4,
            slot_mask,
            observable_names=observable_names,
            weights=weights,
            beam_dir=beam_dir,
            compute_kish_cov=True,
        )
        sig_ar = float(mean_sigma_tot_ar40_1e38)
        results: Dict[str, Any] = {}
        for oname in observable_names:
            obs = self.observables[oname]
            ie = inds["observables"][oname]
            m_diff = obs.m_diff_from_inc_prob()
            y_pred = sig_ar * (m_diff @ ie["r_inc"])
            c_bank = (sig_ar * sig_ar) * (m_diff @ ie["cov_r_inc"] @ m_diff.T)
            c_bank = 0.5 * (c_bank + c_bank.T)
            c_bank_q = obs.q_proj.T @ c_bank @ obs.q_proj
            c_bank_q = 0.5 * (c_bank_q + c_bank_q.T)
            sc = obs.score_prediction(y_pred)
            sc["c_bank_1e38"] = c_bank
            sc["c_bank_proj"] = c_bank_q
            sc["r_inc"] = ie["r_inc"]
            sc["n_in_range"] = ie["n_in_range"]
            sc["ess"] = ie["ess"]
            results[oname] = sc
        return {
            "experiment": "microboone_gki_2310",
            "n_events": inds["n_events"],
            "n_signal": inds["n_signal"],
            "signal_fraction": inds["signal_fraction"],
            "mean_sigma_tot_ar40_1e38": sig_ar,
            "obs": results,
            "observables": results,
        }

    def to_experiment_block_spec(
        self,
        observable_name: str = "DeltaPn",
        *,
        beamline: str = "bnb_fhc",
        channel: str = "nu14_Ar40",
        n_ref_wphys: float = 10000.0,
        block_name: Optional[str] = None,
    ) -> ExperimentBlockSpec:
        return self.observables[observable_name].to_experiment_block_spec(
            beamline=beamline,
            channel=channel,
            n_ref_wphys=n_ref_wphys,
            block_name=block_name,
        )

    def to_norm_shape_block_spec(
        self,
        observable_name: str = "DeltaPn",
        *,
        beamline: str = "bnb_fhc",
        channel: str = "nu14_Ar40",
        n_ref_wphys: float = 10000.0,
        block_name: Optional[str] = None,
        shape_eig_tol: float = 1e-10,
        eta_unfold: float = 0.0,
    ) -> ExperimentBlockSpec:
        return self.observables[observable_name].to_norm_shape_block_spec(
            beamline=beamline,
            channel=channel,
            n_ref_wphys=n_ref_wphys,
            block_name=block_name,
            shape_eig_tol=shape_eig_tol,
            eta_unfold=eta_unfold,
        )
