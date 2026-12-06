"""MicroBooNE arXiv:2609.40237 (CC0pi Np proton multiplicity & kinematics) operator & UQ target builder.

Implements the exact truth-level observable operator, BNB flux reweighting,
block-diagonal Wiener-SVD smearing (``A_C``), range-projected covariance
(``T = V_r^T U^{-1}``), exact shape-only Jacobian projection (zero Peelle's
Pertinent Puzzle), and opaque-split Woodbury profiling for:

    MicroBooNE Collaboration, "First double-differential cross-section
    measurements in proton multiplicity and kinematics for mesonless nu_mu
    charged-current interactions on argon using the MicroBooNE detector",
    arXiv:2609.40237v1 (Sept 2026).

Key verified invariants of the official ``DataRelease.root``:
  - 183 global bins across 11 double-differential blocks (44 slices), 6
    placeholder bins for events with no k-th proton (``Bin_GoF_Mask == 0``).
  - ``Additional_Smearing_Matrix`` (``A_C``) and ``Unfolding_Matrix`` (``U``)
    are strictly block-diagonal across all 11 blocks (max off-block = 0.0).
  - ``Cov_Total == Cov_Stats + Cov_Syst`` to machine precision (rel ~4.3e-16),
    with ``Cov_Stats = Cov_Stats_BNB + Cov_Stats_MC + Cov_Stats_EXT`` and
    ``Cov_Syst = Cov_Flux + Cov_Xsec + Cov_Reint + Cov_DetVar + Cov_POT + Cov_NTargets``.
  - ``Combination_Matrix`` has exact rank 145 (38 event-sharing null modes);
    projecting out the single global scale mode in range space yields an exact
    rank-144 shape-only metric preserving all 11 differential shapes and all
    relative proton-multiplicity ratios (N_p = 1, 2, 3, >=4).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp

from nutmeg.uq.woodbury import (
    WoodburyProfile,
    build_opaque_woodbury_from_split,
    build_woodbury_profile,
)

# Physical constants & signal-definition cuts (arXiv:2609.40237 Sec. III.1)
PROTON_MASS_GEV = 0.93827208816
MUON_PDG = 13
PROTON_PDG = 2212
MUON_P_MIN_GEV = 0.10
PROTON_P_MIN_GEV = 0.25
LEADING_PROTON_P_MAX_GEV = 1.00

N_GLOBAL_BINS = 183
N_BLOCKS = 11
EIGEN_THRESHOLD = 1e-9

STAT_COV_KEYS = ("Cov_Stats_BNB", "Cov_Stats_MC", "Cov_Stats_EXT")
SYST_COV_KEYS = (
    "Cov_Flux",
    "Cov_Xsec",
    "Cov_Reint",
    "Cov_DetVar",
    "Cov_POT",
    "Cov_NTargets",
)
NOT_A_PREDICTION = ("Hist_Data", "Hist_Unit_Transform")

# Standard train / holdout block splits (zero A_C / U leakage across blocks)
SPLIT_PRESETS: Dict[str, Tuple[int, ...]] = {
    "full": tuple(range(1, 12)),
    # Primary recommended benchmark: Leading proton + Np -> Subleading protons + E_avail
    "split_a_train": (1, 2, 4, 8),
    "split_a_holdout": (3, 5, 6, 7, 9, 10, 11),
    "split_a_holdout_subleading_only": (5, 6, 7, 9, 10, 11),
    # Secondary cross-check: All momenta + E_avail -> All muon-proton opening angles
    "split_b_train": (1, 3, 4, 5, 6, 7),
    "split_b_holdout": (2, 8, 9, 10, 11),
    # Multiplicity slices -> Kinematic distributions
    "split_c_train": (1, 2, 3),
    "split_c_holdout": (4, 5, 6, 7, 8, 9, 10, 11),
}

BLOCK_LABELS: Dict[int, str] = {
    1: "(p_p1, N_p)",
    2: "(cos_theta_mup1, N_p)",
    3: "(E_avail, N_p)",
    4: "(N_p, p_p1)",
    5: "(N_p, p_p2)",
    6: "(N_p, p_p3)",
    7: "(N_p, p_p4)",
    8: "(N_p, cos_theta_mup1)",
    9: "(N_p, cos_theta_mup2)",
    10: "(N_p, cos_theta_mup3)",
    11: "(N_p, cos_theta_mup4)",
}


def is_meson_pdg_array(pdg: np.ndarray) -> np.ndarray:
    """Vectorized PDG MC numbering check for mesons (zero false positives on baryons/leptons/nuclei)."""
    a = np.abs(np.asarray(pdg, dtype=np.int64))
    in_range = (a >= 100) & (a < 1_000_000_000)
    is_k0 = (a == 130) | (a == 310)
    q1 = (a // 1000) % 10
    q2 = (a // 100) % 10
    q3 = (a // 10) % 10
    std_meson = in_range & (q1 == 0) & (q2 != 0) & (q3 != 0)
    return is_k0 | std_meson


@dataclass(frozen=True)
class BNBFluxSpectrum:
    """Binned MicroBooNE BNB nu_mu flux spectrum (from arXiv:2402.19216 numu_flux.txt)."""

    e_lo: np.ndarray       # (B,) GeV
    e_hi: np.ndarray       # (B,) GeV
    flux_bin: np.ndarray   # (B,) integrated flux per bin (nu / cm^2 / ref POT)
    flux_density: np.ndarray  # (B,) flux_bin / (e_hi - e_lo), normalized so integral dE = 1

    @classmethod
    def from_txt(cls, path: str | Path) -> "BNBFluxSpectrum":
        e_lo_list: List[float] = []
        e_hi_list: List[float] = []
        flux_list: List[float] = []
        with open(path, "r", encoding="utf-8") as fp:
            for line in fp:
                s = line.strip()
                if not s or s.startswith("E_lo") or s.lower() == "end":
                    continue
                parts = s.split()
                if len(parts) < 3:
                    continue
                e_lo_list.append(float(parts[0]))
                e_hi_list.append(float(parts[1]))
                flux_list.append(float(parts[2]))
        e_lo = np.asarray(e_lo_list, dtype=np.float64)
        e_hi = np.asarray(e_hi_list, dtype=np.float64)
        flux_bin = np.asarray(flux_list, dtype=np.float64)
        widths = e_hi - e_lo
        if np.any(widths <= 0.0):
            raise ValueError("Flux bin widths must be strictly positive")
        total = float(np.sum(flux_bin))
        if total <= 0.0:
            raise ValueError("Flux integral must be positive")
        density = (flux_bin / widths) / total
        return cls(e_lo=e_lo, e_hi=e_hi, flux_bin=flux_bin, flux_density=density)

    def density_at(self, e_nu_gev: np.ndarray) -> np.ndarray:
        """Evaluate normalized BNB flux density dPhi/dE at incoming neutrino energies (GeV)."""
        e = np.asarray(e_nu_gev, dtype=np.float64)
        idx = np.searchsorted(self.e_hi, e, side="right")
        valid = (idx < self.e_lo.size) & (e >= self.e_lo[0]) & (e < self.e_hi[-1])
        out = np.zeros_like(e, dtype=np.float64)
        if np.any(valid):
            v_idx = idx[valid]
            # Guard exact left-edge alignment for non-contiguous bins
            in_bin = (e[valid] >= self.e_lo[v_idx]) & (e[valid] < self.e_hi[v_idx])
            vals = np.where(in_bin, self.flux_density[v_idx], 0.0)
            out[valid] = vals
        return out

    def event_weights(
        self,
        e_nu_gev: np.ndarray,
        *,
        source_mode: str = "flat_sigma_weighted",
        base_weights: Optional[np.ndarray] = None,
        e_lo_cut: float = 0.2,
        e_hi_cut: float = 9.0,
    ) -> np.ndarray:
        """Compute BNB flux-folding event weights for a sample of neutrino energies.

        Parameters
        ----------
        source_mode :
            - ``'flat_sigma_weighted'`` (default, e.g. G4 / ``m2_multichan`` free-s
              events whose energy marginal is proportional to ``sigma_tot(E)`` under a
              flat flux on ``[e_lo_cut, e_hi_cut)``): multiplies by ``flux_density(E)``.
            - ``'flat_uniform'`` (events uniform in E carrying cross-section weights
              ``base_weights``): multiplies ``base_weights * flux_density(E)``.
            - ``'bnb_native'`` (events already generated under the BNB flux): returns
              ``base_weights`` (or ones).
        """
        e = np.asarray(e_nu_gev, dtype=np.float64)
        w0 = np.ones_like(e, dtype=np.float64) if base_weights is None else np.asarray(base_weights, dtype=np.float64)
        mode = source_mode.strip().lower()
        in_support = (e >= float(e_lo_cut)) & (e < float(e_hi_cut))
        if mode == "bnb_native":
            return np.where(in_support, w0, 0.0)
        if mode in ("flat_sigma_weighted", "flat_uniform"):
            phi = self.density_at(e)
            return np.where(in_support, w0 * phi, 0.0)
        raise ValueError(f"Unknown source_mode={source_mode!r}")


@dataclass(frozen=True)
class EventEvaluationResult:
    """Output of evaluating a batch of final-state events through the 183-bin operator."""

    n_events: int
    n_signal: int
    signal_mask: np.ndarray          # (N,) bool
    signal_weight_sum: float         # sum of weights over signal events
    counts_183: np.ndarray           # (183,) weighted truth counts per global bin
    p_true_183: np.ndarray           # (183,) normalized truth bin probabilities (each block sums to 1)
    bin_indices_per_signal: np.ndarray  # (N_sig, 11) int32 global bin index in each of the 11 blocks
    signal_weights: np.ndarray       # (N_sig,) float64 weights of signal events

    def sparse_indicator(self) -> sp.csr_matrix:
        """Return sparse ``(N_sig, 183)`` binary event-to-bin indicator matrix (11 nnz/row)."""
        n_sig = int(self.n_signal)
        if n_sig == 0:
            return sp.csr_matrix((0, N_GLOBAL_BINS), dtype=np.float64)
        rows = np.repeat(np.arange(n_sig, dtype=np.int32), N_BLOCKS)
        cols = self.bin_indices_per_signal.reshape(-1)
        data = np.ones(rows.size, dtype=np.float64)
        return sp.csr_matrix((data, (rows, cols)), shape=(n_sig, N_GLOBAL_BINS))

    def kish_truth_cov(self) -> np.ndarray:
        """Exact finite-sample Kish covariance ``Cov(p_true_183)`` of the MC event bank."""
        if self.n_signal == 0 or self.signal_weight_sum <= 0.0:
            return np.zeros((N_GLOBAL_BINS, N_GLOBAL_BINS), dtype=np.float64)
        w_norm = self.signal_weights / self.signal_weight_sum  # sums to 1
        # Cov(p_i, p_j) = sum_n w_n^2 (I_{ni} - p_i)(I_{nj} - p_j)
        #               = (I^T diag(w^2) I) - sum(w^2) [p p^T + ...] -> exact ratio formula:
        # Let M = I - 1 p^T; Cov = M^T diag(w^2) M = I^T diag(w^2) I - w2_I p^T - p w2_I^T + sum(w^2) p p^T
        ind = self.sparse_indicator()
        w2 = w_norm * w_norm
        w2_sum = float(np.sum(w2))
        ind_w2 = ind.multiply(w2[:, None])
        gram = (ind.T @ ind_w2).toarray()
        w2_mean = np.asarray(ind_w2.sum(axis=0)).reshape(-1)
        p = self.p_true_183
        cov = gram - np.outer(w2_mean, p) - np.outer(p, w2_mean) + w2_sum * np.outer(p, p)
        return 0.5 * (cov + cov.T)

    def kish_inclusive_rate_cov(
        self,
        total_inclusive_weight_sum: float,
        mean_sigma_tot_1e38: float,
        *,
        total_inclusive_weight_sq_sum: Optional[float] = None,
        extra_event_weights: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Exact ``(183, 183)`` finite-sample MC covariance of unfolded truth cross sections.

        Models ``sigma_true_183 = mean_sigma_tot_1e38 * f_inc``, where
        ``f_inc_b = sum_{s in sig} w_s I_{s,b} / W_inc`` is normalized over ALL
        inclusive events (including zero-indicator non-signal events).
        """
        w_inc = float(total_inclusive_weight_sum)
        sigma_tot = float(mean_sigma_tot_1e38)
        if self.n_signal == 0 or w_inc <= 0.0 or sigma_tot == 0.0:
            return np.zeros((N_GLOBAL_BINS, N_GLOBAL_BINS), dtype=np.float64)

        inferred_w2_inc: Optional[float] = None
        if extra_event_weights is not None:
            ew = np.asarray(extra_event_weights, dtype=np.float64)
            if ew.shape == (self.n_events,):
                w_sig = self.signal_weights * ew[self.signal_mask]
                if total_inclusive_weight_sq_sum is None and np.allclose(self.signal_weights, 1.0):
                    inferred_w2_inc = float(np.sum(ew * ew))
            elif ew.shape == (self.n_signal,):
                w_sig = self.signal_weights * ew
            else:
                raise ValueError(
                    f"extra_event_weights must have shape ({self.n_events},) or ({self.n_signal},), got {ew.shape}"
                )
        else:
            w_sig = self.signal_weights

        w_sig_sum = float(np.sum(w_sig))
        if w_sig_sum <= 0.0:
            return np.zeros((N_GLOBAL_BINS, N_GLOBAL_BINS), dtype=np.float64)

        w_sig_sq_sum = float(np.sum(w_sig * w_sig))
        if total_inclusive_weight_sq_sum is not None:
            w2_inc = float(total_inclusive_weight_sq_sum)
        elif inferred_w2_inc is not None:
            w2_inc = inferred_w2_inc
        elif np.allclose(w_sig, 1.0):
            w2_inc = w_inc
        else:
            n_nonsig = max(int(self.n_events) - int(self.n_signal), 0)
            w_nonsig = max(w_inc - w_sig_sum, 0.0)
            w2_nonsig = (w_nonsig * w_nonsig / float(n_nonsig)) if n_nonsig > 0 else 0.0
            w2_inc = w_sig_sq_sum + w2_nonsig

        ind = self.sparse_indicator()
        w_tilde_sig = w_sig / w_inc
        f_inc = np.asarray(ind.T @ w_tilde_sig).reshape(-1)
        w2_tilde_sig = w_tilde_sig * w_tilde_sig
        ind_w2 = ind.multiply(w2_tilde_sig[:, None])
        gram = (ind.T @ ind_w2).toarray()
        w2_sig_mean = np.asarray(ind_w2.sum(axis=0)).reshape(-1)
        w2_tilde_all = max(w2_inc, w_sig_sq_sum) / (w_inc * w_inc)
        cov_f = (
            gram
            - np.outer(w2_sig_mean, f_inc)
            - np.outer(f_inc, w2_sig_mean)
            + w2_tilde_all * np.outer(f_inc, f_inc)
        )
        cov_sigma = (sigma_tot * sigma_tot) * (0.5 * (cov_f + cov_f.T))
        return 0.5 * (cov_sigma + cov_sigma.T)


class MicroBooNE260940237Operator:
    """Fast vectorized event-to-183-bin truth operator for MicroBooNE arXiv:2609.40237."""

    def __init__(self, bin_definitions_path: str | Path):
        self.bin_definitions_path = Path(bin_definitions_path)
        payload = json.loads(self.bin_definitions_path.read_text(encoding="utf-8"))
        self.bins: List[dict] = payload["bins"]
        if len(self.bins) != N_GLOBAL_BINS:
            raise ValueError(f"Expected {N_GLOBAL_BINS} bins, got {len(self.bins)}")
        self.bins_by_block: Dict[int, List[dict]] = {b: [] for b in range(1, N_BLOCKS + 1)}
        for entry in self.bins:
            self.bins_by_block[int(entry["block"])].append(entry)

    def evaluate_events(
        self,
        final_pdg: np.ndarray,
        final_p4: np.ndarray,
        final_mask: Optional[np.ndarray] = None,
        *,
        weights: Optional[np.ndarray] = None,
        p4_order: str = "epxpypz",
    ) -> EventEvaluationResult:
        """Classify events, extract observables, and populate all 183 truth bins.

        Parameters
        ----------
        final_pdg  : ``(N, S)`` int array of final-state particle PDG codes (0 or masked for padding;
                     nuclear remnants with ``|pdg| >= 1e9`` are ignored automatically).
        final_p4   : ``(N, S, 4)`` float array of final-state 4-momenta in GeV.
        final_mask : optional ``(N, S)`` bool mask of active slots (defaults to ``final_pdg != 0``).
        weights    : optional ``(N,)`` float event weights (defaults to unit weights).
        p4_order   : ``'epxpypz'`` (default, G4 / H5v2 order ``[E, px, py, pz]``) or ``'pxpypze'``.
        """
        pdg = np.asarray(final_pdg, dtype=np.int64)
        p4 = np.asarray(final_p4, dtype=np.float64)
        if pdg.ndim != 2 or p4.ndim != 3 or p4.shape[:2] != pdg.shape or p4.shape[2] != 4:
            raise ValueError(f"Incompatible shapes: final_pdg={pdg.shape}, final_p4={p4.shape}")
        n_ev, n_slots = pdg.shape
        mask = (pdg != 0) if final_mask is None else np.asarray(final_mask, dtype=bool)
        # Exclude nuclear remnants (|pdg| >= 1e9) from active particle checks
        active = mask & (pdg != 0) & (np.abs(pdg) < 1_000_000_000)

        w_all = np.ones(n_ev, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
        if w_all.shape != (n_ev,):
            raise ValueError(f"weights must have shape ({n_ev},), got {w_all.shape}")

        order = p4_order.strip().lower()
        if order == "epxpypz":
            p3 = p4[..., 1:4]
        elif order == "pxpypze":
            p3 = p4[..., 0:3]
        else:
            raise ValueError(f"Unsupported p4_order={p4_order!r}")

        pmag = np.linalg.norm(p3, axis=-1)  # (N, S)

        # 1. Exact CC0pi Np signal selection (arXiv:2609.40237 Sec. III.1)
        is_mu_minus = active & (pdg == MUON_PDG)
        # Reject events with any meson in the final state
        has_meson = np.any(active & is_meson_pdg_array(pdg), axis=1)
        # Count mu^- above threshold; require at least 1 primary mu^- (and no mu^+ / e^+-)
        n_mu_minus = np.sum(is_mu_minus, axis=1)
        has_other_charged_lep = np.any(
            active & ((pdg == -MUON_PDG) | (np.abs(pdg) == 11) | (np.abs(pdg) == 15)),
            axis=1,
        )

        # Pick leading mu^- momentum (if multiple, highest momentum)
        mu_p_masked = np.where(is_mu_minus, pmag, -1.0)
        mu_idx = np.argmax(mu_p_masked, axis=1)
        mu_p = mu_p_masked[np.arange(n_ev), mu_idx]
        mu_ok = (n_mu_minus == 1) & (~has_other_charged_lep) & (mu_p > MUON_P_MIN_GEV)

        # Signal protons: pdg == 2212 with p > 0.25 GeV/c
        is_sig_p = active & (pdg == PROTON_PDG) & (pmag > PROTON_P_MIN_GEV)
        n_sig_p = np.sum(is_sig_p, axis=1)
        p_sig_mom = np.where(is_sig_p, pmag, -1.0)
        lead_p_mom = np.max(p_sig_mom, axis=1)
        p_ok = (n_sig_p >= 1) & (lead_p_mom <= LEADING_PROTON_P_MAX_GEV)

        sig_mask = mu_ok & (~has_meson) & p_ok & (w_all > 0.0)
        sig_rows = np.flatnonzero(sig_mask)
        n_sig = int(sig_rows.size)

        if n_sig == 0:
            return EventEvaluationResult(
                n_events=n_ev,
                n_signal=0,
                signal_mask=sig_mask,
                signal_weight_sum=0.0,
                counts_183=np.zeros(N_GLOBAL_BINS, dtype=np.float64),
                p_true_183=np.zeros(N_GLOBAL_BINS, dtype=np.float64),
                bin_indices_per_signal=np.zeros((0, N_BLOCKS), dtype=np.int32),
                signal_weights=np.zeros(0, dtype=np.float64),
            )

        # 2. Extract exact sorted proton kinematics & muon-proton opening angles on signal rows
        w_sig = w_all[sig_rows]
        n_p = n_sig_p[sig_rows].astype(np.int32)
        p3_sig = p3[sig_rows]          # (N_sig, S, 3)
        pmag_sig = pmag[sig_rows]      # (N_sig, S)
        is_sp_sig = is_sig_p[sig_rows] # (N_sig, S)

        # Muon unit direction
        mu_p3 = p3_sig[np.arange(n_sig), mu_idx[sig_rows]]
        mu_u = mu_p3 / np.maximum(np.linalg.norm(mu_p3, axis=-1, keepdims=True), 1e-12)

        # Sort signal protons descending by momentum
        p_sort_key = np.where(is_sp_sig, pmag_sig, -1.0)
        order_desc = np.argsort(-p_sort_key, axis=1)  # (N_sig, S)
        k_keep = min(4, n_slots)
        top_idx = order_desc[:, :k_keep]

        p_top = np.full((n_sig, 4), np.nan, dtype=np.float64)
        cos_top = np.full((n_sig, 4), np.nan, dtype=np.float64)
        for k in range(k_keep):
            idx_k = top_idx[:, k]
            valid_k = is_sp_sig[np.arange(n_sig), idx_k]
            pk_mag = pmag_sig[np.arange(n_sig), idx_k]
            pk_p3 = p3_sig[np.arange(n_sig), idx_k]
            pk_u = pk_p3 / np.maximum(pk_mag[:, None], 1e-12)
            ck = np.clip(np.sum(mu_u * pk_u, axis=-1), -1.0, 1.0)
            p_top[valid_k, k] = pk_mag[valid_k]
            cos_top[valid_k, k] = ck[valid_k]

        # Exact E_avail = sum_{j=1}^{N_p} (sqrt(p_j^2 + m_p^2) - m_p) over ALL signal protons
        tp_all = np.where(
            is_sp_sig,
            np.sqrt(pmag_sig * pmag_sig + PROTON_MASS_GEV * PROTON_MASS_GEV) - PROTON_MASS_GEV,
            0.0,
        )
        e_avail = np.sum(tp_all, axis=1)

        obs_map: Dict[str, np.ndarray] = {
            "p_p1": p_top[:, 0],
            "p_p2": p_top[:, 1],
            "p_p3": p_top[:, 2],
            "p_p4": p_top[:, 3],
            "cos_theta_mup1": cos_top[:, 0],
            "cos_theta_mup2": cos_top[:, 1],
            "cos_theta_mup3": cos_top[:, 2],
            "cos_theta_mup4": cos_top[:, 3],
            "E_avail": e_avail,
        }

        # 3. Assign every signal event to its exact global bin in each of the 11 blocks
        bin_idx_per_sig = np.full((n_sig, N_BLOCKS), -1, dtype=np.int32)
        counts_183 = np.zeros(N_GLOBAL_BINS, dtype=np.float64)

        for b in range(1, N_BLOCKS + 1):
            b_bins = self.bins_by_block[b]
            assigned = np.zeros(n_sig, dtype=bool)
            # Determine last (highest) kinematic bin per slice so exact upper boundary (e.g. p=1.0, cos=1.0) is included
            max_hi_by_group: Dict[Tuple[int, Optional[int]], float] = {}
            for entry in b_bins:
                if entry["is_placeholder"]:
                    continue
                grp = (int(entry["np_min"]), entry["np_max"]) if entry["kind"] == "kin_in_mult" else (0, None)
                hi = float(entry["kin_hi"])
                if grp not in max_hi_by_group or hi > max_hi_by_group[grp]:
                    max_hi_by_group[grp] = hi

            for entry in b_bins:
                gbin = int(entry["global_bin"])
                np_min = int(entry["np_min"])
                np_max = entry["np_max"]
                m_np = (n_p >= np_min) & (True if np_max is None else (n_p <= int(np_max)))
                if entry["is_placeholder"]:
                    hit = m_np & (~assigned)
                else:
                    x = obs_map[entry["kin_var"]]
                    lo = float(entry["kin_lo"])
                    hi = float(entry["kin_hi"])
                    grp = (np_min, np_max) if entry["kind"] == "kin_in_mult" else (0, None)
                    is_uppermost = abs(hi - max_hi_by_group[grp]) <= 1e-12
                    if entry["kin_var"] == "E_avail" and is_uppermost:
                        # Overflow slice E_avail >= 0.400 GeV (tabulated upper edge 10.0 GeV)
                        m_kin = (~np.isnan(x)) & (x >= lo)
                    elif is_uppermost:
                        m_kin = (~np.isnan(x)) & (x >= lo) & (x <= hi + 1e-12)
                    else:
                        m_kin = (~np.isnan(x)) & (x >= lo) & (x < hi)
                    hit = m_np & m_kin & (~assigned)

                if np.any(hit):
                    bin_idx_per_sig[hit, b - 1] = gbin
                    assigned[hit] = True
                    counts_183[gbin] = float(np.sum(w_sig[hit]))

            if not np.all(assigned):
                n_miss = int(np.sum(~assigned))
                bad_i = int(np.flatnonzero(~assigned)[0])
                raise RuntimeError(
                    f"Block {b} left {n_miss} signal events unassigned! "
                    f"First unassigned: N_p={n_p[bad_i]}, p_p1={p_top[bad_i,0]:.6f}, "
                    f"cos1={cos_top[bad_i,0]:.6f}, E_avail={e_avail[bad_i]:.6f}"
                )

        w_sum = float(np.sum(w_sig))
        p_true_183 = counts_183 / w_sum
        return EventEvaluationResult(
            n_events=n_ev,
            n_signal=n_sig,
            signal_mask=sig_mask,
            signal_weight_sum=w_sum,
            counts_183=counts_183,
            p_true_183=p_true_183,
            bin_indices_per_signal=bin_idx_per_sig,
            signal_weights=w_sig,
        )


@dataclass
class MicroBooNE260940237SplitTarget:
    """Exact range- and shape-projected target & opaque-split Woodbury profile for a block split."""

    split_name: str
    blocks: Tuple[int, ...]
    bin_indices: np.ndarray         # (M_sub,) global bin indices in [0, 183)
    gof_mask: np.ndarray            # (M_sub,) bool
    ac_sub: np.ndarray              # (M_sub, M_sub) block-diagonal A_C
    u_sub: np.ndarray               # (M_sub, M_sub) block-diagonal unfolding matrix U
    u_sub_inv: np.ndarray           # (M_sub, M_sub)
    vr_sub: np.ndarray              # (M_sub, r) range basis in reconstructed space
    t_map: np.ndarray               # (r, M_sub) = vr_sub^T @ u_sub_inv
    c_norm: np.ndarray              # (r,) symmetric block-mean norm vector in T-space
    q_shape: np.ndarray             # (r, ndof) exact orthonormal shape basis (ndof = r - 1)
    d_raw: np.ndarray               # (M_sub,) raw Hist_Data values on this split
    y_data: np.ndarray              # (ndof,) exact shape-projected data vector
    c_tot_shape: np.ndarray         # (ndof, ndof) exact shape-projected total covariance
    c_stat_shape: np.ndarray        # (ndof, ndof) exact shape-projected statistical covariance
    c_syst_shape: np.ndarray        # (ndof, ndof) exact shape-projected systematic covariance
    source_covs_shape: Dict[str, np.ndarray]  # per-source shape-projected covariances
    woodbury_raw: WoodburyProfile   # opaque-split Woodbury with mc_var_scale=0.0 (exact data metric)
    woodbury_reg: WoodburyProfile   # opaque-split Woodbury with regularized C_stat for gn93 fitting
    generator_titles: Dict[str, str]
    generator_y_shape: Dict[str, np.ndarray]
    generator_chi2_exact: Dict[str, float]
    generator_chi2_woodbury_raw: Dict[str, float]
    generator_chi2_woodbury_reg: Dict[str, float]
    null_eigenvalue_ratio: float

    @property
    def ndof(self) -> int:
        return int(self.y_data.shape[0])

    def project_folded_vector(self, y_folded_183: np.ndarray) -> np.ndarray:
        """Project an already A_C-folded 183-bin (or M_sub-bin) cross-section vector into shape space."""
        v = np.asarray(y_folded_183, dtype=np.float64)
        v_sub = v[self.bin_indices] if v.shape[0] == N_GLOBAL_BINS else v
        v_t = self.t_map @ v_sub
        norm = float(self.c_norm @ v_t)
        if norm <= 0.0:
            raise ValueError(f"Non-positive projected normalization: {norm}")
        return self.q_shape.T @ (v_t / norm)

    def project_truth_probs(self, p_true_183: np.ndarray) -> np.ndarray:
        """Apply exact A_C folding, T range projection, and shape normalization to truth bin probs."""
        p = np.asarray(p_true_183, dtype=np.float64)
        p_sub = p[self.bin_indices] if p.shape[0] == N_GLOBAL_BINS else p
        folded = self.ac_sub @ p_sub
        return self.project_folded_vector(folded)

    def truth_probs_jacobian(self, p_true_183: np.ndarray) -> np.ndarray:
        """Exact analytical Jacobian ``d(y_shape) / d(p_true_sub)`` of shape ``(ndof, M_sub)``."""
        p = np.asarray(p_true_183, dtype=np.float64)
        p_sub = p[self.bin_indices] if p.shape[0] == N_GLOBAL_BINS else p
        m_lin = self.t_map @ self.ac_sub  # (r, M_sub)
        v_t = m_lin @ p_sub               # (r,)
        norm = float(self.c_norm @ v_t)
        if norm <= 0.0:
            raise ValueError(f"Non-positive projected normalization: {norm}")
        v_hat = v_t / norm
        j_t = (np.eye(v_t.size, dtype=np.float64) - np.outer(v_hat, self.c_norm)) / norm
        return (self.q_shape.T @ j_t) @ m_lin

    def propagate_truth_cov(self, p_true_183: np.ndarray, cov_truth_183: np.ndarray) -> np.ndarray:
        """Propagate a truth-space MC-bank covariance ``(183, 183)`` into the exact ``(ndof, ndof)`` shape space."""
        j = self.truth_probs_jacobian(p_true_183)
        c_sub = cov_truth_183[np.ix_(self.bin_indices, self.bin_indices)]
        c_sh = j @ c_sub @ j.T
        return 0.5 * (c_sh + c_sh.T)

    def score_truth_probs(self, p_true_183: np.ndarray) -> Dict[str, float]:
        """Compute exact shape-only chi2 (exact data cov, Woodbury raw, Woodbury reg) for truth probs."""
        y_pred = self.project_truth_probs(p_true_183)
        resid = self.y_data - y_pred
        chi2_exact = float(resid @ np.linalg.solve(self.c_tot_shape, resid))
        chi2_wb_raw = float(self.woodbury_raw.profiled_chi2(resid))
        chi2_wb_reg = float(self.woodbury_reg.profiled_chi2(resid))
        nu_hat = self.woodbury_reg.profile_nu(resid, residual_convention="data_minus_model")
        return {
            "ndof": int(self.ndof),
            "chi2_exact": chi2_exact,
            "chi2_per_ndof_exact": chi2_exact / self.ndof,
            "chi2_woodbury_raw": chi2_wb_raw,
            "chi2_woodbury_reg": chi2_wb_reg,
            "nu_hat_l2": float(np.linalg.norm(nu_hat)),
            "nu_hat_max_abs": float(np.max(np.abs(nu_hat))),
        }

    def save_npz(self, out_path: str | Path) -> Path:
        """Serialize target bundle with ``woodbury_gn93.py``-compatible keys + provenance."""
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        gen_names = sorted(self.generator_y_shape.keys())
        gen_matrix = np.stack([self.generator_y_shape[k] for k in gen_names], axis=0)
        gen_chi2_ex = np.array([self.generator_chi2_exact[k] for k in gen_names], dtype=np.float64)
        gen_chi2_wb = np.array([self.generator_chi2_woodbury_raw[k] for k in gen_names], dtype=np.float64)
        np.savez(
            out,
            split_name=np.array(self.split_name),
            blocks=np.asarray(self.blocks, dtype=np.int32),
            bin_indices=self.bin_indices.astype(np.int32),
            gof_mask=self.gof_mask.astype(bool),
            ac_sub=self.ac_sub,
            u_sub=self.u_sub,
            u_sub_inv=self.u_sub_inv,
            vr_sub=self.vr_sub,
            t_map=self.t_map,
            c_norm=self.c_norm,
            q_shape=self.q_shape,
            d_raw=self.d_raw,
            y_data=self.y_data,
            c_tot_shape=self.c_tot_shape,
            c_stat_shape=self.c_stat_shape,
            c_syst_shape=self.c_syst_shape,
            # Standard woodbury_gn93.py / uq_fast contract keys (from regularized opaque-split profile)
            woodbury_c_base=self.woodbury_reg.c_base,
            woodbury_c_stat_reg=self.woodbury_reg.c_base,
            woodbury_c_base_kind=np.array("opaque_split_c_stat_reg_plus_rem_diag"),
            woodbury_j_det=self.woodbury_reg.j_det,
            woodbury_w_wood=self.woodbury_reg.w_wood,
            woodbury_nu_op=self.woodbury_reg.nu_op,
            woodbury_mode=np.array("opaque_split"),
            # Also store unregularized exact-data opaque-split Woodbury for reference scoring
            woodbury_raw_c_base=self.woodbury_raw.c_base,
            woodbury_raw_j_det=self.woodbury_raw.j_det,
            woodbury_raw_w_wood=self.woodbury_raw.w_wood,
            woodbury_raw_nu_op=self.woodbury_raw.nu_op,
            # Shipped 17 generator baselines projected into this exact space
            generator_keys=np.asarray(gen_names),
            generator_titles=np.asarray([self.generator_titles[k] for k in gen_names]),
            generator_y_shape=gen_matrix,
            generator_chi2_exact=gen_chi2_ex,
            generator_chi2_woodbury_raw=gen_chi2_wb,
            null_eigenvalue_ratio=np.array(self.null_eigenvalue_ratio, dtype=np.float64),
        )
        return out


def build_split_target_from_root(
    root_path: str | Path,
    *,
    split_name: str = "split_a_train",
    blocks: Optional[Sequence[int]] = None,
    var_frac: float = 0.9995,
    mc_var_scale: float = 0.5,
    diag_floor_rel: float = 1e-6,
) -> MicroBooNE260940237SplitTarget:
    """Build an exact range- & shape-projected target + opaque-split Woodbury profile from DataRelease.root."""
    import uproot

    if blocks is None:
        if split_name not in SPLIT_PRESETS:
            raise ValueError(f"Unknown split_name={split_name!r}; expected one of {sorted(SPLIT_PRESETS)}")
        chosen_blocks = SPLIT_PRESETS[split_name]
    else:
        chosen_blocks = tuple(int(b) for b in blocks)
    if not chosen_blocks or any(b < 1 or b > N_BLOCKS for b in chosen_blocks):
        raise ValueError(f"Invalid blocks: {chosen_blocks}")

    with uproot.open(str(root_path)) as f:
        names = [k.split(";")[0] for k in f.keys()]
        data_all = np.asarray(f["Hist_Data"].values(), dtype=np.float64)
        blk_all = np.asarray(f["Bin_Block_Index"].values(), dtype=np.int64)
        gof_all = np.asarray(f["Bin_GoF_Mask"].values(), dtype=bool)
        ac_all = np.asarray(f["Additional_Smearing_Matrix"].values(), dtype=np.float64)
        u_all = np.asarray(f["Unfolding_Matrix"].values(), dtype=np.float64)
        om_all = np.asarray(f["Combination_Matrix"].values(), dtype=np.float64)
        c_tot_all = np.asarray(f["Cov_Total"].values(), dtype=np.float64)

        source_covs_all: Dict[str, np.ndarray] = {}
        for k in STAT_COV_KEYS + SYST_COV_KEYS:
            source_covs_all[k] = np.asarray(f[k].values(), dtype=np.float64)

        c_stat_all = sum(source_covs_all[k] for k in STAT_COV_KEYS)
        c_syst_all = sum(source_covs_all[k] for k in SYST_COV_KEYS)

        # Verify exact covariance closure before proceeding
        closure_rel = float(np.max(np.abs(c_tot_all - (c_stat_all + c_syst_all))) / np.max(np.abs(c_tot_all)))
        if closure_rel > 1e-12:
            raise RuntimeError(f"Cov_Total != C_stat + C_syst (rel err {closure_rel:.3e})")

        pred_keys = [n for n in names if n.startswith("Hist_") and n not in NOT_A_PREDICTION]
        preds_all = {k: np.asarray(f[k].values(), dtype=np.float64) for k in pred_keys}
        pred_titles = {k: str(f[k].title) for k in pred_keys}

    idx = np.flatnonzero(np.isin(blk_all, chosen_blocks))
    ac_sub = ac_all[np.ix_(idx, idx)]
    u_sub = u_all[np.ix_(idx, idx)]
    u_sub_inv = np.linalg.inv(u_sub)
    c_tot_sub = c_tot_all[np.ix_(idx, idx)]
    c_stat_sub = c_stat_all[np.ix_(idx, idx)]

    # Verify zero leakage across the split boundary in A_C and U
    other = np.flatnonzero(~np.isin(blk_all, chosen_blocks))
    if other.size > 0:
        leak_ac = float(np.max(np.abs(ac_all[np.ix_(idx, other)])))
        leak_u = float(np.max(np.abs(u_all[np.ix_(idx, other)])))
        if leak_ac > 0.0 or leak_u > 0.0:
            raise RuntimeError(f"Non-zero block leakage detected: A_C={leak_ac:.3e}, U={leak_u:.3e}")

    # Range basis in reconstructed space
    if len(chosen_blocks) == N_BLOCKS:
        ev_om, vec_om = np.linalg.eigh(om_all)
        vr_sub = vec_om[:, ev_om > EIGEN_THRESHOLD * ev_om[-1]]
    else:
        cs_reco = u_sub_inv @ c_stat_sub @ u_sub_inv.T
        cs_reco = 0.5 * (cs_reco + cs_reco.T)
        ev_cs, vec_cs = np.linalg.eigh(cs_reco)
        vr_sub = vec_cs[:, ev_cs > EIGEN_THRESHOLD * ev_cs[-1]]

    t_map = vr_sub.T @ u_sub_inv  # (r, M_sub)
    r_dim = int(t_map.shape[0])

    # Symmetric block-mean normalization functional in T-space
    e_all = np.ones(idx.size, dtype=np.float64) / float(len(chosen_blocks))
    c_norm = vr_sub.T @ e_all

    d_raw = data_all[idx]
    d_t = t_map @ d_raw
    n_t = float(c_norm @ d_t)
    d_hat = d_t / n_t
    j_t = (np.eye(r_dim, dtype=np.float64) - np.outer(d_hat, c_norm)) / n_t

    c_tot_t = t_map @ c_tot_sub @ t_map.T

    c_tot_sh_r = j_t @ c_tot_t @ j_t.T
    c_tot_sh_r = 0.5 * (c_tot_sh_r + c_tot_sh_r.T)
    ev_s, vec_s = np.linalg.eigh(c_tot_sh_r)
    null_ratio = float(ev_s[0] / ev_s[-1])
    if abs(null_ratio) > 1e-12:
        raise RuntimeError(f"Expected exact 1-D normalization nullspace, got ev[0]/ev[-1]={null_ratio:.3e}")

    # Orthonormal (r - 1)-D shape basis orthogonal to c_norm
    q_shape = vec_s[:, 1:]
    c_tot_shape = 0.5 * ((q_shape.T @ c_tot_sh_r @ q_shape) + (q_shape.T @ c_tot_sh_r @ q_shape).T)

    def _proj_cov(c_full_183: np.ndarray) -> np.ndarray:
        c_sub = c_full_183[np.ix_(idx, idx)]
        m = q_shape.T @ (j_t @ (t_map @ c_sub @ t_map.T) @ j_t.T) @ q_shape
        return 0.5 * (m + m.T)

    c_stat_shape = _proj_cov(c_stat_all)
    c_syst_shape = _proj_cov(c_syst_all)
    source_covs_shape = {k: _proj_cov(v) for k, v in source_covs_all.items()}

    y_data = q_shape.T @ d_hat

    # Scale-aware diag floor so tiny normalized-shape coordinates are never drowned by an absolute floor
    diag_floor = float(diag_floor_rel * np.median(np.diag(c_stat_shape)))
    wb_raw = build_opaque_woodbury_from_split(
        c_stat_shape,
        c_syst_shape,
        var_frac=var_frac,
        mc_var_scale=0.0,
        diag_floor=diag_floor,
    )
    wb_reg = build_opaque_woodbury_from_split(
        c_stat_shape,
        c_syst_shape,
        var_frac=var_frac,
        mc_var_scale=mc_var_scale,
        diag_floor=diag_floor,
    )

    gen_y: Dict[str, np.ndarray] = {}
    gen_c_ex: Dict[str, float] = {}
    gen_c_wb_raw: Dict[str, float] = {}
    gen_c_wb_reg: Dict[str, float] = {}
    for k, p_vec in preds_all.items():
        p_t = t_map @ p_vec[idx]
        p_hat = p_t / float(c_norm @ p_t)
        yk = q_shape.T @ p_hat
        res = y_data - yk
        gen_y[k] = yk
        gen_c_ex[k] = float(res @ np.linalg.solve(c_tot_shape, res))
        gen_c_wb_raw[k] = float(wb_raw.profiled_chi2(res))
        gen_c_wb_reg[k] = float(wb_reg.profiled_chi2(res))

    return MicroBooNE260940237SplitTarget(
        split_name=split_name,
        blocks=chosen_blocks,
        bin_indices=idx,
        gof_mask=gof_all[idx],
        ac_sub=ac_sub,
        u_sub=u_sub,
        u_sub_inv=u_sub_inv,
        vr_sub=vr_sub,
        t_map=t_map,
        c_norm=c_norm,
        q_shape=q_shape,
        d_raw=d_raw,
        y_data=y_data,
        c_tot_shape=c_tot_shape,
        c_stat_shape=c_stat_shape,
        c_syst_shape=c_syst_shape,
        source_covs_shape=source_covs_shape,
        woodbury_raw=wb_raw,
        woodbury_reg=wb_reg,
        generator_titles=pred_titles,
        generator_y_shape=gen_y,
        generator_chi2_exact=gen_c_ex,
        generator_chi2_woodbury_raw=gen_c_wb_raw,
        generator_chi2_woodbury_reg=gen_c_wb_reg,
        null_eigenvalue_ratio=null_ratio,
    )


def _extract_positive_eigenfactors(
    c_mat: np.ndarray,
    *,
    var_frac: float,
    max_rank: Optional[int] = None,
    orient_ref: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Decompose a symmetric PSD covariance into leading eigenfactors + non-negative diagonal remainder."""
    cm = 0.5 * (np.asarray(c_mat, dtype=np.float64) + np.asarray(c_mat, dtype=np.float64).T)
    ev, vec = np.linalg.eigh(cm)
    order = np.argsort(ev)[::-1]
    ev = ev[order]
    vec = vec[:, order]
    pos = ev > 1e-12 * max(float(ev.max()), 1e-30)
    ev_pos = ev[pos]
    vec_pos = vec[:, pos]
    if ev_pos.size == 0:
        return np.zeros((cm.shape[0], 0), dtype=np.float64), np.maximum(np.diag(cm), 0.0), 0.0
    pos_trace = float(np.sum(ev_pos))
    cum = np.cumsum(ev_pos) / pos_trace
    if float(var_frac) >= 1.0:
        k = int(ev_pos.size)
    else:
        k = int(np.searchsorted(cum, float(var_frac)) + 1)
        k = min(k, int(ev_pos.size))
    if max_rank is not None:
        k = min(k, int(max_rank))
    u_top = vec_pos[:, :k].copy()
    for col in range(k):
        v_col = u_top[:, col]
        if orient_ref is not None:
            dot = float(orient_ref @ v_col)
            if abs(dot) > 1e-15:
                if dot < 0.0:
                    u_top[:, col] = -v_col
                continue
        idx_max = int(np.argmax(np.abs(v_col)))
        if v_col[idx_max] < 0.0:
            u_top[:, col] = -v_col
    j_fac = u_top * np.sqrt(ev_pos[:k])[None, :]
    rem_diag = np.maximum(np.diag(cm - j_fac @ j_fac.T), 0.0)
    captured = float(np.sum(ev_pos[:k]) / pos_trace)
    return j_fac, rem_diag, captured


@dataclass
class MicroBooNE260940237RateShapeTarget:
    """Exact range-projected rate+shape target & partitioned (flux+POT, det+other) Woodbury profile.

    Retains absolute normalization in ``10^{-38} cm^2 / Ar`` while projecting out only the exact
    event-sharing nullspace via ``T = V_r^T U^{-1}`` (145 DoF on ``full``, 94 on ``split_a_train``,
    55 on ``split_a_holdout``, 81 on ``split_b_train``, 68 on ``split_b_holdout``).
    """

    split_name: str
    blocks: Tuple[int, ...]
    bin_indices: np.ndarray         # (M_sub,) global bin indices in [0, 183)
    gof_mask: np.ndarray            # (M_sub,) bool
    ac_sub: np.ndarray              # (M_sub, M_sub) block-diagonal A_C
    u_sub: np.ndarray               # (M_sub, M_sub) block-diagonal unfolding matrix U
    u_sub_inv: np.ndarray           # (M_sub, M_sub)
    vr_sub: np.ndarray              # (M_sub, r) range basis in reconstructed space
    t_map: np.ndarray               # (r, M_sub) = vr_sub^T @ u_sub_inv
    d_raw: np.ndarray               # (M_sub,) raw Hist_Data values on this split (1e-38 cm^2/Ar)
    y_data: np.ndarray              # (r,) = t_map @ d_raw
    c_tot_rs: np.ndarray            # (r, r) exact range-projected Cov_Total
    c_stat_rs: np.ndarray           # (r, r) exact range-projected Cov_Stats
    c_syst_rs: np.ndarray           # (r, r) exact range-projected Cov_Syst
    c_flux_pot_rs: np.ndarray       # (r, r) exact range-projected (Cov_Flux + Cov_POT)
    c_det_other_rs: np.ndarray      # (r, r) exact range-projected remaining systematics
    source_covs_rs: Dict[str, np.ndarray]
    n_flux: int
    j_flux: np.ndarray              # (r, n_flux) flux + POT nuisance Jacobian
    j_det_only: np.ndarray          # (r, n_det) detector + other xsec/reint/ntargets Jacobian
    rem_flux_diag: np.ndarray       # (r,) non-negative diagonal remainder of c_flux_pot_rs
    rem_det_diag: np.ndarray        # (r,) non-negative diagonal remainder of c_det_other_rs
    nu_op_flux: np.ndarray          # (n_flux, r) = woodbury_reg.nu_op[:n_flux]
    raw_nu_op_flux: np.ndarray      # (n_flux, r) = woodbury_raw.nu_op[:n_flux]
    woodbury_raw: WoodburyProfile   # partitioned Woodbury with mc_var_scale=0.0
    woodbury_reg: WoodburyProfile   # partitioned Woodbury with regularized C_stat
    generator_titles: Dict[str, str]
    generator_y_rs: Dict[str, np.ndarray]
    generator_chi2_exact: Dict[str, float]
    generator_chi2_woodbury_raw: Dict[str, float]
    generator_chi2_woodbury_reg: Dict[str, float]
    flux_var_captured: float = 1.0
    det_var_captured: float = 1.0

    @property
    def ndof(self) -> int:
        return int(self.y_data.shape[0])

    def project_folded_vector(self, y_folded_183: np.ndarray) -> np.ndarray:
        """Project an already A_C-folded 183-bin (or M_sub-bin) cross-section vector into range space."""
        v = np.asarray(y_folded_183, dtype=np.float64)
        v_sub = v[self.bin_indices] if (v.shape[0] == N_GLOBAL_BINS and self.bin_indices.size != N_GLOBAL_BINS) else v
        return self.t_map @ v_sub

    def project_truth_xsec(self, sigma_true_183: np.ndarray) -> np.ndarray:
        """Apply exact A_C folding and T range projection to unfolded truth cross sections (1e-38 cm^2/Ar)."""
        s = np.asarray(sigma_true_183, dtype=np.float64)
        s_sub = s[self.bin_indices] if (s.shape[0] == N_GLOBAL_BINS and self.bin_indices.size != N_GLOBAL_BINS) else s
        return self.t_map @ (self.ac_sub @ s_sub)

    def truth_xsec_jacobian(self) -> np.ndarray:
        """Exact constant linear Jacobian ``d(y_rs) / d(sigma_true_sub) = T @ A_C`` of shape ``(r, M_sub)``."""
        return self.t_map @ self.ac_sub

    def propagate_truth_cov(self, cov_truth_xsec_183: np.ndarray) -> np.ndarray:
        """Propagate a truth-space cross-section covariance ``(183, 183)`` (or ``(M_sub, M_sub)``) into range space."""
        c = np.asarray(cov_truth_xsec_183, dtype=np.float64)
        if c.shape == (N_GLOBAL_BINS, N_GLOBAL_BINS) and self.bin_indices.size != N_GLOBAL_BINS:
            c_sub = c[np.ix_(self.bin_indices, self.bin_indices)]
        else:
            c_sub = c
        j = self.truth_xsec_jacobian()
        c_rs = j @ c_sub @ j.T
        return 0.5 * (c_rs + c_rs.T)

    def score_truth_xsec(self, sigma_true_183: np.ndarray) -> Dict[str, Any]:
        """Compute exact rate+shape chi2 (exact data cov, Woodbury raw, Woodbury reg) and profiled flux pull."""
        y_pred = self.project_truth_xsec(sigma_true_183)
        resid = self.y_data - y_pred
        chi2_exact = float(resid @ np.linalg.solve(self.c_tot_rs, resid))
        chi2_wb_raw = float(self.woodbury_raw.profiled_chi2(resid))
        chi2_wb_reg = float(self.woodbury_reg.profiled_chi2(resid))
        nu_hat = self.woodbury_reg.profile_nu(resid, residual_convention="data_minus_model")
        nu_flux_hat = nu_hat[: self.n_flux]
        return {
            "ndof": int(self.ndof),
            "chi2_exact": chi2_exact,
            "chi2_per_ndof_exact": chi2_exact / self.ndof,
            "chi2_woodbury_raw": chi2_wb_raw,
            "chi2_woodbury_reg": chi2_wb_reg,
            "nu_flux_hat": nu_flux_hat,
            "nu_flux_l2": float(np.linalg.norm(nu_flux_hat)),
            "nu_hat_l2": float(np.linalg.norm(nu_hat)),
            "nu_hat_max_abs": float(np.max(np.abs(nu_hat))) if nu_hat.size > 0 else 0.0,
            "y_pred": y_pred,
        }

    def save_npz(self, out_path: str | Path) -> Path:
        """Serialize rate+shape target bundle with partitioned flux/detector Woodbury operators + baselines."""
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        gen_names = sorted(self.generator_y_rs.keys())
        gen_matrix = np.stack([self.generator_y_rs[k] for k in gen_names], axis=0)
        gen_chi2_ex = np.array([self.generator_chi2_exact[k] for k in gen_names], dtype=np.float64)
        gen_chi2_wb_raw = np.array([self.generator_chi2_woodbury_raw[k] for k in gen_names], dtype=np.float64)
        gen_chi2_wb_reg = np.array([self.generator_chi2_woodbury_reg[k] for k in gen_names], dtype=np.float64)
        np.savez(
            out,
            observable_mode=np.array("rate_shape"),
            split_name=np.array(self.split_name),
            blocks=np.asarray(self.blocks, dtype=np.int32),
            bin_indices=self.bin_indices.astype(np.int32),
            gof_mask=self.gof_mask.astype(bool),
            ac_sub=self.ac_sub,
            u_sub=self.u_sub,
            u_sub_inv=self.u_sub_inv,
            vr_sub=self.vr_sub,
            t_map=self.t_map,
            d_raw=self.d_raw,
            y_data=self.y_data,
            c_tot_rs=self.c_tot_rs,
            c_stat_rs=self.c_stat_rs,
            c_syst_rs=self.c_syst_rs,
            c_flux_pot_rs=self.c_flux_pot_rs,
            c_det_other_rs=self.c_det_other_rs,
            c_flux_rs=self.source_covs_rs["Cov_Flux"],
            c_pot_rs=self.source_covs_rs["Cov_POT"],
            # Partitioned flux + detector Woodbury operators
            woodbury_n_flux=np.array(self.n_flux, dtype=np.int32),
            woodbury_j_flux=self.j_flux,
            woodbury_j_det_only=self.j_det_only,
            woodbury_rem_flux_diag=self.rem_flux_diag,
            woodbury_rem_det_diag=self.rem_det_diag,
            woodbury_nu_op_flux=self.nu_op_flux,
            woodbury_raw_nu_op_flux=self.raw_nu_op_flux,
            # Standard woodbury_gn93.py / uq_fast contract keys (from regularized partitioned profile)
            woodbury_c_base=self.woodbury_reg.c_base,
            woodbury_c_stat_reg=self.woodbury_reg.c_base,
            woodbury_c_base_kind=np.array("partitioned_split_c_stat_reg_plus_rem_diag"),
            woodbury_j_det=self.woodbury_reg.j_det,
            woodbury_w_wood=self.woodbury_reg.w_wood,
            woodbury_nu_op=self.woodbury_reg.nu_op,
            woodbury_k_nu=self.woodbury_reg.k_nu,
            woodbury_mode=np.array("partitioned_split"),
            # Unregularized exact-data partitioned Woodbury for reference scoring
            woodbury_raw_c_base=self.woodbury_raw.c_base,
            woodbury_raw_j_det=self.woodbury_raw.j_det,
            woodbury_raw_w_wood=self.woodbury_raw.w_wood,
            woodbury_raw_nu_op=self.woodbury_raw.nu_op,
            woodbury_raw_k_nu=self.woodbury_raw.k_nu,
            # Shipped 17 generator baselines projected into range space
            generator_keys=np.asarray(gen_names),
            generator_titles=np.asarray([self.generator_titles[k] for k in gen_names]),
            generator_y_rs=gen_matrix,
            generator_chi2_exact=gen_chi2_ex,
            generator_chi2_woodbury_raw=gen_chi2_wb_raw,
            generator_chi2_woodbury_reg=gen_chi2_wb_reg,
            flux_var_captured=np.array(self.flux_var_captured, dtype=np.float64),
            det_var_captured=np.array(self.det_var_captured, dtype=np.float64),
        )
        return out


def build_rate_shape_target_from_root(
    root_path: str | Path,
    *,
    split_name: str = "split_a_train",
    blocks: Optional[Sequence[int]] = None,
    flux_var_frac: float = 0.9999,
    det_var_frac: float = 0.9995,
    max_flux_rank: Optional[int] = 6,
    mc_var_scale: float = 0.5,
    diag_floor_rel: float = 1e-6,
) -> MicroBooNE260940237RateShapeTarget:
    """Build an exact range-projected rate+shape target + partitioned (flux, det) Woodbury profile."""
    import uproot

    if blocks is None:
        if split_name not in SPLIT_PRESETS:
            raise ValueError(f"Unknown split_name={split_name!r}; expected one of {sorted(SPLIT_PRESETS)}")
        chosen_blocks = SPLIT_PRESETS[split_name]
    else:
        chosen_blocks = tuple(int(b) for b in blocks)
    if not chosen_blocks or any(b < 1 or b > N_BLOCKS for b in chosen_blocks):
        raise ValueError(f"Invalid blocks: {chosen_blocks}")

    with uproot.open(str(root_path)) as f:
        names = [k.split(";")[0] for k in f.keys()]
        data_all = np.asarray(f["Hist_Data"].values(), dtype=np.float64)
        blk_all = np.asarray(f["Bin_Block_Index"].values(), dtype=np.int64)
        gof_all = np.asarray(f["Bin_GoF_Mask"].values(), dtype=bool)
        ac_all = np.asarray(f["Additional_Smearing_Matrix"].values(), dtype=np.float64)
        u_all = np.asarray(f["Unfolding_Matrix"].values(), dtype=np.float64)
        om_all = np.asarray(f["Combination_Matrix"].values(), dtype=np.float64)
        c_tot_all = np.asarray(f["Cov_Total"].values(), dtype=np.float64)

        source_covs_all: Dict[str, np.ndarray] = {}
        for k in STAT_COV_KEYS + SYST_COV_KEYS:
            source_covs_all[k] = np.asarray(f[k].values(), dtype=np.float64)

        c_stat_all = sum(source_covs_all[k] for k in STAT_COV_KEYS)
        c_syst_all = sum(source_covs_all[k] for k in SYST_COV_KEYS)

        closure_rel = float(np.max(np.abs(c_tot_all - (c_stat_all + c_syst_all))) / np.max(np.abs(c_tot_all)))
        if closure_rel > 1e-12:
            raise RuntimeError(f"Cov_Total != C_stat + C_syst (rel err {closure_rel:.3e})")

        pred_keys = [n for n in names if n.startswith("Hist_") and n not in NOT_A_PREDICTION]
        preds_all = {k: np.asarray(f[k].values(), dtype=np.float64) for k in pred_keys}
        pred_titles = {k: str(f[k].title) for k in pred_keys}

    idx = np.flatnonzero(np.isin(blk_all, chosen_blocks))
    ac_sub = ac_all[np.ix_(idx, idx)]
    u_sub = u_all[np.ix_(idx, idx)]
    u_sub_inv = np.linalg.inv(u_sub)
    c_stat_sub = c_stat_all[np.ix_(idx, idx)]

    other = np.flatnonzero(~np.isin(blk_all, chosen_blocks))
    if other.size > 0:
        leak_ac = float(np.max(np.abs(ac_all[np.ix_(idx, other)])))
        leak_u = float(np.max(np.abs(u_all[np.ix_(idx, other)])))
        if leak_ac > 0.0 or leak_u > 0.0:
            raise RuntimeError(f"Non-zero block leakage detected: A_C={leak_ac:.3e}, U={leak_u:.3e}")

    if len(chosen_blocks) == N_BLOCKS:
        ev_om, vec_om = np.linalg.eigh(om_all)
        vr_sub = vec_om[:, ev_om > EIGEN_THRESHOLD * ev_om[-1]]
    else:
        cs_reco = u_sub_inv @ c_stat_sub @ u_sub_inv.T
        cs_reco = 0.5 * (cs_reco + cs_reco.T)
        ev_cs, vec_cs = np.linalg.eigh(cs_reco)
        vr_sub = vec_cs[:, ev_cs > EIGEN_THRESHOLD * ev_cs[-1]]

    t_map = vr_sub.T @ u_sub_inv  # (r, M_sub)
    d_raw = data_all[idx]
    y_data = t_map @ d_raw

    def _proj_rs(c_full_183: np.ndarray) -> np.ndarray:
        c_sub = c_full_183[np.ix_(idx, idx)]
        m = t_map @ c_sub @ t_map.T
        return 0.5 * (m + m.T)

    c_tot_rs = _proj_rs(c_tot_all)
    c_stat_rs = _proj_rs(c_stat_all)
    c_syst_rs = _proj_rs(c_syst_all)
    source_covs_rs = {k: _proj_rs(v) for k, v in source_covs_all.items()}

    c_flux_pot_rs = 0.5 * (
        (source_covs_rs["Cov_Flux"] + source_covs_rs["Cov_POT"])
        + (source_covs_rs["Cov_Flux"] + source_covs_rs["Cov_POT"]).T
    )
    c_det_other_rs = 0.5 * ((c_syst_rs - c_flux_pot_rs) + (c_syst_rs - c_flux_pot_rs).T)

    j_flux, rem_flux_diag, flux_captured = _extract_positive_eigenfactors(
        c_flux_pot_rs,
        var_frac=flux_var_frac,
        max_rank=max_flux_rank,
        orient_ref=y_data,
    )
    j_det_only, rem_det_diag, det_captured = _extract_positive_eigenfactors(
        c_det_other_rs,
        var_frac=det_var_frac,
        max_rank=None,
        orient_ref=None,
    )
    n_flux = int(j_flux.shape[1])
    j_aug = np.hstack([j_flux, j_det_only])
    rem_tot_diag = rem_flux_diag + rem_det_diag

    diag_floor = float(diag_floor_rel * np.median(np.diag(c_stat_rs)))
    wb_raw = build_woodbury_profile(
        c_stat_rs,
        j_aug,
        mc_var_scale=0.0,
        diag_floor=diag_floor,
        c_nonlin=rem_tot_diag,
    )
    wb_reg = build_woodbury_profile(
        c_stat_rs,
        j_aug,
        mc_var_scale=mc_var_scale,
        diag_floor=diag_floor,
        c_nonlin=rem_tot_diag,
    )

    nu_op_flux = wb_reg.nu_op[:n_flux].copy()
    raw_nu_op_flux = wb_raw.nu_op[:n_flux].copy()

    gen_y: Dict[str, np.ndarray] = {}
    gen_c_ex: Dict[str, float] = {}
    gen_c_wb_raw: Dict[str, float] = {}
    gen_c_wb_reg: Dict[str, float] = {}
    for k, p_vec in preds_all.items():
        yk = t_map @ p_vec[idx]
        res = y_data - yk
        gen_y[k] = yk
        gen_c_ex[k] = float(res @ np.linalg.solve(c_tot_rs, res))
        gen_c_wb_raw[k] = float(wb_raw.profiled_chi2(res))
        gen_c_wb_reg[k] = float(wb_reg.profiled_chi2(res))

    return MicroBooNE260940237RateShapeTarget(
        split_name=split_name,
        blocks=chosen_blocks,
        bin_indices=idx,
        gof_mask=gof_all[idx],
        ac_sub=ac_sub,
        u_sub=u_sub,
        u_sub_inv=u_sub_inv,
        vr_sub=vr_sub,
        t_map=t_map,
        d_raw=d_raw,
        y_data=y_data,
        c_tot_rs=c_tot_rs,
        c_stat_rs=c_stat_rs,
        c_syst_rs=c_syst_rs,
        c_flux_pot_rs=c_flux_pot_rs,
        c_det_other_rs=c_det_other_rs,
        source_covs_rs=source_covs_rs,
        n_flux=n_flux,
        j_flux=j_flux,
        j_det_only=j_det_only,
        rem_flux_diag=rem_flux_diag,
        rem_det_diag=rem_det_diag,
        nu_op_flux=nu_op_flux,
        raw_nu_op_flux=raw_nu_op_flux,
        woodbury_raw=wb_raw,
        woodbury_reg=wb_reg,
        generator_titles=pred_titles,
        generator_y_rs=gen_y,
        generator_chi2_exact=gen_c_ex,
        generator_chi2_woodbury_raw=gen_c_wb_raw,
        generator_chi2_woodbury_reg=gen_c_wb_reg,
        flux_var_captured=flux_captured,
        det_var_captured=det_captured,
    )
