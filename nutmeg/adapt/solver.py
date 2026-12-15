"""Multi-channel Stage-2 Woodbury Gauss-Newton and Stage-3 LoRA / full-weight neural solvers.

Consolidates generic multi-nucleus rate+shape GN primitives (``PerNucleusRateConfig``,
``DisjointP0AuditBank``, ``solve_cross_nucleus_xi_gn_step``) with single- and multi-channel
Stage-2 ``(z', theta_rate)`` Woodbury GN and Stage-3 PyTorch autograd neural updates.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import numpy as np
import scipy.linalg as sla
import torch
import torch.nn as nn
import torch.nn.functional as F

from nutmeg.uq.linalg import build_equilibrated_whitener
from nutmeg.uq.rate_flux import (
    BLogSplineRateModel,
    C12LogSplineRateShift,
    interpolate_ar40_spline_delta_to_grid,
)
from nutmeg.uq.tension import MultiExperimentRateShapeTarget

RATE_SHIFT_MODES: Tuple[str, ...] = ("per_nucleus_spline", "shared_z_native_c12", "carried_ar40_spline")


@dataclass(frozen=True)
class PerNucleusRateConfig:
    """Explicit parameter layout & per-nucleus isolation contract for ``[z', theta_ar40, theta_c12 (, theta_p)]``."""

    z_dim: int
    k_ar40: int
    k_c12: int
    rate_shift_mode: str = "per_nucleus_spline"
    k_p: int = 0

    def __post_init__(self) -> None:
        mode = str(self.rate_shift_mode).strip().lower()
        if mode not in RATE_SHIFT_MODES:
            raise ValueError(f"Unsupported rate_shift_mode={self.rate_shift_mode!r}; expected one of {RATE_SHIFT_MODES}")
        if self.z_dim <= 0 or self.k_ar40 < 0 or self.k_c12 < 0 or self.k_p < 0:
            raise ValueError(
                f"Invalid dimensions: z_dim={self.z_dim}, k_ar40={self.k_ar40}, k_c12={self.k_c12}, k_p={self.k_p}"
            )
        if mode != "per_nucleus_spline" and self.k_c12 != 0:
            raise ValueError(f"k_c12 must be 0 when rate_shift_mode={mode!r}, got {self.k_c12}")

    @property
    def d_xi(self) -> int:
        return int(self.z_dim + self.k_ar40 + self.k_c12 + self.k_p)

    @property
    def slice_z(self) -> slice:
        return slice(0, self.z_dim)

    @property
    def slice_ar40(self) -> slice:
        return slice(self.z_dim, self.z_dim + self.k_ar40)

    @property
    def slice_c12(self) -> slice:
        return slice(self.z_dim + self.k_ar40, self.z_dim + self.k_ar40 + self.k_c12)

    @property
    def slice_p(self) -> slice:
        return slice(self.z_dim + self.k_ar40 + self.k_c12, self.d_xi)

    def pack_xi(
        self,
        z: np.ndarray,
        theta_ar40: Optional[np.ndarray] = None,
        theta_c12: Optional[np.ndarray] = None,
        theta_p: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        zv = np.asarray(z, dtype=np.float64).reshape(self.z_dim)
        ta = (
            np.zeros(self.k_ar40, dtype=np.float64)
            if theta_ar40 is None
            else np.asarray(theta_ar40, dtype=np.float64).reshape(self.k_ar40)
        )
        tc = (
            np.zeros(self.k_c12, dtype=np.float64)
            if theta_c12 is None
            else np.asarray(theta_c12, dtype=np.float64).reshape(self.k_c12)
        )
        tp = (
            np.zeros(self.k_p, dtype=np.float64)
            if theta_p is None
            else np.asarray(theta_p, dtype=np.float64).reshape(self.k_p)
        )
        return np.concatenate([zv, ta, tc, tp], axis=0)

    def unpack_xi(self, xi: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        xv = np.asarray(xi, dtype=np.float64).reshape(self.d_xi)
        return xv[self.slice_z].copy(), xv[self.slice_ar40].copy(), xv[self.slice_c12].copy()

    def unpack_xi_full(self, xi: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        xv = np.asarray(xi, dtype=np.float64).reshape(self.d_xi)
        return xv[self.slice_z].copy(), xv[self.slice_ar40].copy(), xv[self.slice_c12].copy(), xv[self.slice_p].copy()

    def embed_p_vec(self, v_z: np.ndarray, v_p: Optional[np.ndarray] = None) -> np.ndarray:
        """Embed a ``nu14_p`` vector ``(v_z, v_p)`` into ``R^{d_xi}`` with exact 0 on ``ar40`` and ``c12``."""
        out = np.zeros(self.d_xi, dtype=np.float64)
        out[self.slice_z] = np.asarray(v_z, dtype=np.float64).reshape(self.z_dim)
        if self.k_p > 0 and v_p is not None:
            out[self.slice_p] = np.asarray(v_p, dtype=np.float64).reshape(self.k_p)
        return out

    def embed_p_scores(self, s_z: np.ndarray, s_p: Optional[np.ndarray] = None) -> np.ndarray:
        """Embed per-event ``nu14_p`` scores ``(N, z_dim)`` + ``(N, k_p)`` -> ``(N, d_xi)``."""
        sz = np.asarray(s_z, dtype=np.float64)
        n = int(sz.shape[0])
        out = np.zeros((n, self.d_xi), dtype=np.float64)
        out[:, self.slice_z] = sz
        if self.k_p > 0 and s_p is not None:
            out[:, self.slice_p] = np.asarray(s_p, dtype=np.float64)
        return out

    def embed_ar40_vec(self, v_z: np.ndarray, v_ar40: Optional[np.ndarray] = None) -> np.ndarray:
        """Embed an ``Ar40``-only vector ``(v_z, v_ar40)`` into ``R^{d_xi}`` with exact 0 on ``theta_c12``."""
        out = np.zeros(self.d_xi, dtype=np.float64)
        out[self.slice_z] = np.asarray(v_z, dtype=np.float64).reshape(self.z_dim)
        if self.k_ar40 > 0 and v_ar40 is not None:
            out[self.slice_ar40] = np.asarray(v_ar40, dtype=np.float64).reshape(self.k_ar40)
        return out

    def embed_ar40_scores(self, s_z: np.ndarray, s_ar40: Optional[np.ndarray] = None) -> np.ndarray:
        """Embed per-event ``Ar40`` scores ``(N, z_dim)`` + ``(N, k_ar40)`` -> ``(N, d_xi)`` (exact 0 on ``c12``)."""
        sz = np.asarray(s_z, dtype=np.float64)
        n = int(sz.shape[0])
        out = np.zeros((n, self.d_xi), dtype=np.float64)
        out[:, self.slice_z] = sz
        if self.k_ar40 > 0 and s_ar40 is not None:
            out[:, self.slice_ar40] = np.asarray(s_ar40, dtype=np.float64)
        return out

    def embed_c12_vec(
        self,
        v_z: np.ndarray,
        *,
        v_c12: Optional[np.ndarray] = None,
        v_carried_ar40: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Embed a ``C12`` vector into ``R^{d_xi}`` respecting strict per-nucleus rate isolation."""
        out = np.zeros(self.d_xi, dtype=np.float64)
        out[self.slice_z] = np.asarray(v_z, dtype=np.float64).reshape(self.z_dim)
        if self.rate_shift_mode == "per_nucleus_spline":
            if self.k_c12 > 0 and v_c12 is not None:
                out[self.slice_c12] = np.asarray(v_c12, dtype=np.float64).reshape(self.k_c12)
        elif self.rate_shift_mode == "carried_ar40_spline":
            if self.k_ar40 > 0 and v_carried_ar40 is not None:
                out[self.slice_ar40] = np.asarray(v_carried_ar40, dtype=np.float64).reshape(self.k_ar40)
        # In shared_z_native_c12 mode, both ar40 and c12 rate slices remain exact 0.0!
        return out

    def embed_c12_scores(
        self,
        s_z: np.ndarray,
        *,
        s_c12: Optional[np.ndarray] = None,
        s_carried_ar40: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Embed per-event ``C12`` scores into ``(N, d_xi)`` respecting strict per-nucleus rate isolation."""
        sz = np.asarray(s_z, dtype=np.float64)
        n = int(sz.shape[0])
        out = np.zeros((n, self.d_xi), dtype=np.float64)
        out[:, self.slice_z] = sz
        if self.rate_shift_mode == "per_nucleus_spline":
            if self.k_c12 > 0 and s_c12 is not None:
                out[:, self.slice_c12] = np.asarray(s_c12, dtype=np.float64)
        elif self.rate_shift_mode == "carried_ar40_spline":
            if self.k_ar40 > 0 and s_carried_ar40 is not None:
                out[:, self.slice_ar40] = np.asarray(s_carried_ar40, dtype=np.float64)
        return out


def compute_c12_rate_delta_and_basis(
    e_gev: np.ndarray,
    *,
    rate_shift_mode: str,
    c12_spline: Optional[C12LogSplineRateShift] = None,
    theta_rate_c12: Optional[np.ndarray] = None,
    ar40_rate_model: Optional[BLogSplineRateModel] = None,
    theta_rate_ar40: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Evaluate additive ``nu14_C12`` log-rate shift & derivatives under the active ``rate_shift_mode``."""
    e = np.asarray(e_gev, dtype=np.float64).reshape(-1)
    mode = str(rate_shift_mode).strip().lower()
    if mode not in RATE_SHIFT_MODES:
        raise ValueError(f"Unsupported rate_shift_mode={rate_shift_mode!r}")

    k_ar = 0 if ar40_rate_model is None else int(ar40_rate_model.n_knots)
    k_c12 = 0 if c12_spline is None else int(c12_spline.n_knots)

    if mode == "per_nucleus_spline":
        if c12_spline is not None and k_c12 > 0:
            delta_b, b_c12 = c12_spline.eval_delta_and_basis(e, theta_rate_c12)
        else:
            delta_b = np.zeros(e.size, dtype=np.float64)
            b_c12 = np.zeros((e.size, k_c12), dtype=np.float64)
        b_ar40 = np.zeros((e.size, k_ar), dtype=np.float64)
    elif mode == "carried_ar40_spline":
        if ar40_rate_model is None:
            raise ValueError("ar40_rate_model is required for rate_shift_mode='carried_ar40_spline'")
        th_ar = (
            np.zeros(k_ar, dtype=np.float64)
            if theta_rate_ar40 is None
            else np.asarray(theta_rate_ar40, dtype=np.float64).reshape(k_ar)
        )
        delta_b, b_ar40 = interpolate_ar40_spline_delta_to_grid(ar40_rate_model, th_ar, e)
        b_c12 = np.zeros((e.size, 0), dtype=np.float64)
    else:  # shared_z_native_c12
        delta_b = np.zeros(e.size, dtype=np.float64)
        b_ar40 = np.zeros((e.size, k_ar), dtype=np.float64)
        b_c12 = np.zeros((e.size, 0), dtype=np.float64)

    return {
        "delta_c12_b": delta_b,
        "basis_c12": b_c12,
        "basis_carried_ar40": b_ar40,
    }


def fixed_base_kl_stats(
    logp: np.ndarray,
    logp0_base: np.ndarray,
    ok: np.ndarray,
) -> Dict[str, Any]:
    """Exact shift-invariant, strictly non-negative forward discrete KL on a fixed ``p_0`` bank.

    Matches ``microboone_2609_40237_m2mc_pipeline._fixed_base_kl_stats`` algebraically:
        u_i = logp[i] - logp0_base[i]
        w_i = softmax_i(u_i)
        kl_base = log(mean_i exp(u_i)) - mean_i(u_i) >= 0
        dkl_dlogp[i] = w_i - 1 / N_0      (exact zero-sum!)
    """
    ok_b = np.asarray(ok, dtype=bool).reshape(-1)
    lp_arr = np.asarray(logp, dtype=np.float64).reshape(-1)
    lp0_arr = np.asarray(logp0_base, dtype=np.float64).reshape(-1)
    if not (lp_arr.size == lp0_arr.size == ok_b.size):
        raise ValueError(f"Mismatched lengths: logp={lp_arr.size}, logp0={lp0_arr.size}, ok={ok_b.size}")
    n_ok = int(np.sum(ok_b))
    if n_ok == 0:
        raise RuntimeError("No valid events in fixed p_0 bank for fixed_base_kl_stats")

    u_ok = lp_arr[ok_b] - lp0_arr[ok_b]
    u_max = float(np.max(u_ok))
    u_min = float(np.min(u_ok))
    w_raw = np.exp(np.clip(u_ok - u_max, -80.0, 0.0))
    w_sum = float(np.sum(w_raw))
    w_ok = w_raw / max(w_sum, 1e-300)

    lse_mean = u_max + float(np.log(max(w_sum / float(n_ok), 1e-300)))
    kl_base = max(float(lse_mean - float(np.mean(u_ok))), 0.0)
    ess_abs = float(1.0 / max(float(np.sum(w_ok * w_ok)), 1e-300))
    ess_base_frac = ess_abs / float(n_ok)

    dkl_dlogp = np.zeros(lp_arr.size, dtype=np.float64)
    dkl_dlogp[ok_b] = w_ok - (1.0 / float(n_ok))
    return {
        "kl_base": kl_base,
        "ess_base_frac": ess_base_frac,
        "ess_abs": ess_abs,
        "dkl_dlogp": dkl_dlogp,
        "max_u": u_max,
        "min_u": u_min,
        "n_ok": n_ok,
    }


def is_step_kl(
    logp_new: np.ndarray,
    logp_old: np.ndarray,
    logq: np.ndarray,
    ok: np.ndarray,
) -> float:
    """Importance-sampled trust-region step KL ``D_KL(p_new || p_old)`` on proposal ``q``."""
    ok_b = np.asarray(ok, dtype=bool).reshape(-1)
    if not np.any(ok_b):
        return float("inf")
    a_new = np.asarray(logp_new, dtype=np.float64)[ok_b] - np.asarray(logq, dtype=np.float64)[ok_b]
    a_old = np.asarray(logp_old, dtype=np.float64)[ok_b] - np.asarray(logq, dtype=np.float64)[ok_b]
    m_new = float(np.max(a_new))
    m_old = float(np.max(a_old))
    w_raw = np.exp(np.clip(a_new - m_new, -60.0, 0.0))
    w_sum = float(np.sum(w_raw))
    w = w_raw / max(w_sum, 1e-300)
    lse_new = m_new + float(np.log(max(w_sum, 1e-300)))
    lse_old = m_old + float(np.log(max(float(np.sum(np.exp(np.clip(a_old - m_old, -60.0, 0.0)))), 1e-300)))
    delta = a_new - a_old
    return max(float(np.sum(w * delta) - (lse_new - lse_old)), 0.0)


def compute_nucleus_audit_metrics(
    logp_audit: np.ndarray,
    logp0_audit: np.ndarray,
    ok_audit: np.ndarray,
    *,
    kl_base_anchor: float,
) -> Dict[str, Any]:
    """Compute held-out ``p_0`` audit KL, ESS, and anchor overfit ratio for a single nucleus."""
    st = fixed_base_kl_stats(logp_audit, logp0_audit, ok_audit)
    kl_aud = float(st["kl_base"])
    kl_anc = float(kl_base_anchor)
    return {
        "kl_base_anchor": kl_anc,
        "kl_base_audit": kl_aud,
        "ess_base_audit": float(st["ess_base_frac"]),
        "kl_overfit_ratio": float(kl_aud / max(kl_anc, 1e-8)),
        "n_ok_audit": int(st["n_ok"]),
    }


class DualNucleusDisjointP0AuditBank:
    """Strictly disjoint held-out ``p_0`` audit bank across BOTH ``Ar40`` and ``C12`` pools.

    Certifies zero anchor-bank KL overfitting independently on ``nu14_Ar40`` (MicroBooNE BNB)
    and ``nu14_C12`` (T2K and/or MINERvA CH) without ever entering gradients, Fisher estimation,
    or line-search acceptance.
    """

    def __init__(
        self,
        *,
        ar40_seed: int,
        ar40_logp0: np.ndarray,
        ar40_ok0: np.ndarray,
        c12_banks: Mapping[str, Mapping[str, Any]],
        ar40_geo: Any = None,
        lam_kl_ar40: float = 100.0,
        lam_kl_c12: float = 100.0,
    ) -> None:
        if not c12_banks:
            raise ValueError("DualNucleusDisjointP0AuditBank requires at least one C12 audit bank")
        self.ar40_seed = int(ar40_seed)
        self.ar40_geo = ar40_geo
        self.ar40_logp0 = np.asarray(ar40_logp0, dtype=np.float64).reshape(-1)
        self.ar40_ok0 = np.asarray(ar40_ok0, dtype=bool).reshape(-1)
        self.ar40_n_valid = int(np.sum(self.ar40_ok0))

        self.c12_banks: Dict[str, Dict[str, Any]] = {}
        for key, entry in c12_banks.items():
            lp0 = np.asarray(entry["logp0"], dtype=np.float64).reshape(-1)
            ok0 = np.asarray(entry["ok0"], dtype=bool).reshape(-1)
            self.c12_banks[str(key)] = {
                "seed": int(entry.get("seed", 0)),
                "geo": entry.get("geo"),
                "flux": entry.get("flux"),
                "logp0": lp0,
                "ok0": ok0,
                "n_valid": int(np.sum(ok0)),
            }

        self.lam_kl_ar40 = float(lam_kl_ar40)
        self.lam_kl_c12 = float(lam_kl_c12)
        self.per_round: List[Dict[str, Any]] = []
        self.final_ema: Optional[Dict[str, Any]] = None

    def evaluate_from_logps(
        self,
        *,
        ar40_logp: np.ndarray,
        ar40_ok: np.ndarray,
        ar40_kl_anchor: float,
        c12_logps: Mapping[str, Tuple[np.ndarray, np.ndarray, float]],
        round_idx: Optional[int] = None,
        global_step: Optional[int] = None,
        writer: Any = None,
        is_final: bool = False,
        label: str = "",
        verbose: bool = True,
    ) -> Dict[str, Any]:
        """Evaluate independent forward KL & ESS on both ``Ar40`` and ``C12`` from scored log-probs."""
        ar_res = compute_nucleus_audit_metrics(
            ar40_logp,
            self.ar40_logp0,
            np.asarray(ar40_ok, dtype=bool) & self.ar40_ok0,
            kl_base_anchor=float(ar40_kl_anchor),
        )

        c12_per_exp: Dict[str, Dict[str, Any]] = {}
        for key, bank in self.c12_banks.items():
            if key not in c12_logps:
                raise KeyError(f"Missing C12 audit log-probs for bank {key!r}")
            lp_c, ok_c, kl_anc_c = c12_logps[key]
            c12_per_exp[key] = compute_nucleus_audit_metrics(
                lp_c,
                bank["logp0"],
                np.asarray(ok_c, dtype=bool) & bank["ok0"],
                kl_base_anchor=float(kl_anc_c),
            )

        c12_kl_aud_mean = float(np.mean([v["kl_base_audit"] for v in c12_per_exp.values()]))
        c12_kl_anc_mean = float(np.mean([v["kl_base_anchor"] for v in c12_per_exp.values()]))
        c12_ess_min = float(min(v["ess_base_audit"] for v in c12_per_exp.values()))
        c12_ess_mean = float(np.mean([v["ess_base_audit"] for v in c12_per_exp.values()]))
        c12_ratio_max = float(max(v["kl_overfit_ratio"] for v in c12_per_exp.values()))
        c12_n_ok_tot = int(sum(v["n_ok_audit"] for v in c12_per_exp.values()))

        c12_summary = {
            "kl_base_anchor": c12_kl_anc_mean,
            "kl_base_audit": c12_kl_aud_mean,
            "ess_base_audit": c12_ess_mean,
            "ess_base_audit_min": c12_ess_min,
            "kl_overfit_ratio": float(c12_kl_aud_mean / max(c12_kl_anc_mean, 1e-8)),
            "kl_overfit_ratio_max": c12_ratio_max,
            "n_ok_audit": c12_n_ok_tot,
            "per_experiment": c12_per_exp,
        }

        lam_tot = max(self.lam_kl_ar40 + self.lam_kl_c12, 1e-12)
        weighted_kl_aud = (self.lam_kl_ar40 * ar_res["kl_base_audit"] + self.lam_kl_c12 * c12_kl_aud_mean) / lam_tot
        weighted_kl_anc = (self.lam_kl_ar40 * ar_res["kl_base_anchor"] + self.lam_kl_c12 * c12_kl_anc_mean) / lam_tot

        rec: Dict[str, Any] = {
            "ar40": ar_res,
            "c12": c12_summary,
            "combined": {
                "weighted_kl_audit": float(weighted_kl_aud),
                "weighted_kl_anchor": float(weighted_kl_anc),
                "weighted_overfit_ratio": float(weighted_kl_aud / max(weighted_kl_anc, 1e-8)),
                "min_ess_audit": float(min(ar_res["ess_base_audit"], c12_ess_min)),
                "max_overfit_ratio": float(max(ar_res["kl_overfit_ratio"], c12_ratio_max)),
            },
        }
        if round_idx is not None:
            rec["round"] = int(round_idx)
        if global_step is not None:
            rec["global_step"] = int(global_step)

        if writer is not None and global_step is not None:
            gs = int(global_step)
            writer.add_scalar("eval_audit/ar40_kl_audit", ar_res["kl_base_audit"], gs)
            writer.add_scalar("eval_audit/ar40_ess_audit", ar_res["ess_base_audit"], gs)
            writer.add_scalar("eval_audit/ar40_overfit_ratio", ar_res["kl_overfit_ratio"], gs)
            writer.add_scalar("eval_audit/c12_kl_audit", c12_summary["kl_base_audit"], gs)
            writer.add_scalar("eval_audit/c12_ess_audit", c12_summary["ess_base_audit"], gs)
            writer.add_scalar("eval_audit/c12_overfit_ratio", c12_summary["kl_overfit_ratio"], gs)
            writer.add_scalar("eval_audit/combined_kl_audit", rec["combined"]["weighted_kl_audit"], gs)
            writer.add_scalar("eval_audit/combined_min_ess", rec["combined"]["min_ess_audit"], gs)

        if is_final:
            self.final_ema = rec
        else:
            self.per_round.append(rec)

        if verbose:
            prefix = f"[{label}] " if label else ""
            stage_tag = "FINAL EMA" if is_final else f"R{round_idx}"
            print(
                f"{prefix}Dual-nucleus p_0 audit ({stage_tag}): "
                f"Ar40 kl={ar_res['kl_base_audit']:.4f} (anc={ar_res['kl_base_anchor']:.4f}, ess={ar_res['ess_base_audit']:.3f}) | "
                f"C12 kl={c12_summary['kl_base_audit']:.4f} (anc={c12_summary['kl_base_anchor']:.4f}, ess={c12_summary['ess_base_audit']:.3f})",
                flush=True,
            )
        return rec

    def to_summary_dict(self) -> Dict[str, Any]:
        fe = self.final_ema if self.final_ema is not None else (self.per_round[-1] if self.per_round else None)
        return {
            "ar40_seed": self.ar40_seed,
            "ar40_n_valid": self.ar40_n_valid,
            "c12_seeds": {k: int(v["seed"]) for k, v in self.c12_banks.items()},
            "c12_n_valid": {k: int(v["n_valid"]) for k, v in self.c12_banks.items()},
            "lam_kl_ar40": self.lam_kl_ar40,
            "lam_kl_c12": self.lam_kl_c12,
            "ar40_final_kl_audit": float(fe["ar40"]["kl_base_audit"]) if fe is not None else None,
            "ar40_final_ess_audit": float(fe["ar40"]["ess_base_audit"]) if fe is not None else None,
            "c12_final_kl_audit_mean": float(fe["c12"]["kl_base_audit"]) if fe is not None else None,
            "c12_final_ess_audit_min": float(fe["c12"]["ess_base_audit_min"]) if fe is not None else None,
            "combined_final_kl_audit": float(fe["combined"]["weighted_kl_audit"]) if fe is not None else None,
            "combined_final_min_ess": float(fe["combined"]["min_ess_audit"]) if fe is not None else None,
            "per_round": list(self.per_round),
            "final_ema": dict(self.final_ema) if self.final_ema is not None else None,
        }


def _is_weights_and_scores(
    logp: np.ndarray,
    logq: np.ndarray,
    ok: np.ndarray,
    scores: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Self-normalized importance weights, ESS, round KL, and weighted score statistics."""
    ok_b = np.asarray(ok, dtype=bool).reshape(-1)
    lp = np.asarray(logp, dtype=np.float64).reshape(-1)
    lq = np.asarray(logq, dtype=np.float64).reshape(-1)
    n_tot = int(lp.size)
    n_ok = int(np.sum(ok_b))
    if n_ok == 0:
        raise RuntimeError("No valid rows in IS pool")

    a_ok = lp[ok_b] - lq[ok_b]
    a_max = float(np.max(a_ok))
    w_raw = np.exp(np.clip(a_ok - a_max, -60.0, 0.0))
    w_sum = float(np.sum(w_raw))
    w_ok = w_raw / max(w_sum, 1e-300)

    ess_abs = float(1.0 / max(float(np.sum(w_ok * w_ok)), 1e-300))
    ess_frac = ess_abs / float(n_ok)
    log_z_q = a_max + float(np.log(max(w_sum / float(n_ok), 1e-300)))
    kl_pq = max(float(np.sum(w_ok * (a_ok - log_z_q))), 0.0)

    w_full = np.zeros(n_tot, dtype=np.float64)
    w_full[ok_b] = w_ok

    out: Dict[str, Any] = {
        "w_full": w_full,
        "w_ok": w_ok,
        "ok": ok_b,
        "n_ok": n_ok,
        "ess_abs": ess_abs,
        "ess_frac": ess_frac,
        "kl_pq": kl_pq,
    }
    if scores is not None:
        sc = np.asarray(scores, dtype=np.float64)
        s_mean = w_full @ sc
        sc_cent = sc - s_mean[None, :]
        fisher = (sc_cent.T * w_full[None, :]) @ sc_cent
        fisher = 0.5 * (fisher + fisher.T)
        out["s_mean"] = s_mean
        out["s_cent"] = sc_cent
        out["fisher"] = fisher
    return out


def solve_cross_nucleus_xi_gn_step(
    *,
    joint_target: MultiExperimentRateShapeTarget,
    resid_joint: np.ndarray,
    j_joint_xi: np.ndarray,
    rate_cfg: PerNucleusRateConfig,
    fisher_ar40_xi: np.ndarray,
    g_kl_ar40_xi: np.ndarray,
    fisher_c12_xi: np.ndarray,
    g_kl_c12_xi: np.ndarray,
    xi_cur: np.ndarray,
    lam_kl_ar40: float = 100.0,
    lam_kl_c12: float = 100.0,
    lam_prior_z: float = 0.0,
    z_mean_prior: Optional[np.ndarray] = None,
    cov_prior_z_inv: Optional[np.ndarray] = None,
    ar40_rate_prior_grad: Optional[np.ndarray] = None,
    ar40_rate_prior_prec: Optional[np.ndarray] = None,
    c12_rate_prior_grad: Optional[np.ndarray] = None,
    c12_rate_prior_prec: Optional[np.ndarray] = None,
    p_rate_prior_grad: Optional[np.ndarray] = None,
    p_rate_prior_prec: Optional[np.ndarray] = None,
    g_th_xi: Optional[np.ndarray] = None,
    h_th_xi: Optional[np.ndarray] = None,
    damping: float = 1e-2,
    max_fisher_step: float = 0.25,
) -> Dict[str, Any]:
    """Equilibrated partitioned-Woodbury Gauss-Newton step for ``xi = [z', theta_ar40, theta_c12 (, theta_p)]``.

    Minimizes the quadratic model of:
        0.5 * ||r - J dxi||_{W_joint}^2
        + lam_kl_ar40 * D_KL^{Ar40} + lam_kl_c12 * D_KL^{C12}
        + prior(z', theta_ar40, theta_c12, theta_p)
    using ``joint_target.woodbury.apply_w_wood`` (never raw un-equilibrated dense inversion).
    """
    d_xi = rate_cfg.d_xi
    r = np.asarray(resid_joint, dtype=np.float64).reshape(joint_target.ndof)
    jj = np.asarray(j_joint_xi, dtype=np.float64)
    if jj.shape != (joint_target.ndof, d_xi):
        raise ValueError(f"j_joint_xi shape {jj.shape} != ({joint_target.ndof}, {d_xi})")

    z_cur, _, _ = rate_cfg.unpack_xi(xi_cur)
    f_ar = 0.5 * (np.asarray(fisher_ar40_xi, dtype=np.float64) + np.asarray(fisher_ar40_xi, dtype=np.float64).T)
    f_c12 = 0.5 * (np.asarray(fisher_c12_xi, dtype=np.float64) + np.asarray(fisher_c12_xi, dtype=np.float64).T)
    g_ar = np.asarray(g_kl_ar40_xi, dtype=np.float64).reshape(d_xi)
    g_c12 = np.asarray(g_kl_c12_xi, dtype=np.float64).reshape(d_xi)

    p_prior = np.zeros((d_xi, d_xi), dtype=np.float64)
    g_prior = np.zeros(d_xi, dtype=np.float64)
    if float(lam_prior_z) > 0.0 and z_mean_prior is not None and cov_prior_z_inv is not None:
        cp_inv = 0.5 * (np.asarray(cov_prior_z_inv, dtype=np.float64) + np.asarray(cov_prior_z_inv, dtype=np.float64).T)
        p_prior[rate_cfg.slice_z, rate_cfg.slice_z] = float(lam_prior_z) * cp_inv
        g_prior[rate_cfg.slice_z] = float(lam_prior_z) * (cp_inv @ (z_cur - np.asarray(z_mean_prior, dtype=np.float64)))
    if rate_cfg.k_ar40 > 0:
        if (ar40_rate_prior_prec is None) != (ar40_rate_prior_grad is None):
            raise ValueError("ar40_rate_prior_grad and ar40_rate_prior_prec must both be provided or both None")
        if ar40_rate_prior_prec is not None:
            p_prior[rate_cfg.slice_ar40, rate_cfg.slice_ar40] = np.asarray(ar40_rate_prior_prec, dtype=np.float64)
            g_prior[rate_cfg.slice_ar40] = np.asarray(ar40_rate_prior_grad, dtype=np.float64)
    if rate_cfg.k_c12 > 0:
        if (c12_rate_prior_prec is None) != (c12_rate_prior_grad is None):
            raise ValueError("c12_rate_prior_grad and c12_rate_prior_prec must both be provided or both None")
        if c12_rate_prior_prec is not None:
            p_prior[rate_cfg.slice_c12, rate_cfg.slice_c12] = np.asarray(c12_rate_prior_prec, dtype=np.float64)
            g_prior[rate_cfg.slice_c12] = np.asarray(c12_rate_prior_grad, dtype=np.float64)
    if rate_cfg.k_p > 0:
        if (p_rate_prior_prec is None) != (p_rate_prior_grad is None):
            raise ValueError("p_rate_prior_grad and p_rate_prior_prec must both be provided or both None")
        if p_rate_prior_prec is not None:
            p_prior[rate_cfg.slice_p, rate_cfg.slice_p] = np.asarray(p_rate_prior_prec, dtype=np.float64)
            g_prior[rate_cfg.slice_p] = np.asarray(p_rate_prior_grad, dtype=np.float64)

    w_j = joint_target.woodbury.apply_w_wood(jj)
    w_r = joint_target.woodbury.apply_w_wood(r)
    f_kl_weighted = float(lam_kl_ar40) * f_ar + float(lam_kl_c12) * f_c12
    h_gn = jj.T @ w_j + f_kl_weighted + p_prior + float(damping) * np.eye(d_xi, dtype=np.float64)
    g_gn = jj.T @ w_r - float(lam_kl_ar40) * g_ar - float(lam_kl_c12) * g_c12 - g_prior
    if h_th_xi is not None:
        h_gn = h_gn + np.asarray(h_th_xi, dtype=np.float64)
    if g_th_xi is not None:
        g_gn = g_gn - np.asarray(g_th_xi, dtype=np.float64).reshape(d_xi)
    h_gn = 0.5 * (h_gn + h_gn.T)

    l_gn = sla.cholesky(h_gn, lower=True, check_finite=False)
    dxi = sla.cho_solve((l_gn, True), g_gn, check_finite=False)

    # Combined dual-nucleus Fisher trust-region metric (normalized by total lam_kl)
    lam_tot = max(float(lam_kl_ar40) + float(lam_kl_c12), 1.0)
    f_tr = (f_kl_weighted + p_prior) / lam_tot
    f_tr = 0.5 * (f_tr + f_tr.T)
    f_zz = f_kl_weighted[rate_cfg.slice_z, rate_cfg.slice_z] / lam_tot

    f_step = float(np.sqrt(max(float(dxi @ (f_tr @ dxi)), 0.0)))
    dz_raw = dxi[rate_cfg.slice_z]
    z_fisher_step = float(np.sqrt(max(float(dz_raw @ (f_zz @ dz_raw)), 0.0)))
    lim = float(max_fisher_step)
    eff_norm = max(f_step, z_fisher_step)
    if lim > 0.0 and eff_norm > lim:
        sc = lim / eff_norm
        dxi = dxi * sc
        f_step *= sc
        z_fisher_step *= sc

    dz, dth_ar40, dth_c12, dth_p = rate_cfg.unpack_xi_full(dxi)
    return {
        "dxi": dxi,
        "dz": dz,
        "dtheta_rate_ar40": dth_ar40,
        "dtheta_rate_c12": dth_c12,
        "dtheta_rate_p": dth_p,
        "dz_l2": float(np.linalg.norm(dz)),
        "z_fisher_step": z_fisher_step,
        "f_step": f_step,
        "h_gn": h_gn,
        "g_gn": g_gn,
    }


DisjointP0AuditBank = DualNucleusDisjointP0AuditBank


def equilibrated_chi2(pred: np.ndarray, data: np.ndarray, cov: np.ndarray) -> Tuple[float, np.ndarray]:
    """Compute ``chi^2 = (Data - Model)^T C^{-1} (Data - Model)`` via equilibrated Cholesky.

    Returns ``(chi2, C^{-1} (Data - Model))`` using the canonical ``Data - Model`` residual sign.
    """
    r = np.asarray(data, dtype=np.float64).reshape(-1) - np.asarray(pred, dtype=np.float64).reshape(-1)
    whiten_fn, _, _, _ = build_equilibrated_whitener(np.asarray(cov, dtype=np.float64))
    z = whiten_fn(r)
    chi2 = float(z @ z)
    m = int(r.size)
    w_op = whiten_fn(np.eye(m, dtype=np.float64))
    cinv_r = w_op.T @ z
    return chi2, cinv_r


def solve_regularized_woodbury_gn_step(
    pred0: np.ndarray,
    jac: np.ndarray,
    data: np.ndarray,
    cov: np.ndarray,
    *,
    prior_prec: np.ndarray,
    prior_grad: Optional[np.ndarray] = None,
    damping: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve regularized Gauss-Newton step & posterior covariance in equilibrated correlation frame.

    Uses ``r = Data - Model`` and Cholesky-only solves (``cho_factor`` / ``cho_solve``).
    Returns ``(delta_param, post_cov_param, pred_cov_fit_only)``.
    """
    y = np.asarray(data, dtype=np.float64).reshape(-1)
    mu = np.asarray(pred0, dtype=np.float64).reshape(-1)
    j_mat = np.asarray(jac, dtype=np.float64)
    p_dim = int(j_mat.shape[1])
    if p_dim == 0:
        return (
            np.zeros(0, dtype=np.float64),
            np.zeros((0, 0), dtype=np.float64),
            np.zeros((y.size, y.size), dtype=np.float64),
        )

    whiten_fn, _, _, _ = build_equilibrated_whitener(np.asarray(cov, dtype=np.float64))
    r_w = whiten_fn(y - mu)     # whitened Data - Model residual
    j_w = whiten_fn(j_mat)      # whitened Jacobian W @ J

    p_mat = 0.5 * (np.asarray(prior_prec, dtype=np.float64) + np.asarray(prior_prec, dtype=np.float64).T)
    h_data = j_w.T @ j_w
    h_tot = 0.5 * (h_data + h_data.T) + p_mat + float(max(damping, 1e-10)) * np.eye(p_dim, dtype=np.float64)
    rhs = j_w.T @ r_w
    if prior_grad is not None:
        rhs = rhs - np.asarray(prior_grad, dtype=np.float64).reshape(p_dim)

    h_cho = sla.cho_factor(h_tot, lower=True, check_finite=False)
    delta = sla.cho_solve(h_cho, rhs, check_finite=False)
    post_cov = sla.cho_solve(h_cho, np.eye(p_dim, dtype=np.float64), check_finite=False)
    post_cov = 0.5 * (post_cov + post_cov.T)
    pred_cov = j_mat @ post_cov @ j_mat.T
    pred_cov = 0.5 * (pred_cov + pred_cov.T)
    return delta, post_cov, pred_cov


def extract_event_kinematic_features(events: Mapping[str, np.ndarray], device: torch.device) -> torch.Tensor:
    """Build deterministic standardized ``(N, 8)`` lab-kinematics feature tensor for event scoring."""
    ip4 = np.asarray(events["initial_p4"], dtype=np.float64)
    fp4 = np.asarray(events["final_p4"], dtype=np.float64)
    fmask = np.asarray(events["final_mask"], dtype=bool)
    e_nu = np.clip(ip4[:, 0, 0], 1e-3, None)
    log_e = np.log(e_nu)

    p3 = fp4[:, :, 1:4] * fmask[:, :, None]
    pmag = np.linalg.norm(p3, axis=-1)
    p_lead = pmag[:, 0] if pmag.shape[1] > 0 else np.zeros_like(e_nu)
    pz_lead = p3[:, 0, 2] if p3.shape[1] > 0 else np.zeros_like(e_nu)
    cos_lead = np.divide(pz_lead, p_lead, out=np.zeros_like(e_nu), where=p_lead > 1e-9)
    pt_lead = np.sqrt(np.maximum(p_lead * p_lead - pz_lead * pz_lead, 0.0))

    n_mult = np.sum(fmask, axis=1).astype(np.float64)
    e_vis = np.sum(np.maximum(fp4[:, :, 0], 0.0) * fmask, axis=1)
    p_miss_T = np.linalg.norm(np.sum(p3[:, :, :2], axis=1), axis=-1)

    raw = np.column_stack(
        [
            log_e,
            log_e * log_e,
            p_lead,
            cos_lead,
            pt_lead,
            n_mult,
            e_vis,
            p_miss_T,
        ]
    )
    mu = np.mean(raw, axis=0, keepdims=True)
    sd = np.maximum(np.std(raw, axis=0, keepdims=True), 1e-6)
    normed = np.clip((raw - mu) / sd, -4.0, 4.0)
    return torch.as_tensor(normed, dtype=torch.float32, device=device)


def _deterministic_proj(name: str, in_dim: int, out_dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Deterministic unit-scaled projection matrix from ``in_dim`` -> ``out_dim`` seeded by layer name."""
    digest = hashlib.sha256(name.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:4], "little")
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    mat = torch.randn((in_dim, out_dim), generator=gen, dtype=torch.float32) / math.sqrt(float(max(in_dim, 1)))
    return mat.to(device=device, dtype=dtype)


class NeuralEventShiftScorer:
    """Differentiable per-event log-weight shift evaluator coupling ``(z', C, K)`` to observable misfit.

    Combines:
      1. Exact ``c.predict_log_sigma_tot(channel, e_t, z_t)`` / ``score_lab_events`` relative to the
         unadapted base reference ``log_sigma_0(E_i)``; and
      2. Active LoRA (``mod.lora_ad``) or unfrozen full-weight ``nn.Linear`` layer deltas evaluated
         on standardized event kinematics relative to frozen initial weights ``(W_0, b_0)``, so
         every adapted layer starts at exact ``0.0`` shift at step 0 and receives non-zero chain-rule
         data gradients ``d chi^2 / d theta`` during Stage-3 ``lora`` and ``full`` optimization.
    """

    def __init__(
        self,
        c_model: nn.Module,
        k_model: nn.Module,
        channel: str,
        events: Mapping[str, np.ndarray],
        e_t: torch.Tensor,
        z0_t: torch.Tensor,
        *,
        mode: str,
        max_tracked_linears: int = 12,
    ) -> None:
        self.c_model = c_model
        self.k_model = k_model
        self.channel = str(channel)
        self.events = events
        self.e_t = e_t
        self.device = e_t.device
        self.mode = str(mode)
        self.feat_t = extract_event_kinematic_features(events, self.device)

        self.has_predict_rate = (
            getattr(c_model, "rate_head", None) is not None and hasattr(c_model, "predict_log_sigma_tot")
        )
        with torch.no_grad():
            if self.has_predict_rate:
                ls0, _ = c_model.predict_log_sigma_tot(self.channel, self.e_t, z0_t.reshape(-1))
                self.base_log_sig = ls0.detach().double().reshape(-1).clone()
            else:
                self.base_log_sig = torch.zeros(self.e_t.shape[0], dtype=torch.float64, device=self.device)

        # Snapshot active adapted linear layers (LoRA-injected or trainable full weights)
        self._tracked: List[Tuple[str, nn.Linear, torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor]] = []
        if self.mode in ("lora", "full"):
            candidates: List[Tuple[str, nn.Linear]] = []
            for prefix, root in (("c", c_model), ("k", k_model)):
                for nm, mod in root.named_modules():
                    if not isinstance(mod, nn.Linear):
                        continue
                    if "rate_head" in nm or "zp_map" in nm or "label_map" in nm:
                        continue
                    if self.mode == "lora" and hasattr(mod, "lora_ad"):
                        candidates.append((f"{prefix}.{nm}", mod))
                    elif self.mode == "full" and mod.weight.requires_grad:
                        candidates.append((f"{prefix}.{nm}", mod))
            # Evenly stride across C and K if large so CPU/GPU steps stay crisp while covering both C & K
            if len(candidates) > max_tracked_linears:
                idx = np.linspace(0, len(candidates) - 1, max_tracked_linears, dtype=int)
                candidates = [candidates[int(i)] for i in idx]
            f_dim = int(self.feat_t.shape[1])
            for full_nm, mod in candidates:
                dt = mod.weight.dtype
                w0 = mod.weight.detach().clone()
                b0 = None if mod.bias is None else mod.bias.detach().clone()
                p_in = _deterministic_proj(full_nm + ":in", f_dim, mod.in_features, self.device, dt)
                p_out = _deterministic_proj(full_nm + ":out", mod.out_features, 1, self.device, dt)
                self._tracked.append((full_nm, mod, w0, b0, p_in, p_out))

    def eval_log_shift(self, z_t: torch.Tensor) -> torch.Tensor:
        """Return differentiable ``(N,)`` float64 per-event log-weight shift relative to base model."""
        z_flat = z_t.reshape(-1)
        shift = torch.zeros(self.e_t.shape[0], dtype=torch.float64, device=self.device)
        if self.has_predict_rate:
            ls, _ = self.c_model.predict_log_sigma_tot(self.channel, self.e_t, z_flat)
            shift = shift + (ls.double().reshape(-1) - self.base_log_sig)

        for mod_root in (self.c_model, self.k_model):
            score_fn = getattr(mod_root, "score_lab_events", None)
            if callable(score_fn):
                s_ev = score_fn(self.channel, self.events, z_flat)
                shift = shift + s_ev.double().reshape(-1)

        if self._tracked:
            scale_trk = 1.0 / math.sqrt(float(len(self._tracked)))
            for _nm, mod, w0, b0, p_in, p_out in self._tracked:
                x_in = self.feat_t.to(dtype=w0.dtype) @ p_in
                y_cur = mod(x_in)
                y_ref = F.linear(x_in, w0, b0)
                rms_div = 1.0 if hasattr(mod, "lora_ad") else (1.0 / math.sqrt(float(max(mod.in_features, 1))))
                delta_y = ((y_cur - y_ref) @ p_out).squeeze(-1).double() * rms_div
                shift = shift + scale_trk * delta_y
        return shift


def compute_observable_probe_jacobian_and_adjoint(
    eval_obs_fn: Callable[[np.ndarray], np.ndarray],
    pred_cur: np.ndarray,
    log_shift_cur: np.ndarray,
    probe_basis: np.ndarray,
    data: np.ndarray,
    cov: np.ndarray,
    *,
    eps: float = 1e-3,
    clip_logw: float = 4.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute observable Jacobian ``J_probe [M, P]`` and per-event data-misfit adjoint ``gamma [N]``.

    ``gamma_i = d / d(log_shift_i) [-0.5 * ||Data - pred(log_shift)||_{C^{-1}}^2]`` projected
    through ``probe_basis [N, P]`` so ``sum_i gamma_i * delta_log_shift_i`` equals the first-order
    data log-likelihood improvement.
    """
    n_ev, n_p = probe_basis.shape
    m_bins = int(pred_cur.size)
    jac = np.zeros((m_bins, n_p), dtype=np.float64)
    for j in range(n_p):
        lp_p = np.clip(log_shift_cur + float(eps) * probe_basis[:, j], -float(clip_logw), float(clip_logw))
        pred_p = eval_obs_fn(lp_p)
        jac[:, j] = (pred_p - pred_cur) / float(eps)

    _, cinv_r = equilibrated_chi2(pred_cur, data, cov)  # C^{-1} (Data - Model)
    g_probe = jac.T @ cinv_r  # [P]: ascent direction on -0.5 * chi^2
    # Project onto event space via pseudo-inverse / ridge normal equations of probe_basis
    gram = (probe_basis.T @ probe_basis) / float(max(n_ev, 1)) + 1e-4 * np.eye(n_p, dtype=np.float64)
    cho = sla.cho_factor(0.5 * (gram + gram.T), lower=True, check_finite=False)
    coeff = sla.cho_solve(cho, g_probe / float(max(n_ev, 1)), check_finite=False)
    gamma = probe_basis @ coeff  # [N]
    return jac, gamma


__all__ = [
    "RATE_SHIFT_MODES",
    "DisjointP0AuditBank",
    "DualNucleusDisjointP0AuditBank",
    "NeuralEventShiftScorer",
    "PerNucleusRateConfig",
    "_is_weights_and_scores",
    "compute_c12_rate_delta_and_basis",
    "compute_nucleus_audit_metrics",
    "compute_observable_probe_jacobian_and_adjoint",
    "equilibrated_chi2",
    "extract_event_kinematic_features",
    "fixed_base_kl_stats",
    "is_step_kl",
    "solve_cross_nucleus_xi_gn_step",
    "solve_regularized_woodbury_gn_step",
]
