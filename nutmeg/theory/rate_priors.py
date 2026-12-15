"""Vectorized T1 soft-theory total cross-section rate priors on ``log sigma_tot(E)``.

Provides model-agnostic, sync-free PyTorch operators enforcing:
  1. Monotonicity + asymmetric log-log curvature/DIS-scaling bounds across QE/RES/DIS regimes,
  2. ``nu_mu <-> nu_e`` lepton-flavor universality (LFU) with exact ``O(m_mu^2 / (E - E_thr)^2)`` slack,
  3. ``nu <-> nubar`` isoscalar/nucleon helicity bounds ``1/3 <= sigma_nubar/sigma_nu <= 3`` + log-ratio smoothness.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .born_cells import HIGH_E_MAX_E_HI, M_MU_GEV, MAX_ALLOWED_E_HI

LFU_CHANNEL_PAIRS: tuple[tuple[str, str], ...] = (
    ("nu14_Ar40", "nu12_Ar40"),
    ("nu-14_Ar40", "nu-12_Ar40"),
    ("nu14_C12", "nu12_C12"),
    ("nu-14_C12", "nu-12_C12"),
    ("nu14_O16", "nu12_O16"),
    ("nu-14_O16", "nu-12_O16"),
    ("nu14_p", "nu12_p"),
    ("nu-14_p", "nu-12_p"),
)

CHARGE_SYMMETRY_PAIRS: tuple[tuple[str, str, str, float], ...] = (
    ("nu14_C12", "nu-14_C12", "C12", 0.0),
    ("nu12_C12", "nu-12_C12", "C12", 0.0),
    ("nu14_O16", "nu-14_O16", "O16", 0.0),
    ("nu12_O16", "nu-12_O16", "O16", 0.0),
    ("nu14_Ar40", "nu-14_Ar40", "Ar40", 0.10),
    ("nu12_Ar40", "nu-12_Ar40", "Ar40", 0.10),
)


def huber_sq(x: torch.Tensor, delta: float = 1.0) -> torch.Tensor:
    """Quadratic inside ``[-delta, delta]``, linear beyond (exact C^1 transition at ``|x| == delta``)."""
    ax = x.abs()
    d = float(delta)
    return torch.where(ax <= d, x * x, d * (2.0 * ax - d))


def masked_mean_per_item(val: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """Sync-free per-channel/per-pair masked mean over dims ``(-2, -1)`` -> ``[C]``."""
    if mask is None:
        return val.mean(dim=(-2, -1))
    mf = mask.to(dtype=val.dtype, device=val.device)
    denom = mf.sum(dim=(-2, -1))
    has_any = denom > 0.0
    safe_denom = torch.where(has_any, denom, torch.ones_like(denom))
    return torch.where(has_any, (val * mf).sum(dim=(-2, -1)) / safe_denom, torch.zeros_like(denom))


@dataclass
class T1RateGridSpec:
    """Static log-energy grid and regime masks for T1 rate priors."""

    e_grid: torch.Tensor
    log_e_grid: torch.Tensor
    du: float
    kappa_lo: torch.Tensor
    kappa_hi: torch.Tensor
    dis_slope_mask: torch.Tensor
    mid_slope_mask: torch.Tensor
    has_d3: bool
    d3_cap: torch.Tensor
    d3_mask: torch.Tensor
    high_e_mask: torch.Tensor
    lfu_e_mask: torch.Tensor
    lfu_thr_mask: torch.Tensor
    lfu_align_mask: torch.Tensor
    dis_mask: torch.Tensor
    lfu_slack: torch.Tensor
    has_lfu_thr: bool
    has_lfu_align: bool
    n_high_e: int
    n_dis: int
    n_lfu_e: int

    def to_device_dict(self, device: torch.device) -> dict[str, torch.Tensor]:
        e_g = self.e_grid.to(device=device)
        lfu_e = self.lfu_e_mask.to(device=device)
        lfu_sl = self.lfu_slack.to(device=device)
        return dict(
            e_grid=e_g,
            log_e_grid=self.log_e_grid.to(device=device),
            kappa_lo=self.kappa_lo.to(device=device),
            kappa_hi=self.kappa_hi.to(device=device),
            dis_slope_mask=self.dis_slope_mask.to(device=device),
            mid_slope_mask=self.mid_slope_mask.to(device=device),
            d3_cap=self.d3_cap.to(device=device),
            d3_mask=self.d3_mask.to(device=device),
            high_e_mask=self.high_e_mask.to(device=device),
            lfu_e_mask=lfu_e,
            lfu_thr_mask=self.lfu_thr_mask.to(device=device),
            lfu_align_mask=self.lfu_align_mask.to(device=device),
            dis_mask=self.dis_mask.to(device=device),
            lfu_slack=lfu_sl,
            lfu_slack_on_lfu=lfu_sl[lfu_e],
        )


def build_t1_rate_grid(
    *,
    e_lo: float,
    e_hi: float,
    n_e_grid: int = 24,
    allow_high_e_beyond_9_gev: bool = False,
    device: torch.device | str = "cpu",
) -> T1RateGridSpec:
    """Construct log-uniform T1 rate evaluation grid strictly inside ``[e_lo, e_hi)``."""
    dev = torch.device(device)
    grid_lo = max(float(e_lo), 0.15)
    if bool(allow_high_e_beyond_9_gev) and float(e_hi) > MAX_ALLOWED_E_HI + 1e-12:
        grid_hi = min(float(e_hi) - 1e-3, HIGH_E_MAX_E_HI - 0.5)
        ref_span = math.log(8.95 / 0.15)
        hi_span = max(math.log(max(grid_hi, grid_lo + 0.05) / grid_lo), ref_span)
        n_grid = max(int(n_e_grid), int(round(int(n_e_grid) * hi_span / ref_span)))
    else:
        grid_hi = min(float(e_hi) - 1e-3, 8.95)
        n_grid = int(n_e_grid)
    if grid_hi <= grid_lo + 0.05:
        grid_lo = float(e_lo) + 1e-3
        grid_hi = float(e_hi) - 1e-3
    u_grid = np.linspace(math.log(grid_lo), math.log(grid_hi), max(6, n_grid), dtype=np.float64)
    e_grid = torch.as_tensor(np.exp(u_grid), dtype=torch.float64, device=dev)
    du = float(u_grid[1] - u_grid[0])

    e_mid2 = e_grid[1:-1]
    kappa_lo = torch.where(
        e_mid2 < 0.80,
        torch.full_like(e_mid2, -18.0),
        torch.where(
            e_mid2 < 1.50,
            torch.full_like(e_mid2, -4.5),
            torch.where(e_mid2 < 10.0, torch.full_like(e_mid2, -1.50), torch.full_like(e_mid2, -0.45)),
        ),
    )
    kappa_hi = torch.where(
        e_mid2 < 0.80,
        torch.full_like(e_mid2, 8.0),
        torch.where(
            e_mid2 < 1.50,
            torch.full_like(e_mid2, 2.8),
            torch.where(e_mid2 < 10.0, torch.full_like(e_mid2, 1.00), torch.full_like(e_mid2, 0.45)),
        ),
    )
    high_e_mask = e_grid >= 1.50
    lfu_e_mask = e_grid >= 0.50
    lfu_thr_mask = (e_grid >= max(float(e_lo), 0.18)) & (e_grid <= 1.00)
    lfu_align_mask = e_grid >= 2.00
    e_eff = (e_grid - 0.11).clamp_min(0.15)
    lfu_slack = 0.02 + 2.5 * (M_MU_GEV * M_MU_GEV) / (e_eff * e_eff)

    n_e = int(e_grid.numel())
    e_mid1 = 0.5 * (e_grid[:-1] + e_grid[1:])
    log_e_grid = torch.log(e_grid.clamp_min(1e-12))
    dis_slope_mask = e_mid1 >= 10.0
    mid_slope_mask = (e_mid1 >= 1.50) & (e_mid1 < 10.0)
    has_d3 = n_e >= 4
    if has_d3:
        e_mid3 = 0.5 * (e_grid[1:-2] + e_grid[2:-1])
        d3_cap = torch.where(e_mid3 >= 10.0, torch.full_like(e_mid3, 0.65), torch.full_like(e_mid3, 2.00))
        d3_mask = e_mid3 >= 1.50
    else:
        d3_cap = torch.empty(0, dtype=torch.float64, device=dev)
        d3_mask = torch.empty(0, dtype=torch.bool, device=dev)
    dis_mask = e_grid >= 10.0

    return T1RateGridSpec(
        e_grid=e_grid,
        log_e_grid=log_e_grid,
        du=du,
        kappa_lo=kappa_lo,
        kappa_hi=kappa_hi,
        dis_slope_mask=dis_slope_mask,
        mid_slope_mask=mid_slope_mask,
        has_d3=has_d3,
        d3_cap=d3_cap,
        d3_mask=d3_mask,
        high_e_mask=high_e_mask,
        lfu_e_mask=lfu_e_mask,
        lfu_thr_mask=lfu_thr_mask,
        lfu_align_mask=lfu_align_mask,
        dis_mask=dis_mask,
        lfu_slack=lfu_slack,
        has_lfu_thr=bool(lfu_thr_mask.any().item()),
        has_lfu_align=bool(lfu_align_mask.any().item()),
        n_high_e=int(high_e_mask.sum().item()),
        n_dis=int(dis_mask.sum().item()),
        n_lfu_e=int(lfu_e_mask.sum().item()),
    )


def t1_curvature_prior_loss(
    log_sig: torch.Tensor,
    st: dict[str, torch.Tensor],
    *,
    du: float,
    has_d3: bool,
    huber_delta: float = 1.0,
    e_mask: torch.Tensor | None = None,
    want_stats: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Vectorized curvature & slope prior over ``[C, N_z, N_E]`` -> ``(mean_loss, max_neg_slope_t, max_abs_d2_t)``."""
    d1 = (log_sig[..., 1:] - log_sig[..., :-1]) / du
    d2 = (log_sig[..., 2:] - 2.0 * log_sig[..., 1:-1] + log_sig[..., :-2]) / (du * du)

    mono_viol = F.relu(-d1 - 0.05)
    hi_slope_viol = torch.where(
        st["dis_slope_mask"][None, None, :],
        F.relu(0.80 - d1) + F.relu(d1 - 1.12),
        torch.where(
            st["mid_slope_mask"][None, None, :],
            F.relu(0.20 - d1) + F.relu(d1 - 2.50),
            torch.zeros_like(d1),
        ),
    )
    curv_viol = F.relu(st["kappa_lo"][None, None, :] - d2) + F.relu(d2 - st["kappa_hi"][None, None, :])

    if has_d3:
        d3 = (d2[..., 1:] - d2[..., :-1]) / du
        d3_viol = torch.where(
            st["d3_mask"][None, None, :],
            F.relu(d3.abs() - st["d3_cap"][None, None, :]),
            torch.zeros_like(d3),
        )
    else:
        d3_viol = torch.zeros_like(d2[..., :1])

    m_d1 = (e_mask[..., :-1] | e_mask[..., 1:]) if e_mask is not None else None
    m_d2 = e_mask[..., 1:-1] if e_mask is not None else None
    m_d3 = (e_mask[..., 1:-2] | e_mask[..., 2:-1]) if (e_mask is not None and has_d3) else None

    delta = float(huber_delta)
    loss_mono = masked_mean_per_item(huber_sq(mono_viol, delta), m_d1) + 0.5 * masked_mean_per_item(
        huber_sq(hi_slope_viol, delta), m_d1
    )
    loss_curv = masked_mean_per_item(huber_sq(curv_viol, delta), m_d2) + 0.15 * masked_mean_per_item(
        huber_sq(d3_viol, delta), m_d3
    )
    total = (loss_mono + loss_curv).mean()
    if not want_stats:
        return total, None, None
    return total, (-d1).amax().detach().clamp_min(0.0), d2.abs().amax().detach()


def t1_lfu_rate_prior_loss(
    log_sig_all: torch.Tensor,
    plan: dict[str, Any],
    st: dict[str, torch.Tensor],
    *,
    has_lfu_thr: bool,
    has_lfu_align: bool,
    n_lfu_e: int,
    huber_delta: float = 1.0,
    e_mask_all: torch.Tensor | None = None,
    want_stats: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Vectorized LFU rate-ratio prior across all active channel pairs."""
    dev = log_sig_all.device
    if int(plan["n_lfu_total"]) == 0:
        zero = torch.zeros((), dtype=torch.float64, device=dev)
        return zero, (zero if want_stats else None)
    m_lfu = st["lfu_e_mask"]
    slack_lfu = st["lfu_slack_on_lfu"][None, None, :]
    delta = float(huber_delta)

    per_pair_losses: list[torch.Tensor] = []
    max_exc_parts: list[torch.Tensor] = []

    if plan["lfu_abs_mu"] is not None:
        ia, ib = plan["lfu_abs_mu"], plan["lfu_abs_e"]
        diff = log_sig_all[ia] - log_sig_all[ib]
        m_pair = (e_mask_all[ia] | e_mask_all[ib]) if e_mask_all is not None else None
        viol_hi = F.relu(diff[..., m_lfu].abs() - slack_lfu)
        m_hi_em = m_pair[..., m_lfu] if m_pair is not None else None
        loss_hi = masked_mean_per_item(huber_sq(viol_hi, delta), m_hi_em)
        if has_lfu_thr:
            m_thr = st["lfu_thr_mask"]
            viol_thr = F.relu(diff[..., m_thr] - 0.03)
            m_thr_em = m_pair[..., m_thr] if m_pair is not None else None
            loss_thr = masked_mean_per_item(huber_sq(viol_thr, delta), m_thr_em)
            per_pair_losses.append(loss_hi + 0.5 * loss_thr)
        else:
            per_pair_losses.append(loss_hi)
        if want_stats and n_lfu_e > 0:
            max_exc_parts.append(viol_hi.amax().detach())

    if plan["lfu_norm_mu"] is not None:
        ia, ib = plan["lfu_norm_mu"], plan["lfu_norm_e"]
        diff = log_sig_all[ia] - log_sig_all[ib]
        m_pair = (e_mask_all[ia] | e_mask_all[ib]) if e_mask_all is not None else None
        m_off = st["lfu_align_mask"] if has_lfu_align else m_lfu
        offset = diff[..., m_off].mean(dim=-1, keepdim=True)
        diff_aligned = diff - offset
        viol_hi = F.relu(diff_aligned[..., m_lfu].abs() - slack_lfu)
        m_hi_em = m_pair[..., m_lfu] if m_pair is not None else None
        per_pair_losses.append(masked_mean_per_item(huber_sq(viol_hi, delta), m_hi_em))
        if want_stats and n_lfu_e > 0:
            max_exc_parts.append(viol_hi.amax().detach())

    loss_lfu = torch.cat(per_pair_losses, dim=0).mean()
    if not want_stats:
        return loss_lfu, None
    lfu_max_exc_t = (
        torch.stack(max_exc_parts).amax() if max_exc_parts else torch.zeros((), dtype=torch.float64, device=dev)
    )
    return loss_lfu, lfu_max_exc_t


def t1_nubar_rate_prior_loss(
    log_sig_all: torch.Tensor,
    plan: dict[str, Any],
    st: dict[str, torch.Tensor],
    *,
    du: float,
    n_high_e: int,
    n_dis: int,
    huber_delta: float = 1.0,
    e_mask_all: torch.Tensor | None = None,
    want_stats: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Vectorized ``nu <-> nubar`` helicity bound & log-ratio smoothness prior across active pairs."""
    dev = log_sig_all.device
    if plan["nb_nu"] is None:
        zero = torch.zeros((), dtype=torch.float64, device=dev)
        return zero, (zero if want_stats else None)
    ia, ib = plan["nb_nu"], plan["nb_nb"]
    ratio_log = log_sig_all[ib] - log_sig_all[ia]
    m_pair = (e_mask_all[ia] | e_mask_all[ib]) if e_mask_all is not None else None
    m_hi = st["high_e_mask"]
    delta = float(huber_delta)
    n_pairs = int(ia.numel())
    zeros_p = torch.zeros(n_pairs, dtype=torch.float64, device=dev)

    loss_bound = zeros_p
    max_exc_t = torch.zeros((), dtype=torch.float64, device=dev)
    if n_high_e > 0 and bool(plan["nb_any_abs"]):
        both_abs_m = plan["nb_abs_mask"]
        slack_iso = 0.05 + 1.5 * plan["nb_iso_t"][:, None, None]
        lo_b = math.log(1.0 / 3.0) - slack_iso
        hi_b = math.log(3.0) + slack_iso
        r_hi = ratio_log[..., m_hi]
        viol = F.relu(lo_b - r_hi) + F.relu(r_hi - hi_b)
        m_hi_em = m_pair[..., m_hi] if m_pair is not None else None
        lb_all = masked_mean_per_item(huber_sq(viol, delta), m_hi_em)
        loss_bound = torch.where(both_abs_m, lb_all, zeros_p)
        if want_stats:
            max_exc_t = torch.where(both_abs_m[:, None, None], viol.detach(), torch.zeros_like(viol)).amax()

    loss_smooth = zeros_p
    if n_high_e >= 3:
        r_hi = ratio_log[..., m_hi]
        d2_r = (r_hi[..., 2:] - 2.0 * r_hi[..., 1:-1] + r_hi[..., :-2]) / (du * du)
        viol_s = F.relu(d2_r.abs() - 0.35)
        m_s_em = m_pair[..., m_hi][..., 1:-1] if m_pair is not None else None
        loss_smooth = masked_mean_per_item(huber_sq(viol_s, delta), m_s_em)

    if n_dis >= 2:
        m_dis = st["dis_mask"]
        r_dis = ratio_log[..., m_dis]
        d1_r = (r_dis[..., 1:] - r_dis[..., :-1]) / du
        viol_d1r = F.relu(d1_r.abs() - 0.20)
        m_d1r_em = (m_pair[..., m_dis][..., :-1] | m_pair[..., m_dis][..., 1:]) if m_pair is not None else None
        loss_smooth = loss_smooth + 0.5 * masked_mean_per_item(huber_sq(viol_d1r, delta), m_d1r_em)

    loss_nubar = (loss_bound + 0.5 * loss_smooth).mean()
    return loss_nubar, (max_exc_t if want_stats else None)


def _masked_mean(val: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    if mask is None:
        return val.mean()
    mf = mask.to(dtype=val.dtype, device=val.device)
    denom = mf.sum()
    has_any = denom > 0.0
    return torch.where(has_any, (val * mf).sum() / torch.where(has_any, denom, torch.ones_like(denom)), torch.zeros_like(denom))


def t1_single_curvature_loss(
    log_sig: torch.Tensor,
    st: dict[str, torch.Tensor],
    *,
    du: float,
    has_d3: bool,
    huber_delta: float = 1.0,
    e_mask: torch.Tensor | None = None,
    want_stats: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Single-channel ``[N_z, N_E]`` curvature/slope prior returning ``(loss, stats_dict)``."""
    d1 = (log_sig[:, 1:] - log_sig[:, :-1]) / du
    d2 = (log_sig[:, 2:] - 2.0 * log_sig[:, 1:-1] + log_sig[:, :-2]) / (du * du)
    mono_viol = F.relu(-d1 - 0.05)
    hi_slope_viol = torch.where(
        st["dis_slope_mask"][None, :],
        F.relu(0.80 - d1) + F.relu(d1 - 1.12),
        torch.where(st["mid_slope_mask"][None, :], F.relu(0.20 - d1) + F.relu(d1 - 2.50), torch.zeros_like(d1)),
    )
    curv_viol = F.relu(st["kappa_lo"][None, :] - d2) + F.relu(d2 - st["kappa_hi"][None, :])
    d3_viol = (
        torch.where(st["d3_mask"][None, :], F.relu(((d2[:, 1:] - d2[:, :-1]) / du).abs() - st["d3_cap"][None, :]), torch.zeros_like(d2[:, 1:]))
        if has_d3 else torch.zeros_like(d2[:, :1])
    )
    m_d1 = (e_mask[:, :-1] | e_mask[:, 1:]) if e_mask is not None else None
    m_d2 = e_mask[:, 1:-1] if e_mask is not None else None
    m_d3 = (e_mask[:, 1:-2] | e_mask[:, 2:-1]) if (e_mask is not None and has_d3) else None
    delta = float(huber_delta)
    loss_mono = _masked_mean(huber_sq(mono_viol, delta), m_d1) + 0.5 * _masked_mean(huber_sq(hi_slope_viol, delta), m_d1)
    loss_curv = _masked_mean(huber_sq(curv_viol, delta), m_d2) + 0.15 * _masked_mean(huber_sq(d3_viol, delta), m_d3)
    total = loss_mono + loss_curv
    if not want_stats:
        return total, {}
    vals = torch.stack((loss_mono.detach(), loss_curv.detach(), (-d1).amax().detach(), d2.abs().amax().detach())).tolist()
    return total, dict(mono=float(vals[0]), curv=float(vals[1]), max_neg_slope=float(vals[2]), max_abs_d2=float(vals[3]))


def t1_single_lfu_loss(
    log_sig_mu: torch.Tensor,
    log_sig_e: torch.Tensor,
    st: dict[str, torch.Tensor],
    *,
    has_abs: bool,
    has_lfu_thr: bool,
    has_lfu_align: bool,
    n_lfu_e: int,
    huber_delta: float = 1.0,
    e_mask: torch.Tensor | None = None,
    want_stats: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Single-pair ``[N_z, N_E]`` LFU prior returning ``(loss, stats_dict)``."""
    dev = log_sig_mu.device
    diff = log_sig_mu - log_sig_e
    slack_lfu, m_lfu, delta = st["lfu_slack_on_lfu"][None, :], st["lfu_e_mask"], float(huber_delta)
    if has_abs:
        viol_hi = F.relu(diff[:, m_lfu].abs() - slack_lfu)
        loss_hi = _masked_mean(huber_sq(viol_hi, delta), e_mask[:, m_lfu] if e_mask is not None else None)
        if has_lfu_thr:
            m_thr = st["lfu_thr_mask"]
            loss_thr = _masked_mean(huber_sq(F.relu(diff[:, m_thr] - 0.03), delta), e_mask[:, m_thr] if e_mask is not None else None)
        else:
            loss_thr = torch.zeros((), dtype=torch.float64, device=dev)
        loss = loss_hi + 0.5 * loss_thr
    else:
        m_off = st["lfu_align_mask"] if has_lfu_align else m_lfu
        viol_hi = F.relu((diff - diff[:, m_off].mean(dim=1, keepdim=True))[:, m_lfu].abs() - slack_lfu)
        loss = _masked_mean(huber_sq(viol_hi, delta), e_mask[:, m_lfu] if e_mask is not None else None)
    if not want_stats:
        return loss, {}
    max_exc_t = viol_hi.amax().detach() if n_lfu_e > 0 else torch.zeros((), dtype=torch.float64, device=dev)
    vals = torch.stack((loss.detach(), max_exc_t)).tolist()
    return loss, dict(lfu_loss=float(vals[0]), lfu_max_exc=float(vals[1]))


def t1_single_nubar_loss(
    log_sig_nu: torch.Tensor,
    log_sig_nubar: torch.Tensor,
    st: dict[str, torch.Tensor],
    *,
    isospin_asym: float,
    has_abs: bool,
    du: float,
    n_high_e: int,
    n_dis: int,
    huber_delta: float = 1.0,
    e_mask: torch.Tensor | None = None,
    want_stats: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Single-pair ``[N_z, N_E]`` nu/nubar prior returning ``(loss, stats_dict)``."""
    dev = log_sig_nu.device
    ratio_log, m_hi, delta = log_sig_nubar - log_sig_nu, st["high_e_mask"], float(huber_delta)
    loss_bound = torch.zeros((), dtype=torch.float64, device=dev)
    max_exc_t = torch.zeros((), dtype=torch.float64, device=dev)
    if has_abs and n_high_e > 0:
        slack_iso = 0.05 + 1.5 * float(isospin_asym)
        r_hi = ratio_log[:, m_hi]
        viol = F.relu((math.log(1.0 / 3.0) - slack_iso) - r_hi) + F.relu(r_hi - (math.log(3.0) + slack_iso))
        loss_bound = _masked_mean(huber_sq(viol, delta), e_mask[:, m_hi] if e_mask is not None else None)
        if want_stats:
            max_exc_t = viol.amax().detach()
    loss_smooth = torch.zeros((), dtype=torch.float64, device=dev)
    if n_high_e >= 3:
        r_hi = ratio_log[:, m_hi]
        d2_r = (r_hi[:, 2:] - 2.0 * r_hi[:, 1:-1] + r_hi[:, :-2]) / (du * du)
        loss_smooth = _masked_mean(huber_sq(F.relu(d2_r.abs() - 0.35), delta), e_mask[:, m_hi][:, 1:-1] if e_mask is not None else None)
    if n_dis >= 2:
        m_dis = st["dis_mask"]
        r_dis = ratio_log[:, m_dis]
        d1_r = (r_dis[:, 1:] - r_dis[:, :-1]) / du
        m_d1r = (e_mask[:, m_dis][:, :-1] | e_mask[:, m_dis][:, 1:]) if e_mask is not None else None
        loss_smooth = loss_smooth + 0.5 * _masked_mean(huber_sq(F.relu(d1_r.abs() - 0.20), delta), m_d1r)
    total = loss_bound + 0.5 * loss_smooth
    if not want_stats:
        return total, {}
    vals = torch.stack((loss_bound.detach(), loss_smooth.detach(), max_exc_t)).tolist()
    return total, dict(nubar_bound=float(vals[0]), nubar_smooth=float(vals[1]), nubar_max_exc=float(vals[2]))
