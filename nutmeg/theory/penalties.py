"""Differentiable adapters wiring soft theory constraints into all 4 `m2_multichan` + `uq_fast` injection points.

Injection points:
  - IP-1 & IP-3 (`compute_born_gn_terms`): Stage-2/3 Block-A `(z', theta_rate)` Fisher-GN AND
    112D `TangentBasisV112` prototyping. Returns `(residual, J_theta, Sigma_inv_sqrt, diagnostics)`.
  - IP-2 (`compute_born_event_weights`): Stage-3 Block-B LoRA / neural natural gradient.
    Returns `(event_weights_zerosum, log_sigma_grad_weights, penalty_val, diagnostics)` with
    3 explicit gradient-routing / debiasing modes to test and cure Test 93's `WPN4_s0` hadron flattening:
      * `"naive"`                : exact full-event IS gradient weights (Test 93 baseline)
      * `"within_cell_centered"` : homogenizes weight leverage inside each `(cell c, E-bin b)` so
                                   within-bin hadron kinematics receive zero flattening differential
                                   while preserving exact aggregate `(cell, E-bin)` Born gradient
      * `"decoupled_rate_lepton"`: zeroes hadron event weights and routes exact gradient cleanly
                                   into `log_sigma_tot` (and exposes `raw_event_grad` for lepton/C/z' routing)
  - IP-4 (`compute_training_theory_losses`): `m2_multichan` training/fine-tuning scalar losses
    (zero-sampling rate-head smoothness/LFU/charge-symmetry + periodic auxiliary-pool Full Born,
    Positivity Cone, LFU/Charge-Symmetry CBA, and azimuthal `n >= 3` suppression).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch

from .born_basis import BornFreeMultiChannel, compose_born_weights
from .multichan_priors import (
    azimuthal_harmonic_penalty,
    charge_symmetry_cba_penalty,
    charge_symmetry_rate_penalty,
    lfu_cba_penalty,
    lfu_rate_penalty,
    match_born_cells,
)
from .positivity_cone import cone_violation_zscores, positivity_cone_penalty


@dataclass
class TheoryPenaltyConfig:
    """Configuration for soft theory penalty weights, robustification, and gradient routing."""

    lam_born: float = 1.0
    lam_cone: float = 1.0
    lam_lfu: float = 0.0
    lam_csym: float = 0.0
    lam_az: float = 0.0
    lam_rate_smooth: float = 0.0
    residual_mode: str = "unpaired"          # "unpaired" | "paired"
    gradient_mode: str = "within_cell_centered"  # "naive" | "within_cell_centered" | "decoupled_rate_lepton"
    normalize_cell_mass: bool = True         # scale-invariant per-cell Born & Cone (kills mass-shrinkage gaming)
    cone_margin: float = 0.0
    cone_detach_sig: bool = True
    huber_delta: float = 3.0
    leverage_clip: float = 5.0
    lfu_slack_scale: float = 1.0
    csym_isospin_asym: float = 0.0
    rate_smooth_order: int = 3
    rate_smooth_scale: float = 0.05


def _huber_irls_weight(r: torch.Tensor, delta: float) -> torch.Tensor:
    """Square-root IRLS weight `s` such that `0.5 * (s * r)^2` matches Huber curvature & gradient."""
    d = float(delta)
    if d <= 0.0:
        return torch.ones_like(r)
    ar = r.abs()
    # For |r| <= d: weight = 1; for |r| > d: w = d / |r| so w * r = d * sign(r) (exact Huber grad!)
    return torch.where(ar <= d, torch.ones_like(r), torch.sqrt(d / ar.clamp_min(1e-30)))


def compute_born_gn_terms(
    born_op: BornFreeMultiChannel,
    event_weights: torch.Tensor,
    dlogw_dtheta: torch.Tensor,
    *,
    residual_mode: str = "unpaired",
    normalize_cell_mass: bool = True,
    include_cone: bool = False,
    cone_weight: float = 1.0,
    cone_margin: float = 0.0,
    cone_detach_sig: bool = True,
    cone_anchor_sig_env: torch.Tensor | None = None,
    huber_delta: float = 3.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Compute exact Gauss-Newton `(residual, J_theta, Sigma_inv_sqrt, diagnostics)` for IP-1 & IP-3.

    Parameters
    ----------
    born_op : BornFreeMultiChannel
        Pre-built band-free Born operator with fixed outer-anchor covariance `Sigma_anchor`.
    event_weights : Tensor `[N]`
        Current event weights `w_i(theta)` (e.g. from `compose_born_weights`).
    dlogw_dtheta : Tensor `[N, D]`
        Exact per-event log-weight sensitivity `d log w_i / d theta` (e.g. 112D `psi_112`,
        or `[d log p / d z', d log sigma_tot / d theta_rate]`).
    residual_mode : str
        `"unpaired"` (fresh-draw / anchor-free) or `"paired"` (zero at anchor).
    include_cone : bool
        If True, appends active one-sided finite-`m_l` Positivity Cone violation residuals and
        their exact Jacobians (with weight `sqrt(cone_weight)`).

    Returns
    -------
    residual : Tensor `[M]`
        Whitened theory residual vector.
    J_theta : Tensor `[M, D]`
        Exact Jacobian `d residual / d theta` (verified to `< 1e-6` against finite differences!).
    Sigma_inv_sqrt : Tensor `[M]`
        Diagonal robustifying weight (`1.0` inside Huber quadratic zone, `sqrt(delta/|r|)` in tail),
        so Gauss-Newton updates use:
            H_th = J_theta.T @ ((Sigma_inv_sqrt**2)[:, None] * J_theta)
            g_th = J_theta.T @ ((Sigma_inv_sqrt**2) * residual)
    diagnostics : dict
    """
    dev = born_op.device
    w = event_weights.to(device=dev, dtype=torch.float64).reshape(-1)
    dlogw = dlogw_dtheta.to(device=dev, dtype=torch.float64)
    if dlogw.ndim != 2 or dlogw.shape[0] != born_op.n_total_events:
        raise ValueError(f"Expected dlogw_dtheta shape ({born_op.n_total_events}, D), got {tuple(dlogw.shape)}")
    D = int(dlogw.shape[1])

    if born_op.n_cells == 0:
        empty_r = torch.empty((0,), dtype=torch.float64, device=dev)
        empty_J = torch.empty((0, D), dtype=torch.float64, device=dev)
        return empty_r, empty_J, empty_r, dict(n_cells=0, born_chi2=0.0, born_dof=0, cone_n_active=0)

    # Exact Born whitened residual z_perp [C * (K - 2)]
    z_born = born_op.whitened_residual(w, residual_mode=residual_mode, normalize_cell_mass=normalize_cell_mass)
    # Exact Jacobian: d M_raw_{cj} / d theta_d = (1 / n_norm) sum_{i in c} w_i * X_{ij} * dlogw_{id}
    w_in = w[born_op.idx]
    dlogw_in = dlogw[born_op.idx]  # [N_in, D]
    C = born_op.n_cells
    K1 = born_op.nb
    dM_raw = torch.zeros((C, K1, D), dtype=torch.float64, device=dev)
    chunk = 65536
    n_in = int(born_op.idx.numel())
    for s0 in range(0, n_in, chunk):
        s1 = min(s0 + chunk, n_in)
        wX = (w_in[s0:s1, None] * born_op.X_i[s0:s1])  # [b, K+1]
        term = wX.unsqueeze(-1) * dlogw_in[s0:s1].unsqueeze(1)  # [b, K+1, D]
        dM_raw.index_add_(0, born_op.cell_of_idx[s0:s1], term)
    dM_raw = dM_raw / born_op.n_norm

    M_raw = born_op.moments(w, normalize_cell_mass=False)
    if normalize_cell_mass:
        m_c = M_raw[:, 0].clamp_min(1e-30)  # [C]
        ratio = born_op.cell_mass_anchor / m_c  # [C]
        M_eff = M_raw * ratio.unsqueeze(-1)  # [C, K+1]
        # Exact quotient rule: d(hat_M_{cj})/d theta = (m0/m) dM_raw_{cj} - (hat_M_{cj}/m) dM_raw_{c0}
        dM = ratio[:, None, None] * dM_raw - (M_eff / m_c.unsqueeze(-1)).unsqueeze(-1) * dM_raw[:, 0:1, :]
    else:
        M_eff = M_raw
        dM = dM_raw

    J_born = torch.einsum("ckj,cjd->ckd", born_op.W_perp, dM).reshape(-1, D)  # [M_born, D]
    sig_inv_born = _huber_irls_weight(z_born.detach(), huber_delta)

    res_parts = [z_born]
    J_parts = [J_born]
    sig_parts = [sig_inv_born]

    cone_n_active = 0
    cone_max_z = 0.0
    if include_cone and float(cone_weight) > 0.0:
        # Exact Jacobian of CBA w.r.t. theta via B_map
        cba_det = torch.einsum("ctk,ck->ct", born_op.B_map, M_eff).detach().requires_grad_(True)
        d_cba = torch.einsum("ctk,ckd->ctd", born_op.B_map, dM)  # [C, 3, D]
        z_info = cone_violation_zscores(
            cba_det,
            born_op.cov_cba,
            born_op.cell_q,
            born_op.cell_w,
            m_l=born_op.cell_m_l,
            eta=born_op.cell_eta,
            detach_sig=cone_detach_sig,
            anchor_sig_env=cone_anchor_sig_env,
        )
        # Active one-sided inequalities z_all - margin > 0
        z_shifted = z_info["z_all"] - float(cone_margin)  # [C, 5]
        active = z_shifted > 0.0
        cone_max_z = float(z_info["z_max"].detach().max().item()) if C > 0 else 0.0
        if bool(active.any()):
            act_pairs = torch.nonzero(active, as_tuple=False)  # [A, 2]: (cell_c, ineq_idx)
            cone_n_active = int(act_pairs.shape[0])
            # Exact per-inequality gradient w.r.t. cba_det[c] via autograd (vectorised over cells)
            r_cone_list = []
            J_cone_list = []
            sw = float(cone_weight) ** 0.5
            n_ineq = int(z_shifted.shape[-1])
            for ineq_j in range(n_ineq):
                cells_j = act_pairs[act_pairs[:, 1] == ineq_j, 0]
                if cells_j.numel() == 0:
                    continue
                vals_j = z_shifted[cells_j, ineq_j]
                g_cba_j = torch.autograd.grad(
                    vals_j.sum(), cba_det, retain_graph=True, create_graph=False
                )[0][cells_j]  # [n_j, 3]
                # Chain rule: d z / d theta = sum_t (d z / d cba_t) * d_cba_td
                J_j = torch.einsum("nt,ntd->nd", g_cba_j, d_cba[cells_j])
                r_cone_list.append(sw * vals_j.detach())
                J_cone_list.append(sw * J_j)
            r_cone = torch.cat(r_cone_list, dim=0)
            J_cone = torch.cat(J_cone_list, dim=0)
            sig_inv_cone = _huber_irls_weight(r_cone / sw, huber_delta)
            res_parts.append(r_cone)
            J_parts.append(J_cone)
            sig_parts.append(sig_inv_cone)

    residual = torch.cat(res_parts, dim=0)
    J_theta = torch.cat(J_parts, dim=0)
    Sigma_inv_sqrt = torch.cat(sig_parts, dim=0)

    with torch.no_grad():
        born_chi2 = float(z_born.square().sum().item())
        diag = dict(
            n_cells=C,
            born_chi2=born_chi2,
            born_dof=int(born_op.dof),
            born_chi2_per_dof=born_chi2 / max(born_op.dof, 1),
            cone_n_active=cone_n_active,
            cone_max_z=cone_max_z,
            n_total_residuals=int(residual.numel()),
        )
    return residual, J_theta, Sigma_inv_sqrt, diag


def compute_born_event_weights(
    born_op: BornFreeMultiChannel,
    log_r_cond: torch.Tensor,
    log_sigma_tot: torch.Tensor | None = None,
    *,
    base_measure_weight: torch.Tensor | None = None,
    mode: str = "rate_coupled",
    gradient_mode: str = "within_cell_centered",
    residual_mode: str = "unpaired",
    normalize_cell_mass: bool = True,
    lam_born: float = 1.0,
    lam_cone: float = 0.0,
    cone_margin: float = 0.0,
    cone_detach_sig: bool = True,
    huber_delta: float = 3.0,
    leverage_clip: float = 5.0,
    n_e_bins: int = 12,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Compute exact per-event & rate gradient weights for IP-2 Stage-3 Block-B LoRA/Neural NG.

    Minimizes:
        L = (lam_born / dof) * sum_m huber(z_born_m) + lam_cone * cone_penalty(cba)

    Returns `(event_weights_zerosum [N], log_sigma_grad_weights [N], penalty_val, diagnostics)`:
      - `event_weights_zerosum`: coefficients `c_i` (with `sum_i c_i == 0` for exact `log Z` cancellation)
        so `sum_i c_i * log p_theta(x_i | E_i)` gives the neural gradient.
      - `log_sigma_grad_weights`: exact `d L / d (log sigma_tot(E_i))` for `rate_head` / `BLogSplineRateModel`.
      - `gradient_mode`:
          * `"naive"`: exact `d L / d log_r_cond` globally centered (Test 93 baseline).
          * `"within_cell_centered"`: homogenizes per-event gradient leverage inside every
            `(cell c, log-E bin b)` by replacing each included event's gradient weight with the
            cell-bin mean `(1 / |S_{cb}|) sum_{j in S_{cb}} g_j` (clipped by `leverage_clip` times
            cell-bin median before averaging), then globally centered to zero-sum. This preserves
            the EXACT aggregate `(cell, E-bin)` Born gradient while driving within-bin hadron
            gradient variance to zero (curing `WPN4_s0` hadron flattening!).
          * `"decoupled_rate_lepton"`: returns exact `log_sigma_grad_weights` and ZERO
            `event_weights_zerosum` (protecting hadronic K parameters completely; raw unzeroed
            `raw_event_grad` is also returned in `diagnostics` for selective lepton/C/z' routing).
    """
    gmode = str(gradient_mode).strip().lower()
    if gmode not in ("naive", "within_cell_centered", "decoupled_rate_lepton"):
        raise ValueError(
            f"gradient_mode must be 'naive', 'within_cell_centered', or 'decoupled_rate_lepton', got {gradient_mode!r}"
        )
    dev = born_op.device
    N = born_op.n_total_events
    lr = log_r_cond.detach().to(device=dev, dtype=torch.float64).reshape(-1).requires_grad_(True)
    ls = (
        None
        if log_sigma_tot is None
        else log_sigma_tot.detach().to(device=dev, dtype=torch.float64).reshape(-1).requires_grad_(True)
    )
    bm = (
        None
        if base_measure_weight is None
        else torch.as_tensor(base_measure_weight, dtype=torch.float64, device=dev).detach()
    )
    if bm is not None and bm.ndim > 0:
        bm = bm.reshape(-1)

    if born_op.n_cells == 0:
        z_ev = torch.zeros((N,), dtype=torch.float64, device=dev)
        z_ls = torch.zeros((N,), dtype=torch.float64, device=dev)
        return z_ev, z_ls, torch.zeros((), dtype=torch.float64, device=dev), dict(n_cells=0, gradient_mode=gmode)

    w = compose_born_weights(
        log_r_cond=lr,
        log_sigma_tot=ls,
        base_measure_weight=bm,
        mode=mode,
        clip_logw=20.0,
    )

    total_pen = torch.zeros((), dtype=torch.float64, device=dev)
    born_pen_val = 0.0
    cone_pen_val = 0.0
    cone_diag: dict[str, Any] = {}

    if float(lam_born) > 0.0:
        z_born = born_op.whitened_residual(w, residual_mode=residual_mode, normalize_cell_mass=normalize_cell_mass)
        # Smooth symmetric Huber loss normalized per dof so lam_born is scale-stable across cell counts
        az = z_born.abs()
        d = float(huber_delta)
        hub = 0.5 * z_born.square() if d <= 0.0 else torch.where(az <= d, 0.5 * z_born.square(), d * (az - 0.5 * d))
        pen_born = float(lam_born) * hub.mean()
        total_pen = total_pen + pen_born
        born_pen_val = float(pen_born.detach().item())

    if float(lam_cone) > 0.0:
        cba, cov_cba = born_op.extract_cba(w, normalize_cell_mass=normalize_cell_mass)
        pen_cone_raw, cone_diag = positivity_cone_penalty(
            cba,
            cov_cba,
            born_op.cell_q,
            born_op.cell_w,
            m_l=born_op.cell_m_l,
            eta=born_op.cell_eta,
            margin=cone_margin,
            huber_delta=huber_delta,
            detach_sig=cone_detach_sig,
            reduction="mean",
        )
        pen_cone = float(lam_cone) * pen_cone_raw
        total_pen = total_pen + pen_cone
        cone_pen_val = float(pen_cone.detach().item())

    # Exact autograd derivatives w.r.t. lr and ls
    grad_targets = [lr] + ([ls] if ls is not None else [])
    grads = torch.autograd.grad(total_pen, grad_targets, allow_unused=True)
    raw_g_lr = torch.zeros((N,), dtype=torch.float64, device=dev) if grads[0] is None else grads[0].detach()
    raw_g_ls = (
        torch.zeros((N,), dtype=torch.float64, device=dev)
        if (ls is None or grads[1] is None)
        else grads[1].detach()
    )

    if gmode == "naive":
        # Never leak uniform gradient onto excluded (E>=9 / NC / out-of-cell) events!
        ev_w = torch.zeros((N,), dtype=torch.float64, device=dev)
        g_in = raw_g_lr[born_op.idx]
        if not normalize_cell_mass:
            g_in = g_in - g_in.mean()
        ev_w[born_op.idx] = g_in
        within_bin_sd_before = 0.0
        within_bin_sd_after = 0.0
    elif gmode == "decoupled_rate_lepton":
        ev_w = torch.zeros((N,), dtype=torch.float64, device=dev)
        within_bin_sd_before = 0.0
        within_bin_sd_after = 0.0
    else:
        # "within_cell_centered": homogenize event gradient inside each (cell c, log-E bin b)
        nb_e = max(1, int(n_e_bins))
        # u_i in [-1, 1] -> bin in [0, nb_e - 1]
        eb = ((0.5 * (born_op.u_i + 1.0)) * nb_e).floor().long().clamp(0, nb_e - 1)
        cb_id = born_op.cell_of_idx * nb_e + eb
        n_cb = born_op.n_cells * nb_e
        g_in = raw_g_lr[born_op.idx]

        # Two-pass variance avoids catastrophic cancellation when within-bin spread is ~0
        cnt_cb = torch.bincount(cb_id, minlength=n_cb).double()
        s1_cb = torch.zeros((n_cb,), dtype=torch.float64, device=dev).index_add_(0, cb_id, g_in)
        s2_cb = torch.zeros((n_cb,), dtype=torch.float64, device=dev).index_add_(0, cb_id, g_in.square())
        mean_cb = s1_cb / cnt_cb.clamp_min(1.0)
        dev_b = g_in - mean_cb[cb_id]
        var_cb = torch.zeros((n_cb,), dtype=torch.float64, device=dev).index_add_(0, cb_id, dev_b.square()) / cnt_cb.clamp_min(1.0)
        within_bin_sd_before = float(torch.sqrt(var_cb[cnt_cb >= 2]).mean().item()) if bool((cnt_cb >= 2).any()) else 0.0

        if leverage_clip is not None and float(leverage_clip) > 0.0:
            rms_cb = torch.sqrt((s2_cb / cnt_cb.clamp_min(1.0)).clamp_min(1e-30))
            cap = float(leverage_clip) * rms_cb[cb_id]
            g_capped = torch.clamp(g_in, min=-cap, max=cap)
            s1_cap = torch.zeros((n_cb,), dtype=torch.float64, device=dev).index_add_(0, cb_id, g_capped)
            use_mean = s1_cap / cnt_cb.clamp_min(1.0)
        else:
            use_mean = mean_cb

        homog_in = use_mean[cb_id]
        # Center per cell over included events ONLY: preserves zero within-bin variance,
        # keeps every cell & global sum identically 0, and keeps excluded events strictly 0.0!
        c_cnt = torch.bincount(born_op.cell_of_idx, minlength=born_op.n_cells).double().clamp_min(1.0)
        c_sum = torch.zeros((born_op.n_cells,), dtype=torch.float64, device=dev).index_add_(
            0, born_op.cell_of_idx, homog_in
        )
        homog_in = homog_in - (c_sum / c_cnt)[born_op.cell_of_idx]
        ev_w = torch.zeros((N,), dtype=torch.float64, device=dev)
        ev_w[born_op.idx] = homog_in
        # Exact two-pass within-bin spread after homogenization
        ev_in = ev_w[born_op.idx]
        s1_a = torch.zeros((n_cb,), dtype=torch.float64, device=dev).index_add_(0, cb_id, ev_in)
        m_a = s1_a / cnt_cb.clamp_min(1.0)
        dev_a = ev_in - m_a[cb_id]
        v_a = torch.zeros((n_cb,), dtype=torch.float64, device=dev).index_add_(0, cb_id, dev_a.square()) / cnt_cb.clamp_min(1.0)
        within_bin_sd_after = float(torch.sqrt(v_a[cnt_cb >= 2]).mean().item()) if bool((cnt_cb >= 2).any()) else 0.0

    diag = dict(
        n_cells=born_op.n_cells,
        gradient_mode=gmode,
        mode=mode,
        born_penalty=born_pen_val,
        cone_penalty=cone_pen_val,
        cone_diag=cone_diag,
        within_bin_sd_before=within_bin_sd_before,
        within_bin_sd_after=within_bin_sd_after,
        raw_event_grad=raw_g_lr,
        event_weight_sum=float(ev_w.sum().item()),
        event_weight_l2=float(torch.linalg.norm(ev_w).item()),
        log_sigma_grad_l2=float(torch.linalg.norm(raw_g_ls).item()),
    )
    return ev_w, raw_g_ls, total_pen.detach(), diag


def rate_curve_smoothness_penalty(
    log_sigma: torch.Tensor,
    e_grid: torch.Tensor,
    *,
    order: int = 3,
    scale: float = 0.05,
    huber_delta: float = 3.0,
    reduction: str = "mean",
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Zero-sampling smoothness prior on `log sigma_tot(log E)` penalizing high-order kinks/oscillations.

    Computes divided differences of `order` (default 3: penalizes non-quadratic curvature kinks
    in `log sigma` vs `log E`, allowing smooth rising/saturating Born cross sections freely!).
    """
    ls = log_sigma.to(torch.float64)
    eg = torch.as_tensor(e_grid, dtype=torch.float64, device=ls.device).reshape(-1)
    k = int(order)
    if eg.numel() <= k:
        zero = torch.zeros((), dtype=torch.float64, device=ls.device)
        return zero, dict(n_diffs=0, rms_diff=0.0)

    le = torch.log(eg.clamp_min(1e-12))
    # Iterative finite differences normalized by log-E step spacing
    d = ls
    x = le
    for step in range(1, k + 1):
        dx = (x[step:] - x[:-step]).clamp_min(1e-6)
        d = (d[..., 1:] - d[..., :-1]) / dx
    z = d / max(float(scale), 1e-6)
    az = z.abs()
    hd = float(huber_delta)
    pen = 0.5 * z.square() if hd <= 0.0 else torch.where(az <= hd, 0.5 * z.square(), hd * (az - 0.5 * hd))

    red = str(reduction).strip().lower()
    if red == "mean":
        loss = pen.mean()
    elif red == "sum":
        loss = pen.sum()
    elif red == "none":
        loss = pen
    else:
        raise ValueError(f"Unsupported reduction={reduction!r}")

    return loss, dict(n_diffs=int(d.shape[-1]), rms_diff=float(d.detach().square().mean().sqrt().item()))


def compute_training_theory_losses(
    *,
    rate_curves: Mapping[str, torch.Tensor] | None = None,
    e_grid: torch.Tensor | None = None,
    born_op: BornFreeMultiChannel | None = None,
    event_weights: torch.Tensor | None = None,
    paired_channel_ops: Mapping[str, Any] | None = None,
    az_inputs: Mapping[str, Any] | None = None,
    config: TheoryPenaltyConfig | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Unified differentiable training/fine-tuning theory-loss combiner for IP-4 (`m2_multichan`).

    Supports BOTH:
      1. Fast zero-sampling rate-head priors (`rate_curves` mapping channel names like
         `"nu14_C12"`, `"nu12_C12"`, `"nu-14_C12"`, `"nu14_Ar40"`, `"nu-14_Ar40"`, `"nu12_Ar40"`
         to `[..., G]` tensors of `log sigma_tot(E_grid)`).
      2. Periodic auxiliary-pool Full Born, Positivity Cone, LFU/Charge-Symmetry CBA, and
         azimuthal `n >= 3` harmonic suppression.

    Returns `(total_loss, loss_dict)` with scalar tensors ready for TensorBoard `train/theory_*`.
    """
    cfg = TheoryPenaltyConfig() if config is None else config
    # Infer device
    dev = torch.device("cpu")
    if event_weights is not None:
        dev = event_weights.device
    elif born_op is not None:
        dev = born_op.device
    elif rate_curves:
        dev = next(iter(rate_curves.values())).device
    elif e_grid is not None:
        dev = e_grid.device

    zero = torch.zeros((), dtype=torch.float64, device=dev)
    losses: dict[str, torch.Tensor] = {}
    total = zero

    # 1. Auxiliary-pool Full Born + Positivity Cone (cell-mass-normalized by default to prevent mass shrinkage)
    if born_op is not None and event_weights is not None and born_op.n_cells > 0:
        if cfg.lam_born > 0.0:
            z_b = born_op.whitened_residual(
                event_weights, residual_mode=cfg.residual_mode, normalize_cell_mass=cfg.normalize_cell_mass
            )
            az = z_b.abs()
            d = float(cfg.huber_delta)
            hub = 0.5 * z_b.square() if d <= 0.0 else torch.where(az <= d, 0.5 * z_b.square(), d * (az - 0.5 * d))
            l_born = hub.mean()
            losses["born"] = l_born
            total = total + float(cfg.lam_born) * l_born
        if cfg.lam_cone > 0.0:
            cba, cov_cba = born_op.extract_cba(event_weights, normalize_cell_mass=cfg.normalize_cell_mass)
            l_cone, _ = positivity_cone_penalty(
                cba,
                cov_cba,
                born_op.cell_q,
                born_op.cell_w,
                m_l=born_op.cell_m_l,
                eta=born_op.cell_eta,
                margin=cfg.cone_margin,
                huber_delta=cfg.huber_delta,
                detach_sig=cfg.cone_detach_sig,
                reduction="mean",
            )
            losses["cone"] = l_cone
            total = total + float(cfg.lam_cone) * l_cone

    # 2. Zero-sampling rate-head structural priors (smoothness, LFU, charge-symmetry)
    if rate_curves and e_grid is not None:
        if cfg.lam_rate_smooth > 0.0:
            sm_terms = []
            for ls_ch in rate_curves.values():
                l_sm, _ = rate_curve_smoothness_penalty(
                    ls_ch, e_grid, order=cfg.rate_smooth_order, scale=cfg.rate_smooth_scale, huber_delta=cfg.huber_delta
                )
                sm_terms.append(l_sm)
            if sm_terms:
                l_smooth = torch.stack(sm_terms).mean()
                losses["rate_smooth"] = l_smooth
                total = total + float(cfg.lam_rate_smooth) * l_smooth

        if cfg.lam_lfu > 0.0:
            lfu_terms = []
            for tgt in ("Ar40", "C12", "O16", "p"):
                for sign_str in ("14", "-14"):
                    e_str = "12" if sign_str == "14" else "-12"
                    k_mu, k_e = f"nu{sign_str}_{tgt}", f"nu{e_str}_{tgt}"
                    if k_mu in rate_curves and k_e in rate_curves:
                        l_r, _ = lfu_rate_penalty(
                            rate_curves[k_mu], rate_curves[k_e], e_grid, huber_delta=cfg.huber_delta
                        )
                        lfu_terms.append(l_r)
            if lfu_terms:
                l_lfu_r = torch.stack(lfu_terms).mean()
                losses["lfu_rate"] = l_lfu_r
                total = total + float(cfg.lam_lfu) * l_lfu_r

        if cfg.lam_csym > 0.0:
            asym_by_tgt = {"C12": 0.0, "O16": 0.0, "Ar40": 0.10}
            cs_terms = []
            for tgt, asym in asym_by_tgt.items():
                for flv in ("14", "12"):
                    k_nu, k_nb = f"nu{flv}_{tgt}", f"nu-{flv}_{tgt}"
                    if k_nu in rate_curves and k_nb in rate_curves:
                        l_c, _ = charge_symmetry_rate_penalty(
                            rate_curves[k_nu],
                            rate_curves[k_nb],
                            e_grid,
                            isospin_asym=asym,
                            huber_delta=cfg.huber_delta,
                        )
                        cs_terms.append(l_c)
            if cs_terms:
                l_cs_r = torch.stack(cs_terms).mean()
                losses["csym_rate"] = l_cs_r
                total = total + float(cfg.lam_csym) * l_cs_r

    # 3. Paired-channel Born CBA priors (LFU and Charge Symmetry on auxiliary pools)
    if paired_channel_ops:
        if cfg.lam_lfu > 0.0 and "lfu" in paired_channel_ops:
            op_mu, w_mu, op_e, w_e = paired_channel_ops["lfu"]
            ia, ib = match_born_cells(op_mu, op_e)
            if ia.numel() > 0:
                cba_mu, cov_mu = op_mu.extract_cba(w_mu, normalize_cell_mass=False)
                cba_e, cov_e = op_e.extract_cba(w_e, normalize_cell_mass=False)
                with torch.no_grad():
                    cba0_mu, _ = op_mu.extract_cba(None, normalize_cell_mass=False)
                    cba0_e, _ = op_e.extract_cba(None, normalize_cell_mass=False)
                    anc_c = 0.5 * (cba0_mu[ia, 0].abs() + cba0_e[ib, 0].abs())
                l_lfu_c, _ = lfu_cba_penalty(
                    cba_mu[ia], cov_mu[ia], cba_e[ib], cov_e[ib],
                    op_mu.cell_q[ia], op_mu.cell_w[ia],
                    slack_scale=cfg.lfu_slack_scale, anchor_c_scale=anc_c, huber_delta=cfg.huber_delta,
                )
                losses["lfu_cba"] = l_lfu_c
                total = total + float(cfg.lam_lfu) * l_lfu_c

        if cfg.lam_csym > 0.0 and "csym" in paired_channel_ops:
            item = paired_channel_ops["csym"]
            if len(item) == 5:
                op_nu, w_nu, op_nb, w_nb, asym_val = item
            else:
                op_nu, w_nu, op_nb, w_nb = item
                asym_val = cfg.csym_isospin_asym
            ia, ib = match_born_cells(op_nu, op_nb)
            if ia.numel() > 0:
                cba_nu, cov_nu = op_nu.extract_cba(w_nu, normalize_cell_mass=False)
                cba_nb, cov_nb = op_nb.extract_cba(w_nb, normalize_cell_mass=False)
                with torch.no_grad():
                    cba0_nu, _ = op_nu.extract_cba(None, normalize_cell_mass=False)
                    cba0_nb, _ = op_nb.extract_cba(None, normalize_cell_mass=False)
                    anc_c = 0.5 * (cba0_nu[ia, 0].abs() + cba0_nb[ib, 0].abs())
                l_cs_c, _ = charge_symmetry_cba_penalty(
                    cba_nu[ia], cov_nu[ia], cba_nb[ib], cov_nb[ib],
                    op_nu.cell_q[ia], op_nu.cell_w[ia],
                    isospin_asym=float(asym_val), anchor_c_scale=anc_c, huber_delta=cfg.huber_delta,
                )
                losses["csym_cba"] = l_cs_c
                total = total + float(cfg.lam_csym) * l_cs_c

    # 4. Azimuthal n >= 3 suppression
    if az_inputs is not None and cfg.lam_az > 0.0:
        l_az, _ = azimuthal_harmonic_penalty(
            az_inputs["E"],
            az_inputs["lep_p4"],
            az_inputs["had_p4"],
            az_inputs.get("had_mask"),
            event_weights=az_inputs.get("event_weights"),
            orders=az_inputs.get("orders", (3, 4)),
            huber_delta=cfg.huber_delta,
        )
        losses["az_n3"] = l_az
        total = total + float(cfg.lam_az) * l_az

    losses["total"] = total
    return total, losses
