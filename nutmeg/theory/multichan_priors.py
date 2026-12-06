"""Multi-channel structural scattering priors unlocked by `m2_multichan`.

Implements exact, physics-grounded soft penalties across reaction channels and kinematics:
1. Lepton Flavor Universality (`nu_mu <-> nu_e`, `nubar_mu <-> nubar_e`):
   - Exact high-E structure equality `C^(nu_mu) == C^(nu_e)` (exact to all orders in `m_mu`!)
     plus calibrated `O(m_mu^2 / (Q^2 + m_mu^2))` slack on `B` and `A`.
   - Zero-sampling total-rate LFU consistency for `C.rate_head` / `BLogSplineRateModel`.
2. Charge Symmetry / V-A Helicity Swap (`nu <-> nubar`):
   - Exact finite-`m_l` isoscalar identities (exact for ALL PSD `W_{mu nu}`, incl. `W_4, W_5`!):
       (i)   C^(nu) - C^(nubar) == 0
       (ii)  (A^(nu) - A^(nubar)) + [omega (Q^2 + m_l^2) / (2 Q^2)] * (B^(nu) - B^(nubar)) == 0
       (iii) |B^(nu) - B^(nubar)| <= 2 |q| * (C^(nu) + C^(nubar)) / 2
     with explicit `(N - Z) / A` isospin-breaking slack (0 for C12/O16; 0.10 for Ar40).
   - Zero-sampling high-E total-rate ratio bound `1/3 <= sigma_nubar / sigma_nu <= 3` (smooth hinge).
3. Azimuthal `n >= 3` harmonic suppression (`q`-frame `cos n phi`, `sin n phi`, `n = 3, 4`):
   - One-boson exchange forbids all `n >= 3` azimuthal harmonics around `q_hat`!
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import torch

from .born_basis import M_E_GEV, M_MU_GEV, BornFreeMultiChannel
from .positivity_cone import _huber_hinge


def _huber_sym(z: torch.Tensor, delta: float = 3.0) -> torch.Tensor:
    """Smooth symmetric C^1 Huber loss on `z`."""
    az = z.abs()
    d = float(delta)
    if d <= 0.0:
        return 0.5 * z.square()
    return torch.where(az <= d, 0.5 * z.square(), d * (az - 0.5 * d))


def match_born_cells(
    op_a: BornFreeMultiChannel,
    op_b: BornFreeMultiChannel,
    *,
    require_same_target: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return aligned cell-index tensors `(idx_a, idx_b)` matching `(level, iq, iw, is_cc[, target_A])`."""
    if op_a.n_cells == 0 or op_b.n_cells == 0:
        dev = op_a.device
        return torch.empty(0, dtype=torch.long, device=dev), torch.empty(0, dtype=torch.long, device=dev)
    tA_a = op_a.cell_target_A.cpu().tolist()
    tA_b = op_b.cell_target_A.cpu().tolist()
    map_b: dict[tuple[int, ...], int] = {}
    for j, k in enumerate(op_b.cell_keys):
        full_k = (*k, tA_b[j]) if require_same_target else tuple(k)
        map_b[full_k] = j
    ia: list[int] = []
    ib: list[int] = []
    for i, k in enumerate(op_a.cell_keys):
        full_k = (*k, tA_a[i]) if require_same_target else tuple(k)
        if full_k in map_b:
            ia.append(i)
            ib.append(map_b[full_k])
    dev = op_a.device
    return torch.tensor(ia, dtype=torch.long, device=dev), torch.tensor(ib, dtype=torch.long, device=dev)


def lfu_cba_penalty(
    cba_numu: torch.Tensor,
    cov_numu: torch.Tensor,
    cba_nue: torch.Tensor,
    cov_nue: torch.Tensor,
    q_mag: torch.Tensor,
    omega: torch.Tensor,
    *,
    m_mu: float = M_MU_GEV,
    m_e: float = M_E_GEV,
    eta: float = 1.0,
    slack_scale: float = 1.0,
    c_rel_slack: float = 0.0,
    anchor_c_scale: torch.Tensor | None = None,
    detach_slack: bool = True,
    profile_scale: bool = False,
    huber_delta: float = 3.0,
    reduction: str = "mean",
    eps_sig: float = 1e-12,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Lepton Flavor Universality (`nu_mu <-> nu_e`) penalty on matched `(q_mag, omega)` cells.

    Physics: for identical hadronic tensors `W_{mu nu}`, the `C` coefficient (`E^0` high-energy limit)
    is IDENTICAL for `m_mu` and `m_e` (`W_4, W_5` vanish in `C`), while `B` and `A` differ by
    `O(m_mu^2 / (Q^2 + m_mu^2))` kinematic + `W_4, W_5` terms. We combine the anchor covariances
    `cov_numu + cov_nue` with calibrated diagonal `O(m_mu^2 / (Q^2 + m_mu^2))` slack on `B` and `A`
    (and optional `c_rel_slack` on `C` for radiative/nuclear-Coulomb allowance).
    """
    _ = eta  # LFU identities hold for both nu (eta=+1) and nubar (eta=-1)
    if cba_numu.numel() == 0 or cba_nue.numel() == 0:
        zero = torch.zeros((), dtype=torch.float64, device=cba_numu.device)
        return zero, dict(n_cells=0, chi2_per_dof=0.0, max_z_C=0.0)

    c1 = cba_numu.to(torch.float64)
    c2 = cba_nue.to(device=c1.device, dtype=torch.float64)
    v1 = cov_numu.detach().to(device=c1.device, dtype=torch.float64)
    v2 = cov_nue.detach().to(device=c1.device, dtype=torch.float64)
    scale_used = 1.0
    if profile_scale:
        with torch.no_grad():
            wt_c = 1.0 / (v1[..., 0, 0] + v2[..., 0, 0]).clamp_min(eps_sig * eps_sig)
            num_s = (wt_c * c1[..., 0] * c2[..., 0]).sum()
            den_s = (wt_c * c2[..., 0].square()).sum().clamp_min(eps_sig * eps_sig)
            scale_used = float(torch.clamp(num_s / den_s, 0.25, 4.0).item())
        c2 = c2 * scale_used
        v2 = v2 * (scale_used * scale_used)
    q = torch.as_tensor(q_mag, dtype=torch.float64, device=c1.device).reshape(-1)
    w = torch.as_tensor(omega, dtype=torch.float64, device=c1.device).reshape(-1)

    Q2 = (q * q - w * w).clamp_min(1e-12)
    dm2 = abs(float(m_mu) ** 2 - float(m_e) ** 2)
    mass_frac = dm2 / (Q2 + dm2)
    if anchor_c_scale is not None:
        c_scale = torch.as_tensor(anchor_c_scale, dtype=torch.float64, device=c1.device).detach().abs().clamp_min(1e-12)
    elif detach_slack:
        c_scale = (0.5 * (c1[..., 0].detach().abs() + c2[..., 0].detach().abs())).clamp_min(1e-12)
    else:
        c_scale = (0.5 * (c1[..., 0].abs() + c2[..., 0].abs())).clamp_min(1e-12)

    # Calibrated physical m_mu^2 slack on (C, B, A)
    s_C = float(c_rel_slack) * c_scale
    s_B = float(slack_scale) * mass_frac * (2.0 * q) * c_scale
    s_A = float(slack_scale) * mass_frac * (q * q) * c_scale
    slack_diag = torch.stack([s_C.square(), s_B.square(), s_A.square()], dim=-1)  # [C, 3]

    cov_tot = v1 + v2 + torch.diag_embed(slack_diag)
    cov_tot = 0.5 * (cov_tot + cov_tot.transpose(-1, -2))
    # Safe Cholesky / eigen whitening
    evals, evecs = torch.linalg.eigh(cov_tot)
    evals_safe = evals.clamp_min(eps_sig * eps_sig)
    inv_half = (evecs * evals_safe.rsqrt().unsqueeze(-2)) @ evecs.transpose(-1, -2)

    diff = c1 - c2  # [C, 3]
    z_vec = torch.einsum("...ij,...j->...i", inv_half, diff)  # [C, 3]
    per_cell = _huber_sym(z_vec, delta=huber_delta).sum(dim=-1)  # [C]

    red = str(reduction).strip().lower()
    if red == "mean":
        loss = per_cell.mean()
    elif red == "sum":
        loss = per_cell.sum()
    elif red == "none":
        loss = per_cell
    else:
        raise ValueError(f"Unsupported reduction={reduction!r}")

    with torch.no_grad():
        sig_C = torch.sqrt(cov_tot[..., 0, 0].clamp_min(eps_sig * eps_sig))
        z_C = (diff[..., 0] / sig_C).abs()
        chi2 = float(z_vec.square().sum().item())
        dof = int(z_vec.numel())

    return loss, dict(
        n_cells=int(c1.shape[0]),
        chi2=chi2,
        dof=dof,
        chi2_per_dof=chi2 / max(dof, 1),
        max_z_C=float(z_C.max().item()) if z_C.numel() else 0.0,
        profile_scale=scale_used,
    )


def lfu_rate_penalty(
    log_sigma_numu: torch.Tensor,
    log_sigma_nue: torch.Tensor,
    e_grid: torch.Tensor,
    *,
    e_min_compare: float = 0.5,
    slack_coeff: float = 0.15,
    slack_floor: float = 0.01,
    m_mu: float = M_MU_GEV,
    huber_delta: float = 3.0,
    reduction: str = "mean",
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Zero-sampling total-rate LFU consistency penalty between `log sigma_tot(E)` of `nu_mu` and `nu_e`.

    Applies kinematic threshold slack `sigma_lfu(E) = slack_coeff * (m_mu / E)^2 + slack_floor`
    for `E >= e_min_compare`, keeping high-E rates tightly consistent while allowing exact muon
    phase-space suppression near threshold.
    """
    l1 = log_sigma_numu.to(torch.float64)
    l2 = log_sigma_nue.to(device=l1.device, dtype=torch.float64)
    eg = torch.as_tensor(e_grid, dtype=torch.float64, device=l1.device).reshape(-1)
    mask = eg >= float(e_min_compare)
    if not bool(mask.any()):
        zero = torch.zeros((), dtype=torch.float64, device=l1.device)
        return zero, dict(n_grid=0, rms_log_diff=0.0, max_abs_z=0.0)

    e_sel = eg[mask]
    sig = float(slack_coeff) * (float(m_mu) / e_sel).square() + float(slack_floor)
    diff = l1[..., mask] - l2[..., mask]
    z = diff / sig
    pen = _huber_sym(z, delta=huber_delta)

    red = str(reduction).strip().lower()
    if red == "mean":
        loss = pen.mean()
    elif red == "sum":
        loss = pen.sum()
    elif red == "none":
        loss = pen
    else:
        raise ValueError(f"Unsupported reduction={reduction!r}")

    with torch.no_grad():
        rms_diff = float(diff.square().mean().sqrt().item())
        max_z = float(z.abs().max().item())
    return loss, dict(n_grid=int(mask.sum().item()), rms_log_diff=rms_diff, max_abs_z=max_z)


def charge_symmetry_cba_penalty(
    cba_nu: torch.Tensor,
    cov_nu: torch.Tensor,
    cba_nubar: torch.Tensor,
    cov_nubar: torch.Tensor,
    q_mag: torch.Tensor,
    omega: torch.Tensor,
    *,
    m_l: float = M_MU_GEV,
    isospin_asym: float = 0.0,
    slack_floor: float = 0.0,
    anchor_c_scale: torch.Tensor | None = None,
    detach_slack: bool = True,
    profile_scale: bool = False,
    profile_bounds: tuple[float, float] = (1.0 / 3.0, 3.0),
    huber_delta: float = 3.0,
    reduction: str = "mean",
    eps_sig: float = 1e-12,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Exact finite-`m_l` charge-symmetry / V-A helicity-swap penalty between `nu` and `nubar`.

    For an isoscalar target (`isospin_asym = |N - Z| / A == 0`, e.g. C12, O16) and ANY PSD
    hadronic tensor `W_{mu nu}` (even at finite `m_l = m_mu` with arbitrary `W_4, W_5`!):
      1. `r_1 = C^(nu) - C^(nubar) == 0`
      2. `r_2 = (A^(nu) - A^(nubar)) + alpha * (B^(nu) - B^(nubar)) == 0`,
         where `alpha = omega * (Q^2 + m_l^2) / (2 * Q^2)`
      3. V-A interference bound: `|B^(nu) - B^(nubar)| <= 2 * |q| * (C^(nu) + C^(nubar)) / 2`

    For non-isoscalar targets (e.g. Ar40 with `isospin_asym = |22 - 18| / 40 = 0.10`), proportional
    slack `(isospin_asym + slack_floor)` relaxes the exact equalities cleanly.
    """
    if cba_nu.numel() == 0 or cba_nubar.numel() == 0:
        zero = torch.zeros((), dtype=torch.float64, device=cba_nu.device)
        return zero, dict(n_cells=0, chi2_eq_per_dof=0.0, n_bound_viol=0)

    c1 = cba_nu.to(torch.float64)
    c2 = cba_nubar.to(device=c1.device, dtype=torch.float64)
    v1 = cov_nu.detach().to(device=c1.device, dtype=torch.float64)
    v2 = cov_nubar.detach().to(device=c1.device, dtype=torch.float64)
    scale_used = 1.0
    if profile_scale:
        with torch.no_grad():
            wt_c = 1.0 / (v1[..., 0, 0] + v2[..., 0, 0]).clamp_min(eps_sig * eps_sig)
            num_s = (wt_c * c1[..., 0] * c2[..., 0]).sum()
            den_s = (wt_c * c2[..., 0].square()).sum().clamp_min(eps_sig * eps_sig)
            lo_b, hi_b = float(profile_bounds[0]), float(profile_bounds[1])
            scale_used = float(torch.clamp(num_s / den_s, lo_b, hi_b).item())
        c2 = c2 * scale_used
        v2 = v2 * (scale_used * scale_used)
    q = torch.as_tensor(q_mag, dtype=torch.float64, device=c1.device).reshape(-1)
    w = torch.as_tensor(omega, dtype=torch.float64, device=c1.device).reshape(-1)
    m2 = float(m_l) ** 2
    Q2 = (q * q - w * w).clamp_min(1e-12)
    alpha = w * (Q2 + m2) / (2.0 * Q2)

    diff = c1 - c2  # [C, 3]
    cov_diff = v1 + v2  # [C, 3, 3]
    if anchor_c_scale is not None:
        c_scale = torch.as_tensor(anchor_c_scale, dtype=torch.float64, device=c1.device).detach().abs().clamp_min(1e-12)
    elif detach_slack:
        c_scale = (0.5 * (c1[..., 0].detach().abs() + c2[..., 0].detach().abs())).clamp_min(1e-12)
    else:
        c_scale = (0.5 * (c1[..., 0].abs() + c2[..., 0].abs())).clamp_min(1e-12)
    asym = abs(float(isospin_asym)) + max(float(slack_floor), 0.0)

    # Linear map L [C, 2, 3] for the two exact equalities (r_1, r_2)
    zeros = torch.zeros_like(q)
    ones = torch.ones_like(q)
    L = torch.stack(
        [
            torch.stack([ones, zeros, zeros], dim=-1),
            torch.stack([zeros, alpha, ones], dim=-1),
        ],
        dim=-2,
    )  # [C, 2, 3]
    r_eq = torch.einsum("...ij,...j->...i", L, diff)  # [C, 2]
    cov_eq = torch.einsum("...ij,...jk,...lk->...il", L, cov_diff, L)  # [C, 2, 2]
    if asym > 0.0:
        sl1 = (asym * c_scale).square()
        sl2 = (asym * q * q * c_scale).square()
        cov_eq = cov_eq + torch.diag_embed(torch.stack([sl1, sl2], dim=-1))
    cov_eq = 0.5 * (cov_eq + cov_eq.transpose(-1, -2))
    ev, U = torch.linalg.eigh(cov_eq)
    inv_half = (U * ev.clamp_min(eps_sig * eps_sig).rsqrt().unsqueeze(-2)) @ U.transpose(-1, -2)
    z_eq = torch.einsum("...ij,...j->...i", inv_half, r_eq)  # [C, 2]

    # One-sided V-A interference bound: |dB| <= 2|q| C_avg (with asym margin)
    C_avg = 0.5 * (c1[..., 0] + c2[..., 0])
    dB = diff[..., 1]
    margin_fac = 2.0 * q * (1.0 + asym)
    # Two linear one-sided inequalities:
    #   g_+ = +dB - margin_fac * C_avg <= 0
    #   g_- = -dB - margin_fac * C_avg <= 0
    g_plus = dB - margin_fac * C_avg
    g_minus = -dB - margin_fac * C_avg
    # Exact variance of (+/- dB - margin_fac * C_avg) under independent (v1, v2):
    #   +/- (B1 - B2) - 0.5*m*(C1 + C2) = (-0.5m, +/-1, 0).c1 + (-0.5m, -/+1, 0).c2
    hm = -0.5 * margin_fac
    a1_p = torch.stack([hm, ones, zeros], dim=-1)
    a2_p = torch.stack([hm, -ones, zeros], dim=-1)
    var_p = (
        torch.einsum("...i,...ij,...j->...", a1_p, v1, a1_p)
        + torch.einsum("...i,...ij,...j->...", a2_p, v2, a2_p)
    ).clamp_min(eps_sig * eps_sig)
    a1_m = torch.stack([hm, -ones, zeros], dim=-1)
    a2_m = torch.stack([hm, ones, zeros], dim=-1)
    var_m = (
        torch.einsum("...i,...ij,...j->...", a1_m, v1, a1_m)
        + torch.einsum("...i,...ij,...j->...", a2_m, v2, a2_m)
    ).clamp_min(eps_sig * eps_sig)

    z_bp = g_plus / torch.sqrt(var_p)
    z_bm = g_minus / torch.sqrt(var_m)

    per_cell = _huber_sym(z_eq, delta=huber_delta).sum(dim=-1) + _huber_hinge(z_bp, delta=huber_delta) + _huber_hinge(
        z_bm, delta=huber_delta
    )

    red = str(reduction).strip().lower()
    if red == "mean":
        loss = per_cell.mean()
    elif red == "sum":
        loss = per_cell.sum()
    elif red == "none":
        loss = per_cell
    else:
        raise ValueError(f"Unsupported reduction={reduction!r}")

    with torch.no_grad():
        chi2_eq = float(z_eq.square().sum().item())
        dof_eq = int(z_eq.numel())
        n_bviol = int(((z_bp > 2.0) | (z_bm > 2.0)).sum().item())

    return loss, dict(
        n_cells=int(c1.shape[0]),
        chi2_eq=chi2_eq,
        dof_eq=dof_eq,
        chi2_eq_per_dof=chi2_eq / max(dof_eq, 1),
        n_bound_viol=n_bviol,
        max_z_eq=float(z_eq.abs().max().item()) if z_eq.numel() else 0.0,
        profile_scale=scale_used,
    )


def charge_symmetry_rate_penalty(
    log_sigma_nu: torch.Tensor,
    log_sigma_nubar: torch.Tensor,
    e_grid: torch.Tensor,
    *,
    e_min_ratio: float = 1.0,
    ratio_lo: float = 1.0 / 3.0,
    ratio_hi: float = 3.0,
    isospin_asym: float = 0.0,
    margin_log: float = 0.05,
    huber_delta: float = 3.0,
    reduction: str = "mean",
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Zero-sampling total-rate hinge enforcing `ratio_lo <= sigma_nubar / sigma_nu <= ratio_hi`.

    On an isoscalar target in the DIS/partonic scaling regime, `1/3 <= sigma_nubar / sigma_nu <= 3`
    (pure valence quarks give ~1/3, sea-dominated gives ~1, pure antiquarks would give 3).
    `isospin_asym = |N - Z| / A` widens the log bounds smoothly for neutron-rich nuclei like Ar40.
    """
    l_nu = log_sigma_nu.to(torch.float64)
    l_nb = log_sigma_nubar.to(device=l_nu.device, dtype=torch.float64)
    eg = torch.as_tensor(e_grid, dtype=torch.float64, device=l_nu.device).reshape(-1)
    mask = eg >= float(e_min_ratio)
    if not bool(mask.any()):
        zero = torch.zeros((), dtype=torch.float64, device=l_nu.device)
        return zero, dict(n_grid=0, min_ratio=float("nan"), max_ratio=float("nan"), frac_viol=0.0)

    log_r = l_nb[..., mask] - l_nu[..., mask]
    pad = float(margin_log) + 2.0 * abs(float(isospin_asym))
    lo_log = math.log(float(ratio_lo)) - pad
    hi_log = math.log(float(ratio_hi)) + pad
    scale = max(float(margin_log), 0.05)

    v_lo = _huber_hinge((lo_log - log_r) / scale, delta=huber_delta)
    v_hi = _huber_hinge((log_r - hi_log) / scale, delta=huber_delta)
    pen = v_lo + v_hi

    red = str(reduction).strip().lower()
    if red == "mean":
        loss = pen.mean()
    elif red == "sum":
        loss = pen.sum()
    elif red == "none":
        loss = pen
    else:
        raise ValueError(f"Unsupported reduction={reduction!r}")

    with torch.no_grad():
        ratios = torch.exp(log_r)
        frac_viol = float(((log_r < lo_log) | (log_r > hi_log)).double().mean().item())
    return loss, dict(
        n_grid=int(mask.sum().item()),
        min_ratio=float(ratios.min().item()),
        max_ratio=float(ratios.max().item()),
        frac_viol=frac_viol,
    )


def q_frame_azimuth(
    E: torch.Tensor,
    lep_p4: torch.Tensor,
    had_p4: torch.Tensor,
    had_mask: torch.Tensor | None = None,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact `q`-frame azimuthal `(cos phi, sin phi, p_perp / |p|)` for hadronic 4-vectors.

    Frame conventions (matching `bornrule96/kinematics.py:frame_q` & `az96.py`):
      - Beam along `+z`: `k = (E, 0, 0, E)`, `q = k - lep_p4`.
      - `z_q = q_3 / |q_3|`
      - `x_q = normalize(z_beam - (z_beam . z_q) z_q)` (in the lepton scattering plane)
      - `y_q = z_q x x_q`

    Inputs:
      - `E`: `[N]`
      - `lep_p4`: `[N, 4]` with `(E, px, py, pz)`
      - `had_p4`: `[N, M, 4]`
      - `had_mask`: optional `[N, M]` bool mask
    Returns `(cos_phi [N, M], sin_phi [N, M], sin_theta_q [N, M])` (all zero where masked/degenerate).
    """
    E64 = torch.as_tensor(E, dtype=torch.float64).reshape(-1)
    lep64 = torch.as_tensor(lep_p4, dtype=torch.float64, device=E64.device)
    had64 = torch.as_tensor(had_p4, dtype=torch.float64, device=E64.device)
    if had64.ndim == 2:
        had64 = had64.unsqueeze(1)
    N, M, _ = had64.shape
    mask = (
        torch.ones((N, M), dtype=torch.bool, device=E64.device)
        if had_mask is None
        else torch.as_tensor(had_mask, dtype=torch.bool, device=E64.device).reshape(N, M)
    )

    k3 = torch.zeros((N, 3), dtype=torch.float64, device=E64.device)
    k3[:, 2] = E64
    q3 = k3 - lep64[:, 1:]
    q_norm = torch.linalg.norm(q3, dim=-1, keepdim=True)
    zq = q3 / q_norm.clamp_min(eps)

    zb = torch.zeros_like(zq)
    zb[:, 2] = 1.0
    xq_raw = zb - (zb * zq).sum(dim=-1, keepdim=True) * zq
    xq_norm = torch.linalg.norm(xq_raw, dim=-1, keepdim=True)
    valid_plane = (q_norm.squeeze(-1) > eps) & (xq_norm.squeeze(-1) > eps)
    xq = xq_raw / xq_norm.clamp_min(eps)
    yq = torch.linalg.cross(zq, xq, dim=-1)

    p3 = had64[..., 1:]  # [N, M, 3]
    px_q = (p3 * xq[:, None, :]).sum(dim=-1)
    py_q = (p3 * yq[:, None, :]).sum(dim=-1)
    p_perp = torch.sqrt((px_q * px_q + py_q * py_q).clamp_min(0.0))
    p_abs = torch.linalg.norm(p3, dim=-1)

    ok = mask & valid_plane[:, None] & (p_perp > eps) & (p_abs > eps)
    cos_phi = torch.where(ok, px_q / p_perp.clamp_min(eps), torch.zeros_like(px_q))
    sin_phi = torch.where(ok, py_q / p_perp.clamp_min(eps), torch.zeros_like(py_q))
    sin_th = torch.where(ok, p_perp / p_abs.clamp_min(eps), torch.zeros_like(p_perp))
    return cos_phi, sin_phi, sin_th


def azimuthal_harmonic_penalty(
    E: torch.Tensor,
    lep_p4: torch.Tensor,
    had_p4: torch.Tensor,
    had_mask: torch.Tensor | None = None,
    *,
    event_weights: torch.Tensor | None = None,
    orders: Sequence[int] = (3, 4),
    q_mag: torch.Tensor | None = None,
    omega: torch.Tensor | None = None,
    dq: float = 0.2,
    dw: float = 0.15,
    n_min: int = 200,
    use_pperp_weight: bool = True,
    huber_delta: float = 3.0,
    reduction: str = "mean",
    eps: float = 1e-12,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Soft one-boson azimuthal selection-rule penalty suppressing unphysical `n >= 3` harmonics.

    Computes per-event smooth harmonic sums `h_{n,c} = sum_m (p_perp/|p|)^n cos(n phi_m)` and
    `h_{n,s} = sum_m (p_perp/|p|)^n sin(n phi_m)` (or unweighted if `use_pperp_weight=False`),
    aggregates weighted means inside `(q_mag, omega)` cells with `>= n_min` events, normalizes by
    fixed unweighted anchor standard errors, and returns a smooth Huberized penalty + diagnostics.
    """
    E64 = torch.as_tensor(E, dtype=torch.float64).reshape(-1)
    dev = E64.device
    N = int(E64.numel())
    cos1, sin1, sin_th = q_frame_azimuth(E64, lep_p4, had_p4, had_mask, eps=eps)
    phi = torch.atan2(sin1, cos1)
    active_h = sin_th > 0.0

    # Derive q_mag, omega if not provided
    if q_mag is None or omega is None:
        lep64 = torch.as_tensor(lep_p4, dtype=torch.float64, device=dev)
        k4 = torch.zeros((N, 4), dtype=torch.float64, device=dev)
        k4[:, 0] = E64
        k4[:, 3] = E64
        q4 = k4 - lep64
        q_t = torch.linalg.norm(q4[:, 1:], dim=-1) if q_mag is None else torch.as_tensor(q_mag, dtype=torch.float64, device=dev)
        w_t = q4[:, 0] if omega is None else torch.as_tensor(omega, dtype=torch.float64, device=dev)
    else:
        q_t = torch.as_tensor(q_mag, dtype=torch.float64, device=dev).reshape(-1)
        w_t = torch.as_tensor(omega, dtype=torch.float64, device=dev).reshape(-1)

    w_ev = torch.ones((N,), dtype=torch.float64, device=dev) if event_weights is None else event_weights.to(device=dev, dtype=torch.float64)

    # Cell grouping in (q, omega)
    nq = 20
    nw = 20
    iq = (q_t / float(dq)).floor().long().clamp(0, nq - 1)
    iw = (w_t.clamp_min(0.0) / float(dw)).floor().long().clamp(0, nw - 1)
    cid = iq * nw + iw
    n_tot_cells = nq * nw
    cnt = torch.bincount(cid, minlength=n_tot_cells)
    active_cells = cnt >= int(n_min)
    if not bool(active_cells.any()):
        # Fall back to global single-cell check if sample is small (e.g. minibatch)
        cid = torch.zeros((N,), dtype=torch.long, device=dev)
        n_tot_cells = 1
        cnt = torch.tensor([N], dtype=torch.long, device=dev)
        active_cells = cnt >= 2
        if not bool(active_cells.any()):
            zero = torch.zeros((), dtype=torch.float64, device=dev)
            return zero, dict(n_cells=0, per_order={})

    act_idx = torch.nonzero(active_cells, as_tuple=False).reshape(-1)
    # Denominator of weighted cell means (differentiable in w_ev)
    w_cell = torch.zeros((n_tot_cells,), dtype=torch.float64, device=dev).index_add(0, cid, w_ev)
    w_cell_act = w_cell[act_idx].clamp_min(eps)
    cnt_act = cnt[act_idx].double()

    z_list: list[torch.Tensor] = []
    per_order: dict[str, dict[str, float]] = {}
    for n in orders:
        nf = float(n)
        amp = (sin_th ** n) if use_pperp_weight else torch.ones_like(sin_th)
        amp = torch.where(active_h, amp, torch.zeros_like(amp))
        hc = (amp * torch.cos(nf * phi)).sum(dim=-1)  # [N]
        hs = (amp * torch.sin(nf * phi)).sum(dim=-1)  # [N]
        for label, h_val in ((f"cos{n}", hc), (f"sin{n}", hs)):
            # Fixed unweighted anchor SE per cell (no denominator gaming!)
            with torch.no_grad():
                s1 = torch.zeros((n_tot_cells,), dtype=torch.float64, device=dev).index_add_(0, cid, h_val)
                s2 = torch.zeros((n_tot_cells,), dtype=torch.float64, device=dev).index_add_(0, cid, h_val.square())
                m0 = s1[act_idx] / cnt_act
                var0 = (s2[act_idx] / cnt_act - m0.square()).clamp_min(eps * eps) / (cnt_act - 1.0).clamp_min(1.0)
                se0 = torch.sqrt(var0).clamp_min(eps)
            num_w = torch.zeros((n_tot_cells,), dtype=torch.float64, device=dev).index_add(0, cid, w_ev * h_val)
            mean_w = num_w[act_idx] / w_cell_act
            z = mean_w / se0
            z_list.append(z)
            with torch.no_grad():
                chi2_n = float(z.square().sum().item())
                dof_n = int(z.numel())
                per_order[label] = dict(
                    chi2=chi2_n,
                    dof=dof_n,
                    excess_sd=(chi2_n - dof_n) / math.sqrt(max(2.0 * dof_n, 1.0)),
                    rms_mean=float(mean_w.square().mean().sqrt().item()),
                )

    z_all = torch.cat(z_list, dim=0)
    pen = _huber_sym(z_all, delta=huber_delta)
    red = str(reduction).strip().lower()
    if red == "mean":
        loss = pen.mean()
    elif red == "sum":
        loss = pen.sum()
    elif red == "none":
        loss = pen
    else:
        raise ValueError(f"Unsupported reduction={reduction!r}")

    return loss, dict(n_cells=int(act_idx.numel()), per_order=per_order)
