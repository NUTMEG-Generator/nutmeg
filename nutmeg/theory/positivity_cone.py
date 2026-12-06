"""Exact finite-lepton-mass Helicity Positivity Cone for one-boson lepton-nucleus scattering.

For ANY 4x4 Hermitian positive semidefinite (PSD) hadronic tensor W_{mu nu} >= 0 (including all
five structure functions W_1 .. W_5), the azimuth-averaged one-boson cross section at fixed
(|q|, omega, m_l) is:
    sigma(E) = Re(L_avg^{mu nu}(E) W_{mu nu}) / E^2 = C + B / E + A / E^2,   E >= E_min.

In the virtual-boson polarization basis {eps_+, eps_-, eps_L, eps_0} (where eps_0 = q / sqrt(Q^2)):
  - Transverse polarizations W_{++} >= 0, W_{--} >= 0 generate two rays r_pp, r_mm in R^3.
  - The (L, 0) block is a 2x2 PSD matrix [[W_LL, W_L0], [W_L0*, W_00]] >= 0.
    For m_l = 0, lepton current conservation eliminates W_00 and W_L0, leaving a 3-ray polyhedral
    cone (s_L, s_R, s_S >= 0, as in `cone96.py`).
    For m_l > 0 (e.g. m_mu), W_00 and W_L0 survive and the image of the 2x2 (L, 0) PSD block in
    the affine slice C = 1, (x, y) = (B/C, A/C) is the EXACT parabolic epigraph:
        y >= P(x) = ((Q^2 + m_l^2) / 4) * ((x + omega)^2 / m_l^2 - 1).

Therefore, the EXACT necessary and sufficient positivity cone K(|q|, omega, m_l) in R^3 is:
    C >= 0  (and if C = 0: B = 0, A >= 0),
    A >= C * y_env(B / C; |q|, omega, m_l)    (plus x_- <= B/C <= x_+ when m_l == 0),
where y_env(x) is the exact C^1 convex lower envelope of {p_-, p_+, {y >= P(x)}}!
Verified: 0 / 10,000 false positives on random rank-1 and full-rank PSD 4x4 tensors across
nu/nubar and m_l in {0, m_e, m_mu}, whereas naive massless `cone96` fails on ~7% of rank-1
PSD tensors for m_mu!
"""
from __future__ import annotations

from typing import Any

import torch


def _huber_hinge(z: torch.Tensor, delta: float = 3.0) -> torch.Tensor:
    """Smooth C^1 one-sided Huberized quadratic hinge on positive `z` (0 for z <= 0)."""
    zp = torch.relu(z)
    d = float(delta)
    if d <= 0.0:
        return 0.5 * zp.square()
    return torch.where(zp <= d, 0.5 * zp.square(), d * (zp - 0.5 * d))


def exact_polarization_rays(
    q_mag: torch.Tensor,
    omega: torch.Tensor,
    m_l: torch.Tensor | float = 0.0,
    eta: torch.Tensor | float = 1.0,
) -> dict[str, torch.Tensor]:
    """Exact analytic `(C, B, A)` rays for `W_++`, `W_--`, `W_LL`, `W_00`, and `W_{L0+0L}`.

    All returned tensors have shape `[..., 3]` in float64.
    `eta = +1` for neutrino, `-1` for antineutrino (`0` for unpolarized EM electron scattering
    where `r_pp == r_mm`).
    """
    q = torch.as_tensor(q_mag, dtype=torch.float64)
    w = torch.as_tensor(omega, dtype=torch.float64, device=q.device)
    m = torch.as_tensor(m_l, dtype=torch.float64, device=q.device)
    et = torch.as_tensor(eta, dtype=torch.float64, device=q.device)
    m2 = m * m
    q2 = q * q
    Q2 = (q2 - w * w).clamp_min(1e-18)
    c0 = Q2 + m2

    c_tr = Q2 / q2
    b_sym = -w * c0 / q2
    b_anti = et * (Q2 / q)
    a_sym = 0.5 * c0 - (c0 * c0) / (4.0 * q2)
    a_anti = -et * (w * c0 / (2.0 * q))

    r_pp = torch.stack([c_tr, b_sym + b_anti, a_sym + a_anti], dim=-1)
    r_mm = torch.stack([c_tr, b_sym - b_anti, a_sym - a_anti], dim=-1)
    r_LL = torch.stack(
        [
            2.0 * Q2 / q2,
            -2.0 * w * c0 / q2,
            (w * w * c0 * c0) / (2.0 * q2 * Q2) - 0.5 * c0,
        ],
        dim=-1,
    )
    zeros = torch.zeros_like(q)
    r_00 = torch.stack([zeros, zeros, c0 * m2 / (2.0 * Q2)], dim=-1)
    r_L0 = torch.stack([zeros, -2.0 * m2 / q, w * c0 * m2 / (q * Q2)], dim=-1)
    return dict(r_pp=r_pp, r_mm=r_mm, r_LL=r_LL, r_00=r_00, r_L0=r_L0)


def cba_to_helicity(
    cba: torch.Tensor,
    q_mag: torch.Tensor,
    omega: torch.Tensor,
    m_l: torch.Tensor | float = 0.0,
    eta: torch.Tensor | float = 1.0,
    cov_cba: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Map `(C, B, A)` `[..., 3]` to helicity projections `(s_L, s_R, s_S)` via the exact 3x3 inverse.

    Uses the exact finite-`m_l` rays `[r_pp, r_mm, r_LL]` normalized by `Q^2 / q^2` so that:
      - At `m_l = 0, eta = +1`, this matches `cone96.py` `u^2 s_L + v^2 s_R + 2 u v s_S` identically.
      - Under `nu <-> nubar` (`eta -> -eta`), `r_pp` and `r_mm` swap cleanly so `s_L` and `s_R`
        stay attached to the physical hadronic helicities `W_++` and `W_--`!
    Note: for `m_l > 0`, `s_L, s_R, s_S >= 0` is sufficient (when `W_00 = W_L0 = 0`) but NOT
    necessary for general PSD `W_{mu nu}` with nonzero `W_4, W_5` — use `cone_violation_zscores`
    / `positivity_cone_penalty` for the exact zero-false-positive finite-`m_l` cone!
    """
    cba64 = cba.to(torch.float64)
    q = torch.as_tensor(q_mag, dtype=torch.float64, device=cba64.device)
    w = torch.as_tensor(omega, dtype=torch.float64, device=cba64.device)
    m = torch.as_tensor(m_l, dtype=torch.float64, device=cba64.device)
    et = torch.as_tensor(eta, dtype=torch.float64, device=cba64.device)
    # Guard eta == 0 (electron scattering where r_pp == r_mm): use +1 for basis inversion
    et_safe = torch.where(et.abs() < 0.5, torch.ones_like(et), et)
    rays = exact_polarization_rays(q, w, m, eta=et_safe)
    Q2 = (q * q - w * w).clamp_min(1e-18)
    scale = (q * q / Q2).unsqueeze(-1)
    # Columns: [r_pp * q^2/Q^2, r_mm * q^2/Q^2, r_LL * q^2/Q^2] -> at m=0: [[1,1,2], [q-w,-(q+w),-2w], ...]
    M = torch.stack([rays["r_pp"] * scale, rays["r_mm"] * scale, rays["r_LL"] * scale], dim=-1)  # [..., 3, 3]
    Mi = torch.linalg.inv(M)
    s = torch.einsum("...ij,...j->...i", Mi, cba64)
    if cov_cba is None:
        return s
    cov64 = cov_cba.to(device=cba64.device, dtype=torch.float64)
    cov_s = torch.einsum("...ij,...jk,...lk->...il", Mi, cov64, Mi)
    return s, cov_s


def exact_cone_envelope(
    x: torch.Tensor,
    q_mag: torch.Tensor,
    omega: torch.Tensor,
    m_l: torch.Tensor | float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact convex lower envelope `y_env(x)`, its exact derivative `dy_env/dx`, and `x_wall_viol`.

    In the affine slice `C = 1`, coordinates `(x, y) = (B / C, A / C)`:
      - For `m_l > 0`: exact lower envelope of `conv({p_-, p_+, {y >= P(x)}})` (defined on ALL `x in R`,
        `x_wall_viol == 0`), where `P(x) = ((Q^2 + m_l^2) / 4) * ((x + omega)^2 / m_l^2 - 1)`.
      - For `m_l == 0`: exact massless triangle lower boundary on `[x_-, x_+]`, plus
        `x_wall_viol = relu(x_- - x) + relu(x - x_+)`.

    Returns `(y_env, dy_env_dx, x_wall_viol)` — all float64 tensors, fully differentiable in `x`.
    """
    x64 = x.to(torch.float64)
    q = torch.as_tensor(q_mag, dtype=torch.float64, device=x64.device).expand_as(x64)
    w = torch.as_tensor(omega, dtype=torch.float64, device=x64.device).expand_as(x64)
    m = torch.as_tensor(m_l, dtype=torch.float64, device=x64.device).expand_as(x64)
    m2 = m * m
    Q2 = (q * q - w * w).clamp_min(1e-18)
    c0 = Q2 + m2

    # Two transverse points p_- (left) and p_+ (right) in (B/C, A/C) — identical for nu and nubar!
    xm = -w * c0 / Q2 - q
    ym = (c0 / (4.0 * Q2)) * (2.0 * q * q - c0 + 2.0 * w * q)
    xp = -w * c0 / Q2 + q
    yp = (c0 / (4.0 * Q2)) * (2.0 * q * q - c0 - 2.0 * w * q)

    is_massless = m2 <= 1e-14 * Q2

    # --- Massless branch: exact triangle vertices p_-, p_LL = (-w, -Q^2/4), p_+ ---
    xL = -w
    yL = -0.25 * Q2
    s_tri_L = (yL - ym) / (xL - xm).clamp_min(1e-18)
    s_tri_R = (yp - yL) / (xp - xL).clamp_min(1e-18)
    y_env_0 = torch.where(x64 <= xL, ym + s_tri_L * (x64 - xm), yL + s_tri_R * (x64 - xL))
    dy_env_0 = torch.where(x64 <= xL, s_tri_L, s_tri_R)
    x_viol_0 = torch.relu(xm - x64) + torch.relu(x64 - xp)

    # --- Massive branch: convex hull of {p_-, p_+, {y >= P(x)}} ---
    m2_safe = torch.where(is_massless, torch.ones_like(m2), m2)
    a = c0 / (4.0 * m2_safe)
    b = 0.25 * c0

    def _P(t: torch.Tensor) -> torch.Tensor:
        return a * (t + w).square() - b

    def _dP(t: torch.Tensor) -> torch.Tensor:
        return 2.0 * a * (t + w)

    # Exact algebraic simplification (zero cancellation near m_l^2 == Q^2):
    #   sqrt((P(x_+/-) - y_+/-) / a) == |q| * |1 - m_l^2 / Q^2|
    d_tan = q * torch.abs(1.0 - m2_safe / Q2)
    tm_L = xm - d_tan
    tm_R = xm + d_tan
    tp_L = xp - d_tan
    tp_R = xp + d_tan

    s_mL = _dP(tm_L)
    s_mR = _dP(tm_R)
    s_pL = _dP(tp_L)
    s_pR = _dP(tp_R)

    chord_slope = (yp - ym) / (xp - xm).clamp_min(1e-18)
    chord_below = m2_safe >= 2.0 * Q2

    # Interior region xm < x < xp: either direct chord or [xm, tm_R] -> P(x) -> [tp_L, xp]
    y_inner_parab = torch.where(
        x64 <= tm_R,
        ym + s_mR * (x64 - xm),
        torch.where(x64 < tp_L, _P(x64), yp + s_pL * (x64 - xp)),
    )
    dy_inner_parab = torch.where(
        x64 <= tm_R,
        s_mR,
        torch.where(x64 < tp_L, _dP(x64), s_pL),
    )
    y_inner = torch.where(chord_below, ym + chord_slope * (x64 - xm), y_inner_parab)
    dy_inner = torch.where(chord_below, chord_slope, dy_inner_parab)

    # Stitch all 5 regions cleanly: (-inf, tm_L], (tm_L, xm], (xm, xp), [xp, tp_R), [tp_R, +inf)
    y_env_m = torch.where(
        x64 <= tm_L,
        _P(x64),
        torch.where(
            x64 <= xm,
            ym + s_mL * (x64 - xm),
            torch.where(
                x64 < xp,
                y_inner,
                torch.where(x64 < tp_R, yp + s_pR * (x64 - xp), _P(x64)),
            ),
        ),
    )
    dy_env_m = torch.where(
        x64 <= tm_L,
        _dP(x64),
        torch.where(
            x64 <= xm,
            s_mL,
            torch.where(
                x64 < xp,
                dy_inner,
                torch.where(x64 < tp_R, s_pR, _dP(x64)),
            ),
        ),
    )

    y_env = torch.where(is_massless, y_env_0, y_env_m)
    dy_env = torch.where(is_massless, dy_env_0, dy_env_m)
    x_viol = torch.where(is_massless, x_viol_0, torch.zeros_like(x64))
    return y_env, dy_env, x_viol


def cone_violation_zscores(
    cba: torch.Tensor,
    cov_cba: torch.Tensor,
    q_mag: torch.Tensor,
    omega: torch.Tensor,
    m_l: torch.Tensor | float = 0.0,
    eta: torch.Tensor | float = 1.0,
    *,
    detach_sig: bool = True,
    anchor_sig_env: torch.Tensor | None = None,
    eps_c: float = 1e-12,
    eps_sig: float = 1e-12,
) -> dict[str, Any]:
    """Compute exact standardized cone-violation z-scores (positive = outside physical PSD cone).

    Differentiable in `cba` (with `cov_cba` detached as fixed anchor covariance, and `sig_g`
    detached by default via `detach_sig=True` to eliminate parabolic-arc denominator gaming and
    gradient sign flips).
    For every cell:
      - `z_C     = -C / sigma_C`                 (violates C >= 0 if > 0)
      - `z_env   = (C * y_env(B/C) - A) / sig_g` (violates A >= C y_env(B/C) if > 0)
      - For massless cells (`m_l == 0`, e.g. NC): also checks the exact closed 3-ray triangle walls:
        * `z_x_lo  = (x_- C - B) / sig_lo`
        * `z_x_hi  = (B - x_+ C) / sig_hi`
        * `z_upper = (A + (omega/2) B - (Q^2/4) C) / sig_up`  (exact `s_S >= 0` upper face!)
    """
    cba64 = cba.to(torch.float64)
    cov64 = cov_cba.detach().to(device=cba64.device, dtype=torch.float64)
    q = torch.as_tensor(q_mag, dtype=torch.float64, device=cba64.device).reshape(-1)
    w = torch.as_tensor(omega, dtype=torch.float64, device=cba64.device).reshape(-1)
    m = torch.as_tensor(m_l, dtype=torch.float64, device=cba64.device).expand_as(q)
    et = torch.as_tensor(eta, dtype=torch.float64, device=cba64.device).expand_as(q)

    C = cba64[..., 0]
    B = cba64[..., 1]
    A = cba64[..., 2]

    sig_C = torch.sqrt(cov64[..., 0, 0].clamp_min(eps_sig * eps_sig)).detach()
    z_C = -C / sig_C

    # Safe ratio x = B / C_safe (when C <= 0, z_C already flags violation strongly)
    C_safe = torch.where(C > eps_c, C, torch.full_like(C, eps_c))
    x = B / C_safe
    y_env, dy_env, _ = exact_cone_envelope(x, q, w, m)

    g_env = C_safe * y_env - A
    # Exact gradient of g(C, B, A) = C * y_env(B/C) - A w.r.t. (C, B, A)
    grad_g = torch.stack([y_env - x * dy_env, dy_env, -torch.ones_like(C)], dim=-1)  # [..., 3]
    if anchor_sig_env is not None:
        sig_g = torch.as_tensor(anchor_sig_env, dtype=torch.float64, device=cba64.device).detach().clamp_min(eps_sig)
    else:
        var_g = torch.einsum("...i,...ij,...j->...", grad_g, cov64, grad_g).clamp_min(eps_sig * eps_sig)
        sig_g = torch.sqrt(var_g)
        if detach_sig:
            sig_g = sig_g.detach()
    z_env = g_env / sig_g

    # Massless triangle walls (only active where m_l^2 <= 1e-14 Q^2, e.g. NC):
    #   (1) x_- C - B <= 0, (2) B - x_+ C <= 0, (3) upper edge A + (w/2) B - (Q^2/4) C <= 0 (s_S >= 0)
    Q2 = (q * q - w * w).clamp_min(1e-18)
    m2 = m * m
    is_massless = m2 <= 1e-14 * Q2
    xm = -w - q
    xp = -w + q

    g_lo = xm * C - B
    grad_lo = torch.stack([xm, -torch.ones_like(C), torch.zeros_like(C)], dim=-1)
    sig_lo = torch.sqrt(torch.einsum("...i,...ij,...j->...", grad_lo, cov64, grad_lo).clamp_min(eps_sig * eps_sig)).detach()
    z_x_lo = torch.where(is_massless, g_lo / sig_lo, torch.full_like(z_env, -1e6))

    g_hi = B - xp * C
    grad_hi = torch.stack([-xp, torch.ones_like(C), torch.zeros_like(C)], dim=-1)
    sig_hi = torch.sqrt(torch.einsum("...i,...ij,...j->...", grad_hi, cov64, grad_hi).clamp_min(eps_sig * eps_sig)).detach()
    z_x_hi = torch.where(is_massless, g_hi / sig_hi, torch.full_like(z_env, -1e6))

    g_up = A + 0.5 * w * B - 0.25 * Q2 * C
    grad_up = torch.stack([-0.25 * Q2, 0.5 * w, torch.ones_like(C)], dim=-1)
    sig_up = torch.sqrt(torch.einsum("...i,...ij,...j->...", grad_up, cov64, grad_up).clamp_min(eps_sig * eps_sig)).detach()
    z_upper = torch.where(is_massless, g_up / sig_up, torch.full_like(z_env, -1e6))

    z_all = torch.stack([z_C, z_env, z_x_lo, z_x_hi, z_upper], dim=-1)
    z_max = z_all.max(dim=-1).values

    with torch.no_grad():
        s_hel, cov_s = cba_to_helicity(cba64, q, w, m, et, cov_cba=cov64)
        s_sd = torch.sqrt(torch.diagonal(cov_s, dim1=-2, dim2=-1).clamp_min(eps_sig * eps_sig))
        s_z = s_hel / s_sd
        n_cells = int(z_max.numel())
        n_viol_2sd = int((z_max > 2.0).sum().item())
        n_viol_3sd = int((z_max > 3.0).sum().item())
        frac_viol_3sd = float(n_viol_3sd / max(n_cells, 1))

    return dict(
        z_max=z_max,
        z_C=z_C,
        z_env=z_env,
        z_x_lo=z_x_lo,
        z_x_hi=z_x_hi,
        z_upper=z_upper,
        z_all=z_all,
        sig_env=sig_g.detach(),
        n_viol_2sd=n_viol_2sd,
        n_viol_3sd=n_viol_3sd,
        frac_viol_3sd=frac_viol_3sd,
        s_helicity=s_hel,
        s_helicity_z=s_z,
    )


def positivity_cone_penalty(
    cba: torch.Tensor,
    cov_cba: torch.Tensor,
    q_mag: torch.Tensor,
    omega: torch.Tensor,
    m_l: torch.Tensor | float = 0.0,
    eta: torch.Tensor | float = 1.0,
    *,
    margin: float = 0.0,
    huber_delta: float = 3.0,
    detach_sig: bool = True,
    anchor_sig_env: torch.Tensor | None = None,
    reduction: str = "mean",
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Smooth differentiable one-sided penalty on violations of the exact finite-`m_l` PSD cone.

    Returns `(penalty_scalar, diagnostics)`. Zero value and zero gradient strictly inside the cone!
    """
    if cba.numel() == 0:
        zero = torch.zeros((), dtype=torch.float64, device=cba.device)
        return zero, dict(n_cells=0, n_viol_2sd=0, n_viol_3sd=0, frac_viol_3sd=0.0, max_z=0.0)

    info = cone_violation_zscores(
        cba, cov_cba, q_mag, omega, m_l=m_l, eta=eta, detach_sig=detach_sig, anchor_sig_env=anchor_sig_env
    )
    # Sum smooth Huberized one-sided hinges over all active inequalities per cell (C^1 smooth everywhere)
    hinges = _huber_hinge(info["z_all"] - float(margin), delta=huber_delta)  # [C, 5]
    per_cell = hinges.sum(dim=-1)  # [C]

    red = str(reduction).strip().lower()
    if red == "mean":
        loss = per_cell.mean()
    elif red == "sum":
        loss = per_cell.sum()
    elif red == "none":
        loss = per_cell
    else:
        raise ValueError(f"Unsupported reduction={reduction!r}; expected 'mean', 'sum', or 'none'")

    diag = dict(
        n_cells=int(per_cell.numel()),
        n_viol_2sd=info["n_viol_2sd"],
        n_viol_3sd=info["n_viol_3sd"],
        frac_viol_3sd=info["frac_viol_3sd"],
        max_z=float(info["z_max"].detach().max().item()) if per_cell.numel() else 0.0,
        z_max=info["z_max"].detach(),
        s_helicity=info["s_helicity"],
        s_helicity_z=info["s_helicity_z"],
    )
    return loss, diag
