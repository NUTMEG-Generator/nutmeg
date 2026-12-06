"""Binning-free 4-point Full-Born Twin Stencil via exact lab-frame Rodrigues kinematics.

Generalizes Test 96 Formulation B (`bornrule96/kinematics.py`) from 2-point Born-lite
(which fails across generators like NEUT DCC / CRPA21) to an EXACT 4-point Full-Born
annihilator that vanishes identically (`< 1e-12`) for ANY one-boson exchange model!

Exact physics:
  For any event `(E, lep_p4, had_p4)` with fixed hadronic configuration `H` in the `q`-frame:
    1. `rotate_event_to_energy(E, lep, had, E')` rotates `q` and ALL hadrons (including remnant)
       about `n = z_beam x q_hat` so the outgoing lepton stays on-shell at new beam energy `E'`.
       Preserves `|q|, omega, Q^2, W`, every hadron 4-momentum relative to `q`, hadronic azimuth `phi`,
       and exact 4-momentum conservation to `< 1e-14`.
    2. `mirror_event_about_q(E, lep, had)` rotates hadrons by `pi` around `q_hat`. Summing the
       event and its mirror cancels the semi-inclusive `k_perp/E, k_perp/E^2` azimuthal interference
       terms so that for EVERY `E >= E_min`:
           sigma_mirror_avg(E; x) = (sigma(E; x) + sigma(E; R_pi x)) / 2 = C(x) + B(x)/E + A(x)/E^2.
    3. For 4 distinct valid energies `E_1 < E_2 < E_3 < E_4`, the unit-norm Lagrange divided-difference
       weights `w_m prop 1 / prod_{j != m} (1/E_m - 1/E_j)` satisfy `sum_{m=1}^4 w_m E_m^{-t} == 0`
       for `t = 0, 1, 2` identically!
    4. Exact phase-space measure conversion:
       - `density_measure="d_q_omega"`: density per `d|q| d omega dPhi_had` -> Jacobian factor `1`.
       - `density_measure="lips"`: Lorentz-invariant density per `(d^3 p_l / E_l) dPhi_had`
         (as scored by `m2_multichan` `K`!) -> since `d^3 p_l / E_l = (|q|/E) d|q| d omega d phi_l`,
         multiplying by `1 / E` converts `lips` density to `d_q_omega` (`|q|` is constant across twins!).
       - `density_measure="lab_p3"`: density per `d^3 p_l dPhi_had` -> multiply by `E_l / E = (E - omega) / E`.
    5. Huber + quantile tail gating (`trim_quantile=0.90`) protects against K91's 10% `rule_perm`
       CM-reordering tail documented in Test 96 `stage2f_tail96`.
"""
from __future__ import annotations

from typing import Any, Sequence

import torch

from .born_basis import DEFAULT_E_LO, MAX_ALLOWED_E_HI, _validate_energy_window


def lab_invariants(
    E: torch.Tensor,
    lep_p4: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(|q|, omega, Q^2, m_l^2)` from beam energy `E [N]` and lab lepton 4-vector `[N, 4]`."""
    E64 = torch.as_tensor(E, dtype=torch.float64).reshape(-1)
    lep64 = torch.as_tensor(lep_p4, dtype=torch.float64, device=E64.device)
    k4 = torch.zeros_like(lep64)
    k4[:, 0] = E64
    k4[:, 3] = E64
    q4 = k4 - lep64
    q_mag = torch.linalg.norm(q4[:, 1:], dim=-1)
    omega = q4[:, 0]
    Q2 = q_mag * q_mag - omega * omega
    m2 = (lep64[:, 0].square() - lep64[:, 1:].square().sum(dim=-1)).clamp_min(0.0)
    return q_mag, omega, Q2, m2


def _rodrigues(axis: torch.Tensor, ang: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Batched Rodrigues rotation matrices `[N, 3, 3]` about unit axes `[N, 3]` by angles `[N]`."""
    norm = torch.linalg.norm(axis, dim=-1, keepdim=True)
    a = axis / norm.clamp_min(eps)
    N = a.shape[0]
    K = torch.zeros((N, 3, 3), dtype=torch.float64, device=a.device)
    K[:, 0, 1] = -a[:, 2]
    K[:, 0, 2] = a[:, 1]
    K[:, 1, 0] = a[:, 2]
    K[:, 1, 2] = -a[:, 0]
    K[:, 2, 0] = -a[:, 1]
    K[:, 2, 1] = a[:, 0]
    s = torch.sin(ang)[:, None, None]
    c = torch.cos(ang)[:, None, None]
    eye = torch.eye(3, dtype=torch.float64, device=a.device).unsqueeze(0).expand(N, 3, 3)
    return eye + s * K + (1.0 - c) * (K @ K)


def _rot4(R: torch.Tensor, p4: torch.Tensor) -> torch.Tensor:
    """Apply spatial rotation `[N, 3, 3]` to 4-vectors `[N, 4]` or `[N, M, 4]`."""
    out = p4.clone()
    if p4.ndim == 2:
        out[:, 1:] = torch.einsum("nij,nj->ni", R, p4[:, 1:])
    else:
        out[..., 1:] = torch.einsum("nij,nmj->nmi", R, p4[..., 1:])
    return out


def rotate_event_to_energy(
    E: torch.Tensor,
    lep_p4: torch.Tensor,
    had_p4: torch.Tensor,
    E_new: torch.Tensor,
    *,
    eps_axis: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact lab-frame twin rotation to beam energy `E_new [N]`.

    Preserves `|q|, omega, Q^2, W`, every hadron momentum in the `q`-frame, hadronic azimuth `phi`,
    and exact 4-momentum conservation (`k' + P_A = lep_new + sum(had_new)`).
    Returns `(lep_new [N, 4], had_new [N, M, 4], valid [N])`.
    """
    E64 = torch.as_tensor(E, dtype=torch.float64).reshape(-1)
    dev = E64.device
    E_new64 = torch.as_tensor(E_new, dtype=torch.float64, device=dev).reshape(-1)
    lep64 = torch.as_tensor(lep_p4, dtype=torch.float64, device=dev)
    had64 = torch.as_tensor(had_p4, dtype=torch.float64, device=dev)
    N = int(E64.numel())

    k4 = torch.zeros_like(lep64)
    k4[:, 0] = E64
    k4[:, 3] = E64
    q4 = k4 - lep64
    qm, w, Q2, m2 = lab_invariants(E64, lep64)

    cos_new = (w + 0.5 * (Q2 + m2) / E_new64.clamp_min(1e-12)) / qm.clamp_min(1e-12)
    qh = q4[:, 1:] / qm.clamp_min(1e-12)[:, None]
    cos_old = qh[:, 2].clamp(-1.0, 1.0)

    zb = torch.zeros((N, 3), dtype=torch.float64, device=dev)
    zb[:, 2] = 1.0
    axis = torch.linalg.cross(zb, qh, dim=-1)
    an = torch.linalg.norm(axis, dim=-1)

    valid = (qm > w) & (cos_new <= 1.0) & (cos_new >= -1.0) & (an > eps_axis) & (E_new64 > w)
    ang = torch.acos(cos_new.clamp(-1.0, 1.0)) - torch.acos(cos_old)
    fallback_axis = torch.zeros_like(axis)
    fallback_axis[:, 0] = 1.0
    safe_axis = torch.where((an > eps_axis)[:, None], axis, fallback_axis)
    R = _rodrigues(safe_axis, torch.where(valid, ang, torch.zeros_like(ang)), eps=eps_axis)

    had2 = _rot4(R, had64)
    q2 = torch.einsum("nij,nj->ni", R, q4[:, 1:])
    lep2 = torch.empty_like(lep64)
    lep2[:, 0] = E_new64 - w
    lep2[:, 1:] = -q2
    lep2[:, 3] = lep2[:, 3] + E_new64

    lep2 = torch.where(valid[:, None], lep2, lep64)
    if had64.ndim == 2:
        had2 = torch.where(valid[:, None], had2, had64)
    else:
        had2 = torch.where(valid[:, None, None], had2, had64)
    return lep2, had2, valid


def mirror_event_about_q(
    E: torch.Tensor,
    lep_p4: torch.Tensor,
    had_p4: torch.Tensor,
    *,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Rotate hadronic 4-vectors by `pi` about `q_hat` (cancels `k_perp/E, k_perp/E^2` terms)."""
    E64 = torch.as_tensor(E, dtype=torch.float64).reshape(-1)
    dev = E64.device
    lep64 = torch.as_tensor(lep_p4, dtype=torch.float64, device=dev)
    had64 = torch.as_tensor(had_p4, dtype=torch.float64, device=dev)
    k4 = torch.zeros_like(lep64)
    k4[:, 0] = E64
    k4[:, 3] = E64
    q3 = (k4 - lep64)[:, 1:]
    R = _rodrigues(q3, torch.full((E64.shape[0],), float(torch.pi), dtype=torch.float64, device=dev), eps=eps)
    return _rot4(R, had64)


def four_point_born_weights(E_stencil: torch.Tensor) -> torch.Tensor:
    """Exact unit-norm 4-point Full-Born annihilator weights `w [..., 4]`.

    For any 4 distinct positive energies `E_1, E_2, E_3, E_4`, let `x_m = 1 / E_m`.
    By Lagrange divided differences:
        w_m proportional to 1 / prod_{j != m} (x_m - x_j)
    satisfies `sum_{m=1}^4 w_m E_m^{-t} == 0` identically for `t = 0, 1, 2` (to `< 1e-14`),
    normalized to `||w||_2 = 1` with `w[..., 3] >= 0` for canonical sign.
    """
    E64 = torch.as_tensor(E_stencil, dtype=torch.float64)
    if E64.shape[-1] != 4:
        raise ValueError(f"four_point_born_weights expects last dim == 4, got shape {tuple(E64.shape)}")
    x = 1.0 / E64.clamp_min(1e-12)
    # Pairwise differences x_m - x_j, setting diagonal to 1.0
    diff = x.unsqueeze(-1) - x.unsqueeze(-2)  # [..., 4, 4]
    eye = torch.eye(4, dtype=torch.bool, device=E64.device)
    diff = torch.where(eye, torch.ones_like(diff), diff)
    denom = diff.prod(dim=-1)  # [..., 4]
    w_raw = 1.0 / torch.where(denom.abs() > 1e-30, denom, torch.full_like(denom, 1e-30))
    norm = torch.linalg.norm(w_raw, dim=-1, keepdim=True).clamp_min(1e-30)
    w = w_raw / norm
    sign = torch.where(w[..., -1:] >= 0.0, torch.ones_like(w[..., -1:]), -torch.ones_like(w[..., -1:]))
    return w * sign


def build_twin_stencil(
    E: torch.Tensor,
    lep_p4: torch.Tensor,
    had_p4: torch.Tensor,
    *,
    factors: Sequence[float] = (0.75, 1.0, 1.35, 1.8),
    e_lo: float = DEFAULT_E_LO,
    e_hi: float = MAX_ALLOWED_E_HI,
    margin: float = 1.05,
    min_ratio_span: float = 1.4,
    include_mirror: bool = True,
    allow_high_e_beyond_9_gev: bool = False,
) -> dict[str, Any]:
    """Build 4-point Full-Born lab-rotated twin stencils for a batch of events `[N]`.

    For each event, tries to place 4 distinct energies `E_m` inside `[max(e_lo, margin * E_min), e_hi]`
    by scaling `E * factors` and shifting into the open interval if needed (falling back to log-spaced
    points inside the open interval when the shifted stencil still overflows, and marking events
    with `e_hi / E_open < min_ratio_span` invalid).

    Returns dict with:
      - `E_stencil`: `[N, 4]`
      - `w_stencil`: `[N, 4]` (exact annihilator weights)
      - `lep_stencil`: `[N, 4, 4]`
      - `had_stencil`: `[N, 4, M, 4]`
      - `mirror_had_stencil`: `[N, 4, M, 4]` (if `include_mirror=True`, else `None`)
      - `valid`: `[N]` bool (True iff all 4 twins are kinematically valid and strictly in `[e_lo, e_hi)`)
      - `omega`: `[N]`, `q_mag`: `[N]`, `e_open`: `[N]`
    """
    elo_v, ehi_v = _validate_energy_window(
        e_lo, e_hi, allow_high_e_beyond_9_gev=bool(allow_high_e_beyond_9_gev)
    )
    if len(factors) != 4:
        raise ValueError(f"Expected 4 stencil factors, got {len(factors)}")
    E64 = torch.as_tensor(E, dtype=torch.float64).reshape(-1)
    dev = E64.device
    lep64 = torch.as_tensor(lep_p4, dtype=torch.float64, device=dev)
    had64 = torch.as_tensor(had_p4, dtype=torch.float64, device=dev)

    qm, w, Q2, m2 = lab_invariants(E64, lep64)
    spacelike = qm > w
    e_min_kin = torch.where(spacelike, (Q2 + m2) / (2.0 * (qm - w).clamp_min(1e-12)), torch.full_like(qm, float("inf")))
    e_open = torch.maximum(torch.full_like(e_min_kin, elo_v), float(margin) * e_min_kin)
    e_cap = torch.full_like(e_open, ehi_v * (1.0 - 1e-6))

    fac = torch.tensor(sorted(float(f) for f in factors), dtype=torch.float64, device=dev)  # [4]
    cand = E64[:, None] * fac[None, :]  # [N, 4]
    # Shift stencil multiplicatively if it dips below e_open or exceeds e_cap
    scale_up = (e_open / cand[:, 0].clamp_min(1e-12)).clamp_min(1.0)
    cand = cand * scale_up[:, None]
    scale_dn = (e_cap / cand[:, -1].clamp_min(1e-12)).clamp_max(1.0)
    cand = cand * scale_dn[:, None]

    # If shifted stencil still doesn't fit, use log-uniform 4 points on [e_open, e_cap]
    fits = (cand[:, 0] >= e_open * (1.0 - 1e-9)) & (cand[:, -1] <= e_cap * (1.0 + 1e-9))
    grid_t = torch.linspace(0.0, 1.0, 4, dtype=torch.float64, device=dev)[None, :]
    log_fallback = torch.exp(
        torch.log(e_open.clamp(elo_v, ehi_v))[:, None] * (1.0 - grid_t)
        + torch.log(e_cap)[:, None] * grid_t
    )
    E_stencil = torch.where(fits[:, None], cand, log_fallback)
    span_ok = spacelike & (e_cap / e_open.clamp_min(1e-12) >= float(min_ratio_span))

    leps = []
    hads = []
    mir_hads = []
    val_all = span_ok.clone()
    for m in range(4):
        lm, hm, vm = rotate_event_to_energy(E64, lep64, had64, E_stencil[:, m])
        leps.append(lm)
        hads.append(hm)
        val_all = val_all & vm
        if include_mirror:
            mir_hads.append(mirror_event_about_q(E_stencil[:, m], lm, hm))

    w_stencil = four_point_born_weights(E_stencil)
    return dict(
        E_stencil=E_stencil,
        w_stencil=w_stencil,
        lep_stencil=torch.stack(leps, dim=1),
        had_stencil=torch.stack(hads, dim=1),
        mirror_had_stencil=torch.stack(mir_hads, dim=1) if include_mirror else None,
        valid=val_all,
        omega=w,
        q_mag=qm,
        e_open=e_open,
    )


def twin_stencil_penalty(
    sigma_stencil: torch.Tensor,
    w_stencil: torch.Tensor,
    *,
    mirror_sigma_stencil: torch.Tensor | None = None,
    E_stencil: torch.Tensor | None = None,
    omega: torch.Tensor | None = None,
    valid: torch.Tensor | None = None,
    density_measure: str = "d_q_omega",
    is_log: bool = False,
    anchor_scale: torch.Tensor | None = None,
    detach_scale: bool = True,
    huber_delta: float = 0.2,
    trim_quantile: float = 0.90,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Differentiable 4-point Full-Born stencil penalty with Huber + quantile tail gating.

    Parameters
    ----------
    sigma_stencil : Tensor `[N, 4]`
        Model differential cross-section density evaluated at the 4 stencil energies (linear
        positive when `is_log=False`, or log-density `log sigma_tot(E) + log p(x|E)` when
        `is_log=True` — shifted safely per event by detached max before `exp` to avoid underflow!).
    w_stencil : Tensor `[N, 4]`
        Exact annihilator weights from `four_point_born_weights`.
    mirror_sigma_stencil : Tensor `[N, 4]`, optional
        Model density (or log-density if `is_log=True`) on the `pi`-mirrored hadronic twins
        (cancels `k_perp/E, k_perp/E^2` terms!).
    E_stencil : Tensor `[N, 4]`, optional
        Required when `density_measure` is `"lips"` (`* 1/E`) or `"lab_p3"` (`* (E - omega)/E`).
    density_measure : str
        - `"d_q_omega"`: density already in `d|q| d omega dPhi_had` (factor `1.0`).
        - `"lips"`: Lorentz-invariant `d^3 p_l / E_l dPhi_had` (multiplies by `1 / E`).
        - `"lab_p3"`: lab `d^3 p_l dPhi_had` (multiplies by `(E - omega) / E`).
    is_log : bool
        If True, treats `sigma_stencil` (and `mirror_sigma_stencil`) as log-densities and converts
        safely via `exp(log_s - max(log_s).detach())`, eliminating float overflow/underflow!
    huber_delta : float
        Smooth Huber threshold on scale-invariant normalized residual.
    trim_quantile : float
        Drop the largest `(1 - trim_quantile)` fraction of residual magnitudes (e.g. `0.90`
        cleanly gates K91's 10% `rule_perm` tail without breaking differentiability on kept rows!).
    """
    sig_in = sigma_stencil.to(torch.float64)
    w = w_stencil.to(device=sig_in.device, dtype=torch.float64)
    if is_log:
        if mirror_sigma_stencil is not None:
            mir_in = mirror_sigma_stencil.to(device=sig_in.device, dtype=torch.float64)
            shift = torch.maximum(sig_in.detach().max(dim=-1, keepdim=True).values, mir_in.detach().max(dim=-1, keepdim=True).values)
            sig = 0.5 * (torch.exp((sig_in - shift).clamp(-60.0, 60.0)) + torch.exp((mir_in - shift).clamp(-60.0, 60.0)))
        else:
            shift = sig_in.detach().max(dim=-1, keepdim=True).values
            sig = torch.exp((sig_in - shift).clamp(-60.0, 60.0))
    else:
        sig = sig_in
        if mirror_sigma_stencil is not None:
            sig = 0.5 * (sig + mirror_sigma_stencil.to(device=sig.device, dtype=torch.float64))

    dm = str(density_measure).strip().lower()
    if dm == "d_q_omega":
        eff = sig
    elif dm == "lips":
        if E_stencil is None:
            raise ValueError("density_measure='lips' requires E_stencil for the exact 1/E Jacobian")
        eff = sig / E_stencil.to(device=sig.device, dtype=torch.float64).clamp_min(eps)
    elif dm == "lab_p3":
        if E_stencil is None or omega is None:
            raise ValueError("density_measure='lab_p3' requires E_stencil and omega for the (E - omega)/E Jacobian")
        E_s = E_stencil.to(device=sig.device, dtype=torch.float64)
        w_s = omega.to(device=sig.device, dtype=torch.float64).reshape(-1, 1)
        eff = sig * ((E_s - w_s).clamp_min(eps) / E_s.clamp_min(eps))
    else:
        raise ValueError(f"Unsupported density_measure={density_measure!r}")

    v_mask: torch.Tensor | None = None
    if valid is not None:
        v_mask = torch.as_tensor(valid, dtype=torch.bool, device=sig.device).reshape(-1)
        eff = eff[v_mask]
        w = w[v_mask]

    if eff.shape[0] == 0:
        zero = torch.zeros((), dtype=torch.float64, device=sig.device)
        return zero, dict(n_valid=0, n_kept=0, rms_rel_resid=0.0, median_abs_resid=0.0, q90_abs_resid=0.0)

    # Scale-invariant normalized Full-Born residual per event.
    # Detaching scale (or passing fixed anchor_scale) keeps sum_m dL/d(eff_m) == 0 identically,
    # eliminating upward cross-section inflation bias!
    if anchor_scale is not None:
        scale = torch.as_tensor(anchor_scale, dtype=torch.float64, device=eff.device).detach().reshape(-1)
        if v_mask is not None and scale.shape[0] == v_mask.shape[0]:
            scale = scale[v_mask]
        scale = scale.abs().clamp_min(eps)
    elif detach_scale:
        scale = eff.detach().abs().mean(dim=-1).clamp_min(eps)
    else:
        scale = eff.abs().mean(dim=-1).clamp_min(eps)
    resid = (w * eff).sum(dim=-1) / scale  # [N_valid]

    # Quantile tail gating (computed detached to protect against K91 10% ordering tail)
    ar_det = resid.detach().abs()
    tq = float(trim_quantile)
    if 0.0 < tq < 1.0 and ar_det.numel() >= 4:
        thr = torch.quantile(ar_det, tq)
        keep = ar_det <= thr + 1e-15
        if not bool(keep.any()):
            keep = torch.ones_like(ar_det, dtype=torch.bool)
    else:
        keep = torch.ones_like(ar_det, dtype=torch.bool)

    r_kept = resid[keep]
    ar = r_kept.abs()
    d = float(huber_delta)
    pen = 0.5 * r_kept.square() if d <= 0.0 else torch.where(ar <= d, 0.5 * r_kept.square(), d * (ar - 0.5 * d))
    loss = pen.mean()

    with torch.no_grad():
        diag = dict(
            n_valid=int(resid.numel()),
            n_kept=int(r_kept.numel()),
            rms_rel_resid=float(r_kept.square().mean().sqrt().item()),
            median_abs_resid=float(torch.median(ar_det).item()),
            q90_abs_resid=float(torch.quantile(ar_det, 0.90).item()),
        )
    return loss, diag
