"""Lepton kinematics, exact finite-m_l positivity cone, Born evaluation, and gradient routing."""
from __future__ import annotations

import contextlib
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from nutmeg.theory import born_basis as _born_basis
from nutmeg.theory import multichan_priors as _multichan_priors
from nutmeg.theory import positivity_cone as _positivity_cone
from nutmeg.theory import twin_stencil as _twin_stencil

from ..channels import CHANNELS, cc_lepton_pdg
from .config import (
    _call_log_sigma_without_rate_head,
    _huber_sq,
)


def extract_lepton_q_kinematics(
    initial_p4: np.ndarray,
    final_p4: np.ndarray,
    final_pdg: np.ndarray,
    slot_mask: np.ndarray,
    channel: str,
) -> dict[str, np.ndarray]:
    """Extract exact lab-frame (E_nu, q_mag, omega, Q2, is_cc, lep_p4, had_p4, had_mask, phi_q)."""
    proj, _ = CHANNELS[channel]
    cc_pdg = cc_lepton_pdg(proj)
    init = np.asarray(initial_p4, dtype=np.float64)
    p4 = np.asarray(final_p4, dtype=np.float64)
    pdg = np.asarray(final_pdg, dtype=np.int64)
    msk = np.asarray(slot_mask, dtype=bool)
    n, m_slots = p4.shape[:2]

    e_nu = init[:, 0, 0].copy()
    k_vec = np.zeros((n, 4), dtype=np.float64)
    k_vec[:, 0] = e_nu
    k_vec[:, 3] = e_nu

    is_cc_lep = msk & (pdg == int(cc_pdg)) if cc_pdg is not None else np.zeros_like(msk)
    is_nc_lep = msk & (pdg == int(proj))
    is_cc = np.any(is_cc_lep, axis=1)
    pmag = np.sqrt(np.maximum(np.sum(p4[..., 1:4] ** 2, axis=-1), 0.0))

    cand_lep = np.where(is_cc[:, None], is_cc_lep, is_nc_lep)
    has_lep = np.any(cand_lep, axis=1)
    score_lep = np.where(cand_lep, pmag, -1.0)
    lep_idx = np.argmax(score_lep, axis=1)
    ar = np.arange(n)
    lep_p4 = np.where(has_lep[:, None], p4[ar, lep_idx], 0.0)

    q4 = k_vec - lep_p4
    omega = q4[:, 0]
    q_mag = np.sqrt(np.maximum(np.sum(q4[:, 1:4] ** 2, axis=-1), 0.0))
    q2 = np.maximum(q_mag * q_mag - omega * omega, 0.0)
    lep_p = np.sqrt(np.maximum(np.sum(lep_p4[:, 1:4] ** 2, axis=-1), 0.0))
    cos_lep = np.divide(lep_p4[:, 3], lep_p, out=np.zeros(n, dtype=np.float64), where=lep_p > 1e-12)

    # All non-lepton final-state particles (hadrons + nuclear remnant)
    not_lep = msk & (np.arange(m_slots)[None, :] != lep_idx[:, None])
    had_mask_vis = not_lep & (np.abs(pdg) < 1000000000)
    has_had = np.any(had_mask_vis, axis=1) & has_lep & (q_mag > 1e-9)
    had_score = np.where(had_mask_vis, pmag, -1.0)
    had_idx = np.argmax(had_score, axis=1)
    had_p3 = np.where(has_had[:, None], p4[ar, had_idx, 1:4], 0.0)
    had_p4 = np.where(had_mask_vis[..., None], p4, 0.0)

    zq = np.divide(q4[:, 1:4], q_mag[:, None], out=np.tile([0.0, 0.0, 1.0], (n, 1)), where=(q_mag > 1e-9)[:, None])
    zb = np.tile([0.0, 0.0, 1.0], (n, 1))
    xq_raw = zb - np.sum(zb * zq, axis=1, keepdims=True) * zq
    xq_norm = np.linalg.norm(xq_raw, axis=1, keepdims=True)
    xq = np.divide(xq_raw, xq_norm, out=np.tile([1.0, 0.0, 0.0], (n, 1)), where=xq_norm > 1e-9)
    yq = np.cross(zq, xq)
    hx = np.sum(had_p3 * xq, axis=1)
    hy = np.sum(had_p3 * yq, axis=1)
    h_perp = np.hypot(hx, hy)
    phi_q = np.arctan2(hy, hx)
    valid_phi = has_had & (xq_norm[:, 0] > 1e-9) & (h_perp > 1e-6)

    return dict(
        e_nu=e_nu,
        q_mag=q_mag,
        omega=omega,
        q2=q2,
        is_cc=is_cc,
        has_lep=has_lep,
        lep_idx=lep_idx,
        lep_p4=lep_p4,
        had_p4=had_p4,
        had_mask=had_mask_vis,
        cos_lep=cos_lep,
        phi_q=phi_q,
        valid_phi=valid_phi,
    )


def compute_exact_energy_floor_np(
    q_mag: np.ndarray,
    omega: np.ndarray,
    lepton_mass: float,
    e_bank_min: float,
) -> np.ndarray:
    """Exact kinematic threshold E_lo(|q|, omega, m_l) respecting bank floor."""
    if True:
        return np.asarray(
            _born_basis.energy_floor(q_mag, omega, float(lepton_mass), e_bank_min=float(e_bank_min)),
            dtype=np.float64,
        )
    q = np.asarray(q_mag, dtype=np.float64)
    w = np.asarray(omega, dtype=np.float64)
    m2 = float(lepton_mass) * float(lepton_mass)
    diff = q - w
    with np.errstate(divide="ignore", invalid="ignore"):
        e_kin = np.where(diff > 1e-9, 0.5 * (q + w) + 0.5 * m2 / diff, np.inf)
    return np.maximum(e_kin, float(e_bank_min))


def exact_finite_ml_cone_envelope_torch(
    u: torch.Tensor,
    q_mag: torch.Tensor,
    omega: torch.Tensor,
    m_l: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact C^1 convex lower envelope ``(h_exact(u), dh_exact/du)`` for finite-m_l PSD cone K_exact.

    For any PSD 4x4 hadronic tensor W_{mu nu} >= 0 (including W_4, W_5 pion-pole and longitudinal
    terms), (C, B, A) in K_exact iff C >= 0 and A >= C * h_exact(B/C - b_0), where b_0 = -2 w c / Q^2
    and c = (Q^2 + m_l^2)/2 (0 false positives across all PSD tensors!).
    """
    q = q_mag.double()
    w = omega.double()
    ml = m_l.double()
    q2 = (q * q - w * w).clamp_min(1e-12)
    m2 = ml * ml
    c = 0.5 * (q2 + m2)

    a_plus = (c * q * q - c * c + w * c * q) / q2
    a_minus = (c * q * q - c * c - w * c * q) / q2

    is_tiny_m = m2 <= 1e-10 * q2
    m2_safe = torch.where(is_tiny_m, 1e-10 * q2, m2)
    c_safe = 0.5 * (q2 + m2_safe)
    a0 = (w * w * c_safe * c_safe) / (q2 * q2) - 0.5 * c_safe * q * q / q2
    k1 = -(w * c_safe) / q2
    k2 = c_safe / (2.0 * m2_safe)
    a_parab = a0 + k1 * u + k2 * u * u
    da_parab = k1 + 2.0 * k2 * u

    d = q * (1.0 - m2_safe / q2).abs()
    u1 = -q - d
    u2 = -q + d
    u3 = q - d
    u4 = q + d

    s1 = k1 + 2.0 * k2 * u1
    s2 = k1 + 2.0 * k2 * u2
    s3 = k1 + 2.0 * k2 * u3
    s4 = k1 + 2.0 * k2 * u4

    # Regime 1: m_l^2 <= 2 Q^2 (inner parabola arc survives between u2 and u3)
    h_small_m = a_parab
    dh_small_m = da_parab
    h_small_m = torch.where((u > u1) & (u <= -q), a_plus + s1 * (u + q), h_small_m)
    dh_small_m = torch.where((u > u1) & (u <= -q), s1, dh_small_m)
    h_small_m = torch.where((u > -q) & (u < u2), a_plus + s2 * (u + q), h_small_m)
    dh_small_m = torch.where((u > -q) & (u < u2), s2, dh_small_m)
    h_small_m = torch.where((u > u3) & (u <= q), a_minus + s3 * (u - q), h_small_m)
    dh_small_m = torch.where((u > u3) & (u <= q), s3, dh_small_m)
    h_small_m = torch.where((u > q) & (u < u4), a_minus + s4 * (u - q), h_small_m)
    dh_small_m = torch.where((u > q) & (u < u4), s4, dh_small_m)

    # Regime 2: m_l^2 > 2 Q^2 (inner arc replaced by straight chord between -|q| and +|q|)
    chord_slope = (a_minus - a_plus) / (2.0 * q).clamp_min(1e-12)
    chord = a_plus + chord_slope * (u + q)
    h_large_m = a_parab
    dh_large_m = da_parab
    h_large_m = torch.where((u > u1) & (u <= -q), a_plus + s1 * (u + q), h_large_m)
    dh_large_m = torch.where((u > u1) & (u <= -q), s1, dh_large_m)
    h_large_m = torch.where((u > -q) & (u <= q), chord, h_large_m)
    dh_large_m = torch.where((u > -q) & (u <= q), chord_slope, dh_large_m)
    h_large_m = torch.where((u > q) & (u < u4), a_minus + s4 * (u - q), h_large_m)
    dh_large_m = torch.where((u > q) & (u < u4), s4, dh_large_m)

    h_finite = torch.where(m2_safe <= 2.0 * q2, h_small_m, h_large_m)
    dh_finite = torch.where(m2_safe <= 2.0 * q2, dh_small_m, dh_large_m)

    # Exact m_l -> 0 conserved triangle lower hull
    c0 = 0.5 * q2
    a0_0 = (w * w * c0 * c0) / (q2 * q2) - 0.5 * c0 * q * q / q2
    s_l0 = (a0_0 - a_plus) / q.clamp_min(1e-12)
    s_r0 = (a_minus - a0_0) / q.clamp_min(1e-12)
    h_zero = torch.where(u <= 0.0, a0_0 + s_l0 * u, a0_0 + s_r0 * u)
    dh_zero = torch.where(u <= 0.0, s_l0, s_r0)
    h_zero = torch.where(
        u < -q,
        a_plus + 1e3 * (u + q).square() - 10.0 * (u + q),
        torch.where(u > q, a_minus + 1e3 * (u - q).square() + 10.0 * (u - q), h_zero),
    )
    dh_zero = torch.where(
        u < -q,
        2e3 * (u + q) - 10.0,
        torch.where(u > q, 2e3 * (u - q) + 10.0, dh_zero),
    )
    return torch.where(is_tiny_m, h_zero, h_finite), torch.where(is_tiny_m, dh_zero, dh_finite)


def exact_finite_ml_cone_penalty_torch(
    cba: torch.Tensor,
    cov_cba: torch.Tensor,
    q_mag: torch.Tensor,
    omega: torch.Tensor,
    m_l: torch.Tensor,
    *,
    margin: float = 0.5,
    huber_delta: float = 3.0,
    detach_sig: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Exact differentiable finite-m_l PSD cone one-sided hinge penalty on ``(C, B, A)``.

    Detaches ``std_g`` by default (``detach_sig=True``) to eliminate parabolic-arc
    denominator gaming / gradient sign flips, and enforces the exact massless upper
    edge ``A + (omega/2) B - (Q^2/4) C <= 0`` + side walls whenever ``m_l^2 <= 1e-10 Q^2``.
    """
    dev = cba.device
    C = cba[:, 0].double()
    B = cba[:, 1].double()
    A = cba[:, 2].double()
    cov64 = cov_cba.detach().to(dev).double()
    q = q_mag.to(dev).double()
    w = omega.to(dev).double()
    ml = m_l.to(dev).double()
    q2 = (q * q - w * w).clamp_min(1e-12)
    m2 = ml * ml
    is_tiny_m = m2 <= 1e-10 * q2
    c_val = 0.5 * (q2 + m2)
    b0 = -(2.0 * w * c_val) / q2

    std_C = cov64[:, 0, 0].clamp_min(1e-18).sqrt().detach()
    std_B = cov64[:, 1, 1].clamp_min(1e-18).sqrt().detach()
    std_A = cov64[:, 2, 2].clamp_min(1e-18).sqrt().detach()
    z_C = (-C) / std_C

    has_pos_c = C > 1e-9
    C_safe = torch.where(has_pos_c, C, torch.ones_like(C))
    u = torch.where(has_pos_c, B / C_safe - b0, torch.zeros_like(B))
    h_u, dh_du = exact_finite_ml_cone_envelope_torch(u, q, w, ml)
    grad_g = torch.stack([-(h_u - (u + b0) * dh_du), -dh_du, torch.ones_like(C)], dim=-1)
    var_g = torch.einsum("mi,mij,mj->m", grad_g, cov64, grad_g).clamp_min(1e-18)
    std_g = var_g.sqrt().detach() if detach_sig else var_g.sqrt()

    g_slack = A - C_safe * h_u
    z_env_pos = (-g_slack) / std_g
    # Exact C == 0 limit (e.g. pure axial pion-pole ray): requires B == 0 and A >= 0!
    z_env_zero = torch.maximum((-A) / std_A, B.abs() / std_B)
    z_env = torch.where(has_pos_c, z_env_pos, z_env_zero)
    z_max = torch.maximum(z_C, z_env)

    # Exact massless (m_l == 0, e.g. NC) closed 3-ray triangle upper face & side walls:
    #   upper: A + (w/2) B - (Q^2/4) C <= 0  (inactive for finite m_l where W_4 allows A -> +inf)
    #   lo:    (-w - q) C - B <= 0
    #   hi:    B - (-w + q) C <= 0
    if bool(is_tiny_m.any()):
        u_viol = A + 0.5 * w * B - 0.25 * q2 * C
        grad_u = torch.stack([-0.25 * q2, 0.5 * w, torch.ones_like(C)], dim=-1)
        std_u = torch.einsum("mi,mij,mj->m", grad_u, cov64, grad_u).clamp_min(1e-18).sqrt().detach()
        z_upper = u_viol / std_u

        xm = -w - q
        grad_lo = torch.stack([xm, -torch.ones_like(C), torch.zeros_like(C)], dim=-1)
        std_lo = torch.einsum("mi,mij,mj->m", grad_lo, cov64, grad_lo).clamp_min(1e-18).sqrt().detach()
        z_lo = (xm * C - B) / std_lo

        xp = -w + q
        grad_hi = torch.stack([-xp, torch.ones_like(C), torch.zeros_like(C)], dim=-1)
        std_hi = torch.einsum("mi,mij,mj->m", grad_hi, cov64, grad_hi).clamp_min(1e-18).sqrt().detach()
        z_hi = (B - xp * C) / std_hi

        z_massless = torch.maximum(z_upper, torch.maximum(z_lo, z_hi))
        z_max = torch.where(is_tiny_m, torch.maximum(z_max, z_massless), z_max)

    hinge = F.relu(z_max - float(margin))
    loss = _huber_sq(hinge, float(huber_delta)).mean()
    return loss, dict(
        cone_loss=float(loss.detach().item()),
        cone_viol_frac=float((z_max.detach() > 3.0).double().mean().item()),
        cone_max_z=float(z_max.detach().amax().item()) if z_max.numel() else 0.0,
    )


def four_point_born_annihilator_weights(energies: torch.Tensor) -> torch.Tensor:
    """Exact 4-point Full-Born annihilator weights ``w [..., 4]`` with ``sum w E^{-t} = 0`` (t=0,1,2)."""
    return _twin_stencil.four_point_born_weights(energies)
    e = energies.double().clamp_min(1e-9)
    x = 1.0 / e
    diff = x.unsqueeze(-1) - x.unsqueeze(-2)
    eye = torch.eye(x.shape[-1], dtype=torch.bool, device=x.device)
    diff_off = torch.where(eye, torch.ones_like(diff), diff)
    w_raw = 1.0 / diff_off.prod(dim=-1)
    w = w_raw / torch.linalg.vector_norm(w_raw, dim=-1, keepdim=True).clamp_min(1e-300)
    sign = torch.where(w[..., -1:] >= 0.0, torch.ones_like(w[..., -1:]), -torch.ones_like(w[..., -1:]))
    return w * sign


def canonical_rule_perm(rows: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """Training-canonical K91 order rule: independent slots sorted by descending CM |p|,
    then descending mass, then ascending class index; dependent closure slot (n - 1) last.
    """
    p = rows["p"].double()
    m = rows["slot_mask"].bool()
    n = m.sum(dim=1)
    bsz, m_slots = p.shape[:2]
    dev = p.device
    ar = torch.arange(bsz, device=dev)
    last = torch.zeros_like(m)
    has_any = n > 0
    last[ar[has_any], (n[has_any] - 1).clamp(0, m_slots - 1)] = True

    pm = torch.linalg.vector_norm(p[..., 1:4], dim=-1)
    mass = (p[..., 0].square() - pm.square()).clamp_min(0.0).sqrt()
    cls = rows["classes"].long().double()

    big = 1e6
    key = torch.where(m & ~last, -pm * 1e6, torch.full_like(pm, big * 1e6 + 1.0))
    key = torch.where(last, torch.full_like(pm, big * 1e6), key)

    order = torch.argsort(cls, dim=1, stable=True)
    order = order.gather(1, torch.argsort(-mass.gather(1, order), dim=1, stable=True))
    order = order.gather(1, torch.argsort(key.gather(1, order), dim=1, stable=True))
    return order


def apply_slot_perm(rows: Mapping[str, torch.Tensor], perm: torch.Tensor) -> dict[str, torch.Tensor]:
    """Gather all slot-indexed fields in ``rows`` according to ``perm [B, M]`` and update ``lep_slot``."""
    m_slots = int(perm.shape[1])
    bsz = int(perm.shape[0])
    out = dict(rows)
    slot_names = (
        "classes",
        "slot_mask",
        "modes",
        "variable",
        "fixed_mass",
        "fixed_mass64",
        "mass_lower",
        "reference",
        "p",
        "p_true",
    )
    for k_name in slot_names:
        v = rows.get(k_name)
        if torch.is_tensor(v) and v.ndim >= 2 and int(v.shape[0]) == bsz and int(v.shape[1]) == m_slots:
            idx = perm.view(*perm.shape, *([1] * (v.ndim - 2))).expand_as(v)
            out[k_name] = torch.gather(v, 1, idx)
    if "lep_slot" in rows and torch.is_tensor(rows["lep_slot"]):
        inv = torch.argsort(perm, dim=1)
        ls = rows["lep_slot"].long().clamp(0, m_slots - 1)
        out["lep_slot"] = inv[torch.arange(bsz, device=perm.device), ls].to(rows["lep_slot"].dtype)
        if "lead" in rows:
            out["lead"] = out["lep_slot"].long() == 0
    return out


# ---------------------------------------------------------------------------
# Fallback BornFree operator (used ONLY when nutmeg.theory
# is not yet on the branch; uses exact anchor covariance + exact finite-m_l cone)
# ---------------------------------------------------------------------------
def evaluate_born_and_cone_on_weights(
    weights: torch.Tensor,
    born_obj: Any,
    *,
    born_weight: float = 1.0,
    cone_weight: float = 1.0,
    cone_margin: float = 0.5,
    huber_delta: float = 3.0,
    normalize_cell_mass: bool = True,
) -> tuple[torch.Tensor, dict[str, float], dict[str, Any]]:
    """Differentiable Full-Born + Exact Finite-m_l Positivity Cone loss via ``nutmeg.theory``."""
    dev = weights.device
    if not isinstance(born_obj, _born_basis.BornFreeMultiChannel):
        raise TypeError(f"Expected BornFreeMultiChannel, got {type(born_obj).__name__}")
    if int(born_obj.n_cells) == 0:
        zero = torch.zeros((), dtype=torch.float64, device=dev)
        return zero, dict(born_chi2_dof=0.0, cone_loss=0.0, cone_viol_frac=0.0, n_cells=0), {}
    res_w = born_obj.whitened_residual(
        weights, residual_mode="unpaired", normalize_cell_mass=bool(normalize_cell_mass)
    )
    cba_cone, cov_cba = born_obj.extract_cba(weights, normalize_cell_mass=bool(normalize_cell_mass))
    cba_raw, _ = (
        born_obj.extract_cba(weights, normalize_cell_mass=False)
        if normalize_cell_mass
        else (cba_cone, cov_cba)
    )
    born_chi2_dof = res_w.square().mean()
    loss_born = _huber_sq(F.relu(born_chi2_dof - 1.0), float(huber_delta))
    loss_cone, cone_st = _positivity_cone.positivity_cone_penalty(
        cba_cone,
        cov_cba,
        born_obj.cell_q,
        born_obj.cell_w,
        born_obj.cell_m_l,
        born_obj.cell_eta,
        margin=float(cone_margin),
        huber_delta=float(huber_delta),
        reduction="mean",
    )
    total = float(born_weight) * loss_born + float(cone_weight) * loss_cone
    metrics = dict(
        born_chi2_dof=float(born_chi2_dof.detach().item()),
        born_loss=float(loss_born.detach().item()),
        cone_loss=float(loss_cone.detach().item()),
        cone_viol_frac=float(cone_st.get("frac_viol_3sd", 0.0)),
        n_cells=int(born_obj.n_cells),
    )
    cba_bundle = dict(kind="tc", op=born_obj, cba=cba_raw, cba_cone=cba_cone, cov_cba=cov_cba)
    return total, metrics, cba_bundle


def evaluate_az_n3_on_weights(
    weights: torch.Tensor,
    kin: Mapping[str, np.ndarray],
    *,
    anchor_weights: torch.Tensor | None = None,
    harmonics: Sequence[int] = (3, 4),
    huber_delta: float = 4.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """T4: Soft suppression of unphysical q-frame azimuthal n >= 3 harmonics (cos n phi, sin n phi).

    Uses strictly fixed ``anchor_weights`` (defaulting to uniform ``1/N``) for the variance
    denominator ``var0`` so gradients are exact and immune to ``curvar`` denominator gaming!
    """
    dev = weights.device
    if "had_p4" in kin and "had_mask" in kin:
        loss, st = _multichan_priors.azimuthal_harmonic_penalty(
            torch.as_tensor(kin["e_nu"], dtype=torch.float64, device=dev),
            torch.as_tensor(kin["lep_p4"], dtype=torch.float64, device=dev),
            torch.as_tensor(kin["had_p4"], dtype=torch.float64, device=dev),
            torch.as_tensor(kin["had_mask"], dtype=torch.bool, device=dev),
            event_weights=weights,
            orders=tuple(int(h) for h in harmonics),
            q_mag=torch.as_tensor(kin["q_mag"], dtype=torch.float64, device=dev),
            omega=torch.as_tensor(kin["omega"], dtype=torch.float64, device=dev),
            reduction="mean",
        )
        per_order = st.get("per_order") or {}
        chi2_sum = sum(float(v.get("chi2", 0.0)) for v in per_order.values())
        dof_sum = sum(int(v.get("dof", 0)) for v in per_order.values())
        n_cells = int(st.get("n_cells", 0))
        n_ev_valid = (
            int(np.asarray(kin["valid_phi"], dtype=bool).sum())
            if "valid_phi" in kin
            else int(len(kin["e_nu"]))
        )
        return loss.double(), dict(
            az_chi2_dof=(chi2_sum / float(dof_sum)) if dof_sum > 0 else 0.0,
            az_loss=float(loss.detach().item()),
            az_n_valid=n_ev_valid if n_cells > 0 else 0,
            az_n_cells=n_cells,
        )

    v_idx = np.flatnonzero(np.asarray(kin["valid_phi"], dtype=bool))
    if v_idx.size < 32:
        zero = torch.zeros((), dtype=torch.float64, device=dev)
        return zero, dict(az_chi2_dof=0.0, az_loss=0.0, az_n_valid=int(v_idx.size))

    idx_t = torch.as_tensor(v_idx, dtype=torch.long, device=dev)
    w_v = weights[idx_t].double()
    w_norm = w_v / w_v.sum().clamp_min(1e-300)
    if anchor_weights is not None:
        w0_v = anchor_weights[idx_t].detach().double().clamp_min(0.0)
        w0_norm = w0_v / w0_v.sum().clamp_min(1e-300)
    else:
        w0_norm = torch.full_like(w_v, 1.0 / float(v_idx.size))
    phi_t = torch.as_tensor(np.asarray(kin["phi_q"], dtype=np.float64)[v_idx], dtype=torch.float64, device=dev)

    z2_terms: list[torch.Tensor] = []
    for n_h in harmonics:
        ang = float(int(n_h)) * phi_t
        for trig in (torch.cos(ang), torch.sin(ang)):
            m_val = (w_norm * trig).sum()
            mu0 = (w0_norm * trig).sum()
            var0 = ((w0_norm * w0_norm) * (trig - mu0).square()).sum().clamp_min(1e-12)
            z2_terms.append((m_val * m_val) / var0)

    chi2_dof = torch.stack(z2_terms).mean()
    loss = _huber_sq(F.relu(chi2_dof - 1.0), float(huber_delta))
    return loss, dict(
        az_chi2_dof=float(chi2_dof.detach().item()),
        az_loss=float(loss.detach().item()),
        az_n_valid=int(v_idx.size),
    )


def _clip_event_leverage(g_lp: torch.Tensor, *, leverage_clip: float = 5.0) -> torch.Tensor:
    """Clip extreme per-event leverage tails WITHOUT within-cell averaging (preserves azimuthal gradients)."""
    g_out = g_lp.double()
    if g_out.numel() == 0 or float(leverage_clip) <= 0.0:
        return g_out
    nz = g_out.abs()
    pos = nz[nz > 0]
    if pos.numel() > 0:
        cap = float(leverage_clip) * torch.quantile(pos, 0.95).clamp_min(1e-12)
        g_out = g_out.clamp(-cap, cap)
    return g_out


def route_event_score_gradients(
    g_lp: torch.Tensor,
    born_obj: Any,
    *,
    routing: str,
    leverage_clip: float = 5.0,
) -> torch.Tensor:
    """Apply selectable gradient-routing / debiasing to per-event log-p backprop weights ``g_lp [N]``."""
    g = g_lp.double()
    if g.numel() == 0:
        return g
    if routing == "decoupled_rate_lepton":
        return torch.zeros_like(g)
    if routing == "naive":
        return g
    # "within_cell_centered": homogenize leverage within each (cell, E-bin) and clip extreme tails
    # so within-cell hadron weight spread is NEVER incentivized to collapse (cures WPN4_s0!).
    g_out = g.clone()
    if hasattr(born_obj, "idx") and hasattr(born_obj, "cell_of_idx") and hasattr(born_obj, "u_i"):
        idx_all = born_obj.idx.to(g.device)
        if int(idx_all.numel()) > 0:
            n_eb = 8
            eb = ((born_obj.u_i.to(g.device) + 1.0) * (0.5 * n_eb)).floor().long().clamp(0, n_eb - 1)
            key = born_obj.cell_of_idx.to(g.device) * n_eb + eb
            n_keys = int(born_obj.n_cells) * n_eb
            s_val = torch.zeros(n_keys, dtype=torch.float64, device=g.device)
            s_cnt = torch.zeros(n_keys, dtype=torch.float64, device=g.device)
            s_val.index_add_(0, key, g_out[idx_all])
            s_cnt.index_add_(0, key, torch.ones_like(g_out[idx_all]))
            mean_k = s_val / s_cnt.clamp_min(1.0)
            g_out[idx_all] = mean_k[key]
    elif isinstance(born_obj, list):
        for cell in born_obj:
            idx_t = torch.as_tensor(cell.cell_idx, dtype=torch.long, device=g.device)
            eb_t = torch.as_tensor(cell.e_bins, dtype=torch.long, device=g.device)
            for b_id in range(4):
                m = eb_t == b_id
                if int(m.sum().item()) > 1:
                    sub_idx = idx_t[m]
                    g_out[sub_idx] = g_out[sub_idx].mean()
    return _clip_event_leverage(g_out, leverage_clip=leverage_clip)


def _eval_log_sigma_respecting_abs_rate(
    c_model: nn.Module,
    channel: str,
    e_t: torch.Tensor,
    z_or_rows: Any,
    *,
    use_rate_head: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate ``(log_sigma_tot, sigma_tot)`` strictly bypassing ``c_model.rate_head`` when ``not use_rate_head``.

    Guarantees exact zero value contribution and exact zero gradient on ``C.rate_head`` for
    normalized-only banks (``has_abs_rate=False``, e.g. ``run_nogibuu``) across both single-z'
    pool queries (``z_p [zdim]``, ``e_t [N]``) and batched row dicts (``rows_d``, ``e_t [B]``).
    """
    is_single_z_1d_e = torch.is_tensor(z_or_rows) and z_or_rows.ndim == 1 and e_t.ndim == 1
    if use_rate_head or getattr(c_model, "rate_head", None) is None:
        if is_single_z_1d_e:
            lsig, sig = c_model.predict_log_sigma_tot(channel, e_t[None, :], z_or_rows.unsqueeze(0))
            return lsig[0].double(), sig[0].double()
        lsig, sig = c_model.predict_log_sigma_tot(channel, e_t, z_or_rows)
        return lsig.double(), sig.double()

    if is_single_z_1d_e:
        h1 = c_model.prefix_h1(channel, z_or_rows.unsqueeze(0))
        e_in = e_t[None, :]
    else:
        h1 = c_model.prefix_h1(channel, z_or_rows)
        e_in = e_t

    lsig, sig = _call_log_sigma_without_rate_head(c_model, channel, h1, e_in)

    if is_single_z_1d_e:
        return lsig[0].double(), sig[0].double()
    return lsig.double(), sig.double()


# ---------------------------------------------------------------------------
# Auxiliary EMA Pool Sampler & Exact Log-Density Evaluator (for T2 & T4)
# ---------------------------------------------------------------------------
@contextlib.contextmanager
def safe_cuda_multinomial_ctx():
    """Branchless guard for torch.multinomial during out-of-hull sampling.

    Valid rows (all finite, >=0, positive sum) are passed untouched (100% bitwise identical).
    Degenerate out-of-hull rows (e.g. lo >= hi -> mass=-inf -> softmax=NaN in mol_distances)
    substitute a [1, 0, ...] fallback instead of poisoning the CUDA context with an unrecoverable
    device-side assert; downstream finite/support/ledger filters still reject those events.
    """
    orig = torch.multinomial

    def _guarded(input_t, num_samples, replacement=False, *, generator=None, out=None):
        if input_t.is_cuda and input_t.ndim == 2 and num_samples == 1:
            bad = (~torch.isfinite(input_t)).any(dim=-1) | (input_t < 0).any(dim=-1) | (input_t.sum(dim=-1) <= 0)
            fallback = torch.zeros_like(input_t)
            fallback[:, 0] = 1.0
            safe_in = torch.where(bad.unsqueeze(-1), fallback, input_t)
            return orig(safe_in, num_samples, replacement=replacement, generator=generator, out=out)
        return orig(input_t, num_samples, replacement=replacement, generator=generator, out=out)

    torch.multinomial = _guarded
    try:
        yield
    finally:
        torch.multinomial = orig


