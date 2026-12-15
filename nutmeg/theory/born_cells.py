"""Born kinematics helpers, energy-floor thresholds, flux spectra, and Legendre polynomials.

Split from ``nutmeg.theory.born_basis`` so every module stays focused and under 750 LOC.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Mapping

import numpy as np
import torch

M_MU_GEV: float = 0.1056583755
M_E_GEV: float = 0.00051099895
M_TAU_GEV: float = 1.77686

DEFAULT_E_LO: float = 0.11
DEFAULT_E_HI: float = 9.0
MAX_ALLOWED_E_HI: float = 9.0
HIGH_E_MAX_E_HI: float = 50.0


def _validate_energy_window(
    e_min: float,
    e_max: float,
    *,
    allow_high_e_beyond_9_gev: bool = False,
) -> tuple[float, float]:
    elo = float(e_min)
    ehi = float(e_max)
    if not (math.isfinite(elo) and math.isfinite(ehi)):
        raise ValueError(f"Non-finite energy window: e_min={elo}, e_max={ehi}")
    if elo <= 0.0 or elo >= ehi:
        raise ValueError(f"Require 0 < e_min < e_max, got ({elo}, {ehi})")
    if allow_high_e_beyond_9_gev:
        if ehi > HIGH_E_MAX_E_HI + 1e-12:
            raise ValueError(f"e_max={ehi} GeV exceeds maximum high-E support ({HIGH_E_MAX_E_HI} GeV)")
    elif ehi > MAX_ALLOWED_E_HI + 1e-12:
        raise ValueError(
            f"e_max={ehi} GeV violates strict 9-10 GeV exclusion (max allowed {MAX_ALLOWED_E_HI} GeV)"
        )
    return elo, ehi


def lepton_mass_from_pdg(
    proj_pdg: int | np.ndarray | torch.Tensor,
    is_cc: bool | np.ndarray | torch.Tensor | None = None,
) -> float | np.ndarray | torch.Tensor:
    """Vectorized outgoing charged-lepton mass (GeV) from projectile PDG and CC/NC flag.

    - NC (`is_cc == False`): 0.0 (massless outgoing neutrino).
    - CC `±14` (numu/numubar): `M_MU_GEV`.
    - CC `±12` (nue/nuebar) or `±11` (e-/e+): `M_E_GEV`.
    - CC `±16` (nutau/nutaubar): `M_TAU_GEV`.
    """
    is_torch = isinstance(proj_pdg, torch.Tensor) or isinstance(is_cc, torch.Tensor)
    if is_torch:
        dev = proj_pdg.device if isinstance(proj_pdg, torch.Tensor) else is_cc.device  # type: ignore[union-attr]
        pdg_t = torch.as_tensor(proj_pdg, dtype=torch.long, device=dev)
        ap = pdg_t.abs()
        m = torch.zeros(ap.shape, dtype=torch.float64, device=dev)
        m = torch.where((ap == 11) | (ap == 12), torch.full_like(m, M_E_GEV), m)
        m = torch.where(ap == 14, torch.full_like(m, M_MU_GEV), m)
        m = torch.where(ap == 16, torch.full_like(m, M_TAU_GEV), m)
        if is_cc is not None:
            cc_t = torch.as_tensor(is_cc, dtype=torch.bool, device=dev)
            m = torch.where(cc_t | (ap == 11), m, torch.zeros_like(m))
        return m

    scalar_in = np.isscalar(proj_pdg) and (is_cc is None or np.isscalar(is_cc))
    ap = np.abs(np.asarray(proj_pdg, dtype=np.int64))
    m_np = np.zeros(ap.shape, dtype=np.float64)
    m_np = np.where((ap == 11) | (ap == 12), M_E_GEV, m_np)
    m_np = np.where(ap == 14, M_MU_GEV, m_np)
    m_np = np.where(ap == 16, M_TAU_GEV, m_np)
    if is_cc is not None:
        cc = np.asarray(is_cc, dtype=bool)
        m_np = np.where(cc | (ap == 11), m_np, 0.0)
    return float(m_np) if scalar_in else m_np


def helicity_sign_from_pdg(proj_pdg: int | np.ndarray | torch.Tensor) -> float | np.ndarray | torch.Tensor:
    """Return +1.0 for neutrino (`proj_pdg > 0`), -1.0 for antineutrino (`proj_pdg < 0`), 0.0 for e±."""
    if isinstance(proj_pdg, torch.Tensor):
        p = proj_pdg.to(torch.long)
        ap = p.abs()
        eta = torch.where(p > 0, torch.ones_like(p, dtype=torch.float64), -torch.ones_like(p, dtype=torch.float64))
        return torch.where(ap == 11, torch.zeros_like(eta), eta)
    scalar_in = np.isscalar(proj_pdg)
    p = np.asarray(proj_pdg, dtype=np.int64)
    ap = np.abs(p)
    eta_np = np.where(ap == 11, 0.0, np.where(p > 0, 1.0, -1.0))
    return float(eta_np) if scalar_in else eta_np


def energy_floor(
    q_mag: np.ndarray | torch.Tensor | float,
    omega: np.ndarray | torch.Tensor | float,
    lepton_mass: np.ndarray | torch.Tensor | float,
    p_cut: float = 0.0,
    e_bank_min: float = DEFAULT_E_LO,
    *,
    allow_invalid: bool = False,
) -> np.ndarray | torch.Tensor:
    """Exact minimum beam energy E_lo at fixed (|q|, omega) with lepton mass and momentum threshold.

    E_min = (|q| + omega) / 2 + m_l^2 / (2 * (|q| - omega))
    E_cut = omega + sqrt(p_cut^2 + m_l^2)
    E_lo  = max(E_min, E_cut, e_bank_min)
    """
    is_torch = any(isinstance(x, torch.Tensor) for x in (q_mag, omega, lepton_mass))
    if is_torch:
        ref = next(x for x in (q_mag, omega, lepton_mass) if isinstance(x, torch.Tensor))
        dev = ref.device
        q = torch.as_tensor(q_mag, dtype=torch.float64, device=dev)
        w = torch.as_tensor(omega, dtype=torch.float64, device=dev)
        m = torch.as_tensor(lepton_mass, dtype=torch.float64, device=dev)
        diff = q - w
        bad = diff <= 0.0
        if (not allow_invalid) and bool(bad.any()):
            raise ValueError("|q| must exceed omega (spacelike transfer)")
        safe_diff = torch.where(bad, torch.ones_like(diff), diff)
        e_min = 0.5 * (q + w) + (m * m) / (2.0 * safe_diff)
        e_cut = w + torch.sqrt(torch.as_tensor(float(p_cut) ** 2, dtype=torch.float64, device=dev) + m * m)
        floor = torch.maximum(
            torch.maximum(e_min, e_cut),
            torch.as_tensor(float(e_bank_min), dtype=torch.float64, device=dev),
        )
        return torch.where(bad, torch.full_like(floor, float("inf")), floor)

    q_np = np.asarray(q_mag, dtype=np.float64)
    w_np = np.asarray(omega, dtype=np.float64)
    m_np = np.asarray(lepton_mass, dtype=np.float64)
    diff_np = q_np - w_np
    bad_np = diff_np <= 0.0
    if (not allow_invalid) and bool(np.any(bad_np)):
        raise ValueError("|q| must exceed omega (spacelike transfer)")
    safe_diff_np = np.where(bad_np, 1.0, diff_np)
    e_min_np = 0.5 * (q_np + w_np) + (m_np * m_np) / (2.0 * safe_diff_np)
    e_cut_np = w_np + np.sqrt(float(p_cut) ** 2 + m_np * m_np)
    floor_np = np.maximum(np.maximum(e_min_np, e_cut_np), float(e_bank_min))
    return np.where(bad_np, np.inf, floor_np)


def _corner_energy_floor(
    q_lo: torch.Tensor,
    q_hi: torch.Tensor,
    w_lo: torch.Tensor,
    w_hi: torch.Tensor,
    m_l: torch.Tensor,
    p_cut: float,
    e_bank_min: float,
) -> torch.Tensor:
    """Maximum kinematic energy floor over the 4 corners of rectangle [q_lo, q_hi] x [w_lo, w_hi]."""
    out = torch.full_like(q_lo, float(e_bank_min), dtype=torch.float64)
    bad = q_lo <= w_hi
    for qq, ww in ((q_lo, w_lo), (q_lo, w_hi), (q_hi, w_lo), (q_hi, w_hi)):
        f = energy_floor(qq, ww, m_l, p_cut=p_cut, e_bank_min=e_bank_min, allow_invalid=True)
        out = torch.maximum(out, f)  # type: ignore[arg-type]
    return torch.where(bad, torch.full_like(out, float("inf")), out)


def make_flux_fn(
    flux: str | Callable[[np.ndarray], np.ndarray] | Mapping[str, Any] = "flat",
    *,
    e_grid: np.ndarray | torch.Tensor | None = None,
    phi_vals: np.ndarray | torch.Tensor | None = None,
) -> Callable[[np.ndarray], np.ndarray]:
    """Construct a vectorized non-negative flux evaluator `Phi(E)` on NumPy float64 arrays."""
    if e_grid is not None and phi_vals is not None:
        eg = np.asarray(e_grid, dtype=np.float64).reshape(-1)
        pv = np.asarray(phi_vals, dtype=np.float64).reshape(-1)
        if eg.size < 2 or eg.size != pv.size:
            raise ValueError(f"Tabulated flux requires matching arrays of length >= 2, got {eg.shape} vs {pv.shape}")
        order = np.argsort(eg)
        eg, pv = eg[order], np.maximum(pv[order], 0.0)

        def _tab_fn(E: np.ndarray) -> np.ndarray:
            arr = np.asarray(E, dtype=np.float64)
            return np.interp(arr, eg, pv, left=0.0, right=0.0)

        return _tab_fn

    if callable(flux):
        def _wrap(E: np.ndarray) -> np.ndarray:
            return np.maximum(np.asarray(flux(np.asarray(E, dtype=np.float64)), dtype=np.float64), 0.0)

        return _wrap

    if isinstance(flux, Mapping):
        if "lnE" in flux and "lnphi" in flux:
            lx = np.asarray(flux["lnE"], dtype=np.float64).reshape(-1)
            ly = np.asarray(flux["lnphi"], dtype=np.float64).reshape(-1)
            order = np.argsort(lx)
            lx, ly = lx[order], ly[order]

            def _ln_fn(E: np.ndarray) -> np.ndarray:
                arr = np.asarray(E, dtype=np.float64)
                lE = np.log(np.maximum(arr, 1e-30))
                inside = (lE >= lx[0]) & (lE <= lx[-1])
                val = np.exp(np.interp(np.clip(lE, lx[0], lx[-1]), lx, ly))
                return np.where(inside, val, 0.0)

            return _ln_fn
        eg = flux.get("e_grid", flux.get("E"))
        pv = flux.get("phi", flux.get("phi_vals"))
        if eg is None or pv is None:
            raise ValueError(f"Flux mapping must contain ('e_grid','phi') or ('lnE','lnphi'), got {list(flux.keys())}")
        return make_flux_fn("flat", e_grid=eg, phi_vals=pv)

    name = str(flux).strip().lower()
    if name == "flat":
        return lambda E: np.ones_like(np.asarray(E, dtype=np.float64), dtype=np.float64)
    if name == "bnb_approx":
        return lambda E: np.where(
            np.asarray(E, dtype=np.float64) > 0.05,
            (np.maximum(np.asarray(E, dtype=np.float64), 1e-6) ** 2.0)
            * np.exp(-np.asarray(E, dtype=np.float64) / 0.37),
            0.0,
        )
    if name == "minerva_le_approx":
        return lambda E: np.where(
            np.asarray(E, dtype=np.float64) > 0.2,
            (np.maximum(np.asarray(E, dtype=np.float64), 1e-6) ** 3.2)
            * np.exp(-np.asarray(E, dtype=np.float64) / 1.0),
            0.0,
        )
    if name == "t2k_approx":
        return lambda E: np.where(
            np.asarray(E, dtype=np.float64) > 0.1,
            np.exp(-0.5 * ((np.log(np.maximum(np.asarray(E, dtype=np.float64), 1e-6)) - math.log(0.6)) / 0.35) ** 2),
            0.0,
        )
    if name == "dune_approx":
        return lambda E: np.where(
            np.asarray(E, dtype=np.float64) > 0.2,
            (np.maximum(np.asarray(E, dtype=np.float64), 1e-6) ** 2.4)
            * np.exp(-np.asarray(E, dtype=np.float64) / 1.05),
            0.0,
        )
    raise ValueError(f"Unsupported flux specification: {flux!r}")


def legendre_poly(u: torch.Tensor, k_max: int) -> torch.Tensor:
    """Evaluate Legendre polynomials P_0(u) .. P_{k_max}(u) on `u in [-1, 1]`, shape `[..., k_max + 1]`."""
    u64 = u.to(torch.float64)
    if k_max < 0:
        raise ValueError(f"k_max must be >= 0, got {k_max}")
    if k_max == 0:
        return torch.ones_like(u64).unsqueeze(-1)
    polys = [torch.ones_like(u64), u64]
    for k in range(1, k_max):
        polys.append(((2 * k + 1) * u64 * polys[k] - k * polys[k - 1]) / float(k + 1))
    return torch.stack(polys, dim=-1)


def compose_born_weights(
    *,
    log_r_cond: torch.Tensor | None = None,
    log_r_joint: torch.Tensor | None = None,
    log_sigma_tot: torch.Tensor | None = None,
    log_p_s_model: torch.Tensor | None = None,
    base_measure_weight: torch.Tensor | float | None = None,
    mode: str = "rate_coupled",
    clip_logw: float | None = 20.0,
) -> torch.Tensor:
    """Compose exact cross-section-weighted event weights with zero double-counting of `Phi(E)` or `p_C(s)`."""
    mode_norm = str(mode).strip().lower()
    if mode_norm not in ("rate_coupled", "shape_only"):
        raise ValueError(f"mode must be 'rate_coupled' or 'shape_only', got {mode!r}")
    if log_r_cond is not None and log_r_joint is not None:
        raise ValueError("Specify at most one of log_r_cond or log_r_joint, not both")

    ref = next(
        (x for x in (log_r_cond, log_r_joint, log_sigma_tot) if x is not None),
        base_measure_weight if isinstance(base_measure_weight, torch.Tensor) else None,
    )
    if ref is None:
        raise ValueError("At least one tensor argument must be provided to compose_born_weights")

    dev = ref.device
    log_w = torch.zeros(ref.shape, dtype=torch.float64, device=dev)

    if log_r_cond is not None:
        log_w = log_w + log_r_cond.to(torch.float64)
        if mode_norm == "rate_coupled" and log_sigma_tot is not None:
            log_w = log_w + log_sigma_tot.to(torch.float64)
    elif log_r_joint is not None:
        if mode_norm == "rate_coupled":
            if log_sigma_tot is not None:
                if log_p_s_model is None:
                    raise ValueError(
                        "rate_coupled with log_r_joint + log_sigma_tot requires log_p_s_model "
                        "to prevent double-counting p_C(s | z')!"
                    )
                log_w = log_w + log_r_joint.to(torch.float64) + (
                    log_sigma_tot.to(torch.float64) - log_p_s_model.to(torch.float64)
                )
            else:
                log_w = log_w + log_r_joint.to(torch.float64)
        else:
            log_w = log_w + log_r_joint.to(torch.float64)
            if log_p_s_model is not None:
                log_w = log_w - log_p_s_model.to(torch.float64)
    else:
        if mode_norm == "rate_coupled" and log_sigma_tot is not None:
            log_w = log_w + log_sigma_tot.to(torch.float64)

    if clip_logw is not None:
        c_val = float(clip_logw)
        log_w = log_w.clamp(-c_val, c_val)

    w = torch.exp(log_w)
    if base_measure_weight is not None:
        bm_t = torch.as_tensor(base_measure_weight, dtype=torch.float64, device=dev)
        w = w * bm_t
    return w


def _composite_gl_nodes(n_panels: int = 16, n_order: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Composite Gauss-Legendre nodes and weights on [-1, 1] (512 nodes default)."""
    xg, wg = np.polynomial.legendre.leggauss(n_order)
    edges = np.linspace(-1.0, 1.0, n_panels + 1)
    nodes = []
    weights = []
    for a, b in zip(edges[:-1], edges[1:]):
        half = 0.5 * (b - a)
        mid = 0.5 * (a + b)
        nodes.append(mid + half * xg)
        weights.append(half * wg)
    return np.concatenate(nodes), np.concatenate(weights)
