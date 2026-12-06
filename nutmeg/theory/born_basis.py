"""Multi-channel, flux-aware, band-free Full-Born Legendre basis and outer-anchor covariance.

Generalizes the band-free Legendre Full-Born operator (Test 96 `bornfree96.py`) and exact
kinematic floor (`rule_class/kinematics.py`) to arbitrary known flux spectra Phi(E), multi-channel
neutrino/antineutrino/electron reactions, and native rate-shape coupling for `m2_multichan` + `uq_fast`.

Key design properties preventing historical failure modes:
1. Strict `[e_min, 9.0)` GeV support enforcement (hard error if `e_max > 9.0` GeV).
2. Exact corner-threshold energy floor including finite lepton mass `m_l` and momentum cut `p_cut`.
3. Full `(K+1) x (K+1)` unweighted outer-anchor (`r_i = 1`) covariance `Sigma_anchor` per cell
   (with exact Bessel-corrected fixed-N term + optional physics slack + mild ridge shrinkage):
   - Never zero at the anchor (no cold-start singularity).
   - Never depends on adapted weights `theta` inside inner steps (no `curvar` denominator gaming
     or within-bin hadron flattening).
   - Exact GLS `chi2 / dof == 1.0` on exact-Born samples without empirical diagonal fudge factors.
4. Explicit `compose_born_weights` helper guaranteeing zero double-counting of `Phi(E)` or `p_C(s)`.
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
        dev = proj_pdg.device if isinstance(proj_pdg, torch.Tensor) else is_cc.device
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
    m = np.zeros(ap.shape, dtype=np.float64)
    m = np.where((ap == 11) | (ap == 12), M_E_GEV, m)
    m = np.where(ap == 14, M_MU_GEV, m)
    m = np.where(ap == 16, M_TAU_GEV, m)
    if is_cc is not None:
        cc = np.asarray(is_cc, dtype=bool)
        m = np.where(cc | (ap == 11), m, 0.0)
    return float(m) if scalar_in else m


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
    eta = np.where(ap == 11, 0.0, np.where(p > 0, 1.0, -1.0))
    return float(eta) if scalar_in else eta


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
        floor = torch.maximum(torch.maximum(e_min, e_cut), torch.as_tensor(float(e_bank_min), dtype=torch.float64, device=dev))
        return torch.where(bad, torch.full_like(floor, float("inf")), floor)

    q = np.asarray(q_mag, dtype=np.float64)
    w = np.asarray(omega, dtype=np.float64)
    m = np.asarray(lepton_mass, dtype=np.float64)
    diff = q - w
    bad = diff <= 0.0
    if (not allow_invalid) and bool(np.any(bad)):
        raise ValueError("|q| must exceed omega (spacelike transfer)")
    safe_diff = np.where(bad, 1.0, diff)
    e_min = 0.5 * (q + w) + (m * m) / (2.0 * safe_diff)
    e_cut = w + np.sqrt(float(p_cut) ** 2 + m * m)
    floor = np.maximum(np.maximum(e_min, e_cut), float(e_bank_min))
    return np.where(bad, np.inf, floor)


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
    bad = q_lo <= w_hi  # worst corner (q_lo, w_hi) must satisfy q > w strictly
    for qq, ww in ((q_lo, w_lo), (q_lo, w_hi), (q_hi, w_lo), (q_hi, w_hi)):
        f = energy_floor(qq, ww, m_l, p_cut=p_cut, e_bank_min=e_bank_min, allow_invalid=True)
        out = torch.maximum(out, f)
    return torch.where(bad, torch.full_like(out, float("inf")), out)


def make_flux_fn(
    flux: str | Callable[[np.ndarray], np.ndarray] | Mapping[str, Any] = "flat",
    *,
    e_grid: np.ndarray | torch.Tensor | None = None,
    phi_vals: np.ndarray | torch.Tensor | None = None,
) -> Callable[[np.ndarray], np.ndarray]:
    """Construct a vectorized non-negative flux evaluator `Phi(E)` on NumPy float64 arrays.

    Supports:
    - `e_grid` + `phi_vals`: tabulated flux interpolated linearly in E (zero outside support).
    - `flux="flat"`: constant 1.0.
    - `flux="bnb_approx" | "minerva_le_approx" | "t2k_approx" | "dune_approx"`: smooth analytic
      test-beam shapes peaking near ~0.75, ~3.2, ~0.6, and ~2.5 GeV respectively.
    - `flux` as dict/Mapping with keys `("e_grid", "phi")` or `("E", "phi")` or `("lnE", "lnphi")`.
    - `flux` as any Python callable `Phi(E)`.
    """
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
        # Smooth gamma-like flux peaking ~0.75 GeV, falling cleanly by 3 GeV
        return lambda E: np.where(
            np.asarray(E, dtype=np.float64) > 0.05,
            (np.maximum(np.asarray(E, dtype=np.float64), 1e-6) ** 2.0) * np.exp(-np.asarray(E, dtype=np.float64) / 0.37),
            0.0,
        )
    if name == "minerva_le_approx":
        # Smooth broadband LE flux peaking ~3.2 GeV
        return lambda E: np.where(
            np.asarray(E, dtype=np.float64) > 0.2,
            (np.maximum(np.asarray(E, dtype=np.float64), 1e-6) ** 3.2) * np.exp(-np.asarray(E, dtype=np.float64) / 1.0),
            0.0,
        )
    if name == "t2k_approx":
        # Narrow off-axis flux peaking ~0.6 GeV
        return lambda E: np.where(
            np.asarray(E, dtype=np.float64) > 0.1,
            np.exp(-0.5 * ((np.log(np.maximum(np.asarray(E, dtype=np.float64), 1e-6)) - math.log(0.6)) / 0.35) ** 2),
            0.0,
        )
    if name == "dune_approx":
        # Broadband DUNE-like flux peaking ~2.5 GeV
        return lambda E: np.where(
            np.asarray(E, dtype=np.float64) > 0.2,
            (np.maximum(np.asarray(E, dtype=np.float64), 1e-6) ** 2.4) * np.exp(-np.asarray(E, dtype=np.float64) / 1.05),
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
    base_measure_weight: torch.Tensor | None = None,
    mode: str = "rate_coupled",
    clip_logw: float | None = 20.0,
) -> torch.Tensor:
    """Compose exact cross-section-weighted event weights with zero double-counting of `Phi(E)` or `p_C(s)`.

    Conventions for a pool `{x_i}` drawn from proposal `q(E, x) = q_E(E) p_0(x | E)`:
      - `base_measure_weight` = `Phi(E_i) / q_E(E_i)` (or `1.0` if pool is already drawn flat-E
        and target flux is flat; or `Phi_target(E_i) / (Phi_pool(E_i) * sigma_0(E_i))` if pool
        was drawn from `Phi_pool * sigma_0`).
      - Conditional path (`log_r_cond = log p_theta(x_i | E_i) - log p_0(x_i | E_i)`, NO `nll_s`):
          * `mode="rate_coupled"`: `w_i = w_base_i * exp(log_sigma_tot_i + log_r_cond_i)`
          * `mode="shape_only"`:   `w_i = w_base_i * exp(log_r_cond_i)` (drops `log_sigma_tot`)
      - Joint path (`log_r_joint = log p_theta(s_i, x_i) - log p_0(s_i, x_i)`, INCLUDES `nll_s`):
          * `mode="rate_coupled"`: requires `log_p_s_model = log(2 M_T p_C,theta(s_i))` to cancel
            `p_C,theta(s_i)` cleanly before multiplying `sigma_tot(E_i)`:
            `w_i = w_base_i * exp(log_sigma_tot_i - log_p_s_model_i + log_r_joint_i)`
            (note: when `log_sigma_tot` is `RateHeadM2` or `BLogSplineRateModel`,
            `log_sigma_tot - log_p_s_model = delta_residual(E_i)` so `p_C(s)` is NEVER double-counted!).
          * `mode="shape_only"`:   `w_i = w_base_i * exp(log_r_joint_i - log_p_s_model_i)` if
            `log_p_s_model` is provided, else `w_base_i * exp(log_r_joint_i)`.
    """
    mode_norm = str(mode).strip().lower()
    if mode_norm not in ("rate_coupled", "shape_only"):
        raise ValueError(f"mode must be 'rate_coupled' or 'shape_only', got {mode!r}")
    if log_r_cond is not None and log_r_joint is not None:
        raise ValueError("Specify at most one of log_r_cond or log_r_joint, not both")

    ref = next(
        (x for x in (log_r_cond, log_r_joint, log_sigma_tot, base_measure_weight) if x is not None),
        None,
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
        # Preserve gradient inside [-c_val, c_val], clamp extremes safely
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


class BornFreeMultiChannel:
    """Multi-channel, flux-aware, band-free Full-Born Legendre operator with fixed outer-anchor covariance.

    For each active adaptive `(q_mag, omega)` cell `c` (optionally stratified by channel & CC/NC):
      - Open energy range `[E_lo(c), e_max]` where `E_lo(c) = max(e_min, margin * max_corner_thr(c))`.
      - Scaled log-energy `u(E) = 2 * (ln E - ln E_lo(c)) / (ln e_max - ln E_lo(c)) - 1 in [-1, 1]`.
      - Joint Legendre moments:
          M_{ck}(w) = (1 / n_norm) * sum_{i in c} w_i * P_k(u_i),   k = 0 .. k_max
      - Exact analytic flux-weighted Born span (`t = 0, 1, 2`):
          D_{ckt} = int_{E_lo(c)}^{e_max} tilde_Phi(E) * E^{-t} * P_k(u(E)) dE
        where `tilde_Phi(E) = Phi(E) / int_{e_min}^{e_max} Phi(E) dE`.
      - Full `(K+1) x (K+1)` outer-anchor covariance `Sigma_anchor[c]` computed once from
        unweighted/anchor weights `w_0` (never depends on adapted `theta`!):
          Sigma_anchor[c] = (1 / (n_norm * (n_norm - 1))) * (sum_{i in c} w_{0,i}^2 P(u_i) P(u_i)^T
                                                              - n_norm * M_0[c] M_0[c]^T)
                            + tau_slack^2 * t_perp[c] t_perp[c]^T + ridge
      - Whitened Born orthogonal projector `W_perp[c] = Q_perp[c]^T @ Sigma_anchor[c]^{-1/2}`
        of shape `[K - 2, K + 1]` so:
          z_perp[c](w) = W_perp[c] @ M[c](w)  (shape `[K - 2]`, unit covariance under anchor!)
      - Exact GLS structure-function map `B_map[c] = (D_c^T Sigma_c^{-1} D_c)^{-1} D_c^T Sigma_c^{-1}`
        mapping `M[c] -> (C_c, B_c, A_c)` with exact covariance `cov_cba[c] = (D_c^T Sigma_c^{-1} D_c)^{-1}`.
    """

    def __init__(
        self,
        E: np.ndarray | torch.Tensor,
        q_mag: np.ndarray | torch.Tensor,
        omega: np.ndarray | torch.Tensor,
        *,
        proj_pdg: int | np.ndarray | torch.Tensor = 14,
        target_A: int | np.ndarray | torch.Tensor = 40,
        is_cc: bool | np.ndarray | torch.Tensor | None = None,
        flux: str | Callable[[np.ndarray], np.ndarray] | Mapping[str, Any] = "flat",
        flux_e_grid: np.ndarray | torch.Tensor | None = None,
        flux_phi: np.ndarray | torch.Tensor | None = None,
        base_weights: np.ndarray | torch.Tensor | None = None,
        k_max: int = 6,
        dq_fine: float = 0.1,
        dw_fine: float = 0.05,
        parent_factor: int = 4,
        q_max: float = 4.0,
        w_max: float = 3.0,
        e_min: float = DEFAULT_E_LO,
        e_max: float = DEFAULT_E_HI,
        p_cut: float = 0.0,
        margin: float = 1.05,
        n_min: float = 300.0,
        min_log_span: float = 0.25,
        tau_slack: float = 0.03,
        cov_shrinkage: float = 1e-3,
        stratify_by_cc: bool = True,
        stratify_by_channel: bool = True,
        mode: str = "rate_coupled",
        allow_high_e_beyond_9_gev: bool = False,
        device: str | torch.device = "cpu",
    ) -> None:
        self.allow_high_e_beyond_9_gev = bool(allow_high_e_beyond_9_gev)
        self.e_min, self.e_max = _validate_energy_window(
            e_min, e_max, allow_high_e_beyond_9_gev=self.allow_high_e_beyond_9_gev
        )
        if int(k_max) < 3:
            raise ValueError(f"k_max must be >= 3 to constrain Full Born (3D span), got {k_max}")
        self.k_max = int(k_max)
        self.nb = self.k_max + 1
        self.n_constrained_per_cell = self.nb - 3
        self.dq_fine = float(dq_fine)
        self.dw_fine = float(dw_fine)
        self.parent_factor = int(parent_factor)
        self.q_max = float(q_max)
        self.w_max = float(w_max)
        self.p_cut = float(p_cut)
        self.margin = float(margin)
        self.n_min = float(n_min)
        self.min_log_span = float(min_log_span)
        self.tau_slack = float(tau_slack)
        self.cov_shrinkage = float(cov_shrinkage)
        self.stratify_by_cc = bool(stratify_by_cc)
        self.stratify_by_channel = bool(stratify_by_channel)
        self.mode = str(mode).strip().lower()
        if self.mode not in ("rate_coupled", "shape_only"):
            raise ValueError(f"mode must be 'rate_coupled' or 'shape_only', got {mode!r}")
        self.device = torch.device(device)

        E_t = torch.as_tensor(E, dtype=torch.float64, device=self.device).reshape(-1)
        q_t = torch.as_tensor(q_mag, dtype=torch.float64, device=self.device).reshape(-1)
        w_t = torch.as_tensor(omega, dtype=torch.float64, device=self.device).reshape(-1)
        n_ev = int(E_t.numel())
        if q_t.numel() != n_ev or w_t.numel() != n_ev:
            raise ValueError(f"Mismatched lengths: E={n_ev}, q_mag={q_t.numel()}, omega={w_t.numel()}")
        self.n_total_events = n_ev

        # Broadcast metadata
        if isinstance(proj_pdg, (int, np.integer)):
            pdg_t = torch.full((n_ev,), int(proj_pdg), dtype=torch.long, device=self.device)
        else:
            pdg_t = torch.as_tensor(proj_pdg, dtype=torch.long, device=self.device).reshape(-1)
        if isinstance(target_A, (int, np.integer)):
            tA_t = torch.full((n_ev,), int(target_A), dtype=torch.long, device=self.device)
        else:
            tA_t = torch.as_tensor(target_A, dtype=torch.long, device=self.device).reshape(-1)
        if is_cc is None:
            cc_t = torch.ones((n_ev,), dtype=torch.bool, device=self.device)
        elif isinstance(is_cc, (bool, np.bool_)):
            cc_t = torch.full((n_ev,), bool(is_cc), dtype=torch.bool, device=self.device)
        else:
            cc_t = torch.as_tensor(is_cc, dtype=torch.bool, device=self.device).reshape(-1)

        bw_t = (
            torch.ones((n_ev,), dtype=torch.float64, device=self.device)
            if base_weights is None
            else torch.as_tensor(base_weights, dtype=torch.float64, device=self.device).reshape(-1)
        )
        if bool((bw_t < 0).any()):
            raise ValueError("base_weights must be non-negative")

        m_l_t = lepton_mass_from_pdg(pdg_t, cc_t)
        ok_e = (
            torch.isfinite(E_t)
            & torch.isfinite(q_t)
            & torch.isfinite(w_t)
            & torch.isfinite(bw_t)
            & (E_t >= self.e_min)
            & (E_t < self.e_max)
            & (q_t > w_t)
            & (w_t >= 0.0)
            & (q_t < self.q_max)
            & (w_t < self.w_max)
            & (bw_t > 0.0)
        )
        n_valid = int(ok_e.sum().item())
        if n_valid < 2:
            raise ValueError(f"Need at least 2 valid events in [{self.e_min}, {self.e_max}) GeV, got {n_valid}")
        self.n_norm = float(n_valid)
        self.base_weights_full = bw_t.clone()
        self.valid_energy_mask = ok_e

        # Build discrete stratum IDs for channel / CC stratification
        stratum_pdg = pdg_t if self.stratify_by_channel else torch.zeros_like(pdg_t)
        stratum_tA = tA_t if self.stratify_by_channel else torch.zeros_like(tA_t)
        stratum_cc = cc_t.to(torch.long) if self.stratify_by_cc else torch.ones_like(pdg_t)
        # Pack unique strata
        strat_cpu = np.stack(
            [stratum_pdg.cpu().numpy(), stratum_tA.cpu().numpy(), stratum_cc.cpu().numpy()],
            axis=1,
        )
        uniq_strata, strat_inv = np.unique(strat_cpu, axis=0, return_inverse=True)
        strat_id = torch.as_tensor(strat_inv, dtype=torch.long, device=self.device)
        n_strata = int(len(uniq_strata))
        # Per-stratum lepton mass (if not stratified by channel, use event-level lepton mass)
        nq_f = max(1, int(math.ceil(self.q_max / self.dq_fine)))
        nw_f = max(1, int(math.ceil(self.w_max / self.dw_fine)))
        pf = max(1, self.parent_factor)
        dq_c, dw_c = self.dq_fine * pf, self.dw_fine * pf
        nq_c = max(1, int(math.ceil(self.q_max / dq_c)))
        nw_c = max(1, int(math.ceil(self.w_max / dw_c)))

        iq_f = (q_t / self.dq_fine).floor().long().clamp(0, nq_f - 1)
        iw_f = (w_t.clamp_min(0.0) / self.dw_fine).floor().long().clamp(0, nw_f - 1)
        q_lo_f = iq_f.double() * self.dq_fine
        w_lo_f = iw_f.double() * self.dw_fine
        thr_f = _corner_energy_floor(
            q_lo_f, q_lo_f + self.dq_fine, w_lo_f, w_lo_f + self.dw_fine, m_l_t, self.p_cut, self.e_min
        )
        elo_f = torch.maximum(torch.full_like(thr_f, self.e_min), self.margin * thr_f)
        kf = (strat_id * (nq_f * nw_f)) + iq_f * nw_f + iw_f
        nkf = n_strata * nq_f * nw_f

        open_f = ok_e & (E_t >= elo_f) & (torch.log(torch.tensor(self.e_max, dtype=torch.float64, device=self.device) / elo_f.clamp_min(1e-12)) >= self.min_log_span)
        s1_f = torch.zeros(nkf, dtype=torch.float64, device=self.device).index_add_(0, kf[open_f], bw_t[open_f])
        s2_f = torch.zeros(nkf, dtype=torch.float64, device=self.device).index_add_(0, kf[open_f], bw_t[open_f].square())
        neff_f = s1_f.square() / s2_f.clamp_min(1e-300)
        act_f = neff_f >= self.n_min
        use_f = open_f & act_f[kf]

        # Coarse parent fallback for events not in an active fine cell
        iq_c = (q_t / dq_c).floor().long().clamp(0, nq_c - 1)
        iw_c = (w_t.clamp_min(0.0) / dw_c).floor().long().clamp(0, nw_c - 1)
        q_lo_c = iq_c.double() * dq_c
        w_lo_c = iw_c.double() * dw_c
        thr_c = _corner_energy_floor(
            q_lo_c, torch.minimum(q_lo_c + dq_c, torch.full_like(q_lo_c, self.q_max)),
            w_lo_c, torch.minimum(w_lo_c + dw_c, torch.full_like(w_lo_c, self.w_max)),
            m_l_t, self.p_cut, self.e_min,
        )
        elo_c = torch.maximum(torch.full_like(thr_c, self.e_min), self.margin * thr_c)
        kc = (strat_id * (nq_c * nw_c)) + iq_c * nw_c + iw_c
        nkc = n_strata * nq_c * nw_c

        open_c = ok_e & (~use_f) & (E_t >= elo_c) & (torch.log(torch.tensor(self.e_max, dtype=torch.float64, device=self.device) / elo_c.clamp_min(1e-12)) >= self.min_log_span)
        s1_c = torch.zeros(nkc, dtype=torch.float64, device=self.device).index_add_(0, kc[open_c], bw_t[open_c])
        s2_c = torch.zeros(nkc, dtype=torch.float64, device=self.device).index_add_(0, kc[open_c], bw_t[open_c].square())
        neff_c = s1_c.square() / s2_c.clamp_min(1e-300)
        act_c = neff_c >= self.n_min
        use_c = open_c & act_c[kc]

        # Build candidate cell list and verify flux-span conditioning per cell
        flux_fn = make_flux_fn(flux, e_grid=flux_e_grid, phi_vals=flux_phi)
        self.flux_fn = flux_fn
        gl_u, gl_w = _composite_gl_nodes(n_panels=16, n_order=32)

        # Normalize flux over [e_min, e_max]
        ln_lo_g, ln_hi_g = math.log(self.e_min), math.log(self.e_max)
        e_quad_g = np.exp(0.5 * (ln_lo_g + ln_hi_g) + 0.5 * (ln_hi_g - ln_lo_g) * gl_u)
        z_phi = float(np.sum(gl_w * 0.5 * (ln_hi_g - ln_lo_g) * e_quad_g * flux_fn(e_quad_g)))
        if not (math.isfinite(z_phi) and z_phi > 0.0):
            raise ValueError(f"Flux integrates to non-positive/non-finite value {z_phi} on [{self.e_min}, {self.e_max}]")
        self.flux_integral = z_phi

        # Assign preliminary IDs
        act_f_ids = torch.nonzero(act_f, as_tuple=False).reshape(-1)
        act_c_ids = torch.nonzero(act_c, as_tuple=False).reshape(-1)
        remap_f = torch.full((nkf,), -1, dtype=torch.long, device=self.device)
        remap_f[act_f_ids] = torch.arange(act_f_ids.numel(), device=self.device)
        remap_c = torch.full((nkc,), -1, dtype=torch.long, device=self.device)
        remap_c[act_c_ids] = act_f_ids.numel() + torch.arange(act_c_ids.numel(), device=self.device)

        raw_cell = torch.full((n_ev,), -1, dtype=torch.long, device=self.device)
        raw_cell[use_f] = remap_f[kf[use_f]]
        raw_cell[use_c] = remap_c[kc[use_c]]
        raw_elo = torch.where(use_f, elo_f, elo_c)
        n_cand = int(act_f_ids.numel() + act_c_ids.numel())

        # Compute Legendre polynomials at quadrature nodes once
        P_gl = np.zeros((gl_u.size, self.nb), dtype=np.float64)
        P_gl[:, 0] = 1.0
        P_gl[:, 1] = gl_u
        for k in range(1, self.k_max):
            P_gl[:, k + 1] = ((2 * k + 1) * gl_u * P_gl[:, k] - k * P_gl[:, k - 1]) / float(k + 1)

        # Evaluate each candidate cell, compute analytic D_c, anchor M_0, Sigma_anchor, W_perp, B_map
        kept_indices: list[torch.Tensor] = []
        kept_cell_ids: list[torch.Tensor] = []
        dirs_list: list[np.ndarray] = []
        sigma_list: list[np.ndarray] = []
        wperp_list: list[np.ndarray] = []
        bmap_list: list[np.ndarray] = []
        cov_cba_list: list[np.ndarray] = []
        m0_list: list[np.ndarray] = []
        meta_rows: list[tuple[float, float, float, float, int, int, int, float, float, float, tuple[int, int, int, int]]] = []

        # Group candidate event indices once via argsort
        valid_ev = torch.nonzero(raw_cell >= 0, as_tuple=False).reshape(-1)
        if valid_ev.numel() > 0:
            order = torch.argsort(raw_cell[valid_ev], stable=True)
            sorted_ev = valid_ev[order]
            sorted_cid = raw_cell[sorted_ev]
            counts = torch.bincount(sorted_cid, minlength=n_cand)
            offsets = torch.zeros(n_cand + 1, dtype=torch.long, device=self.device)
            offsets[1:] = torch.cumsum(counts, dim=0)
        else:
            sorted_ev = torch.empty(0, dtype=torch.long, device=self.device)
            offsets = torch.zeros(n_cand + 1, dtype=torch.long, device=self.device)

        n_fine_cand = int(act_f_ids.numel())
        for c_raw in range(n_cand):
            s0 = int(offsets[c_raw].item())
            s1 = int(offsets[c_raw + 1].item())
            if s1 <= s0:
                continue
            ev_idx = sorted_ev[s0:s1]
            # Use max event floor in cell so mixed-m_l cells (if unstratified) never under-floor
            c_elo = float(raw_elo[ev_idx].max().item())
            ev_idx = ev_idx[E_t[ev_idx] >= c_elo]
            ev_bw_chk = bw_t[ev_idx]
            w_sum_chk = float(ev_bw_chk.sum().item())
            w_sq_chk = float(ev_bw_chk.square().sum().item())
            neff_chk = (w_sum_chk * w_sum_chk) / max(w_sq_chk, 1e-300)
            if int(ev_idx.numel()) < 2 or neff_chk < self.n_min:
                continue
            delta_ln = math.log(self.e_max / c_elo)
            if delta_ln < self.min_log_span:
                continue

            # Analytic D_ckt [K+1, 3]
            ln_e_gl = math.log(c_elo) + 0.5 * (gl_u + 1.0) * delta_ln
            e_gl = np.exp(ln_e_gl)
            phi_gl = flux_fn(e_gl) / z_phi
            # dE = 0.5 * delta_ln * E * du
            jac = 0.5 * delta_ln * gl_w * phi_gl
            D_c = np.zeros((self.nb, 3), dtype=np.float64)
            for t_pow in range(3):
                wt_t = jac * (e_gl ** (1 - t_pow))
                D_c[:, t_pow] = P_gl.T @ wt_t
            # Ensure D_c has well-conditioned rank 3 on the flux support
            col_norms = np.linalg.norm(D_c, axis=0)
            if np.any(col_norms <= 1e-14):
                continue
            sv_d = np.linalg.svd(D_c / col_norms[None, :], compute_uv=False)
            if sv_d[-1] / max(sv_d[0], 1e-30) < 1e-7:
                continue

            # Compute event Legendre design matrix & unweighted anchor covariance
            ev_E = E_t[ev_idx]
            ev_bw = bw_t[ev_idx]
            u_ev = 2.0 * (torch.log(ev_E) - math.log(c_elo)) / delta_ln - 1.0
            u_ev = u_ev.clamp(-1.0, 1.0)
            X_ev = legendre_poly(u_ev, self.k_max)  # [m, K+1]
            wX = ev_bw[:, None] * X_ev
            M0_c = (wX.sum(dim=0) / self.n_norm).cpu().numpy()
            S2_c = ((wX.T @ wX) / (self.n_norm * (self.n_norm - 1.0))).cpu().numpy()
            # Exact Bessel-corrected fixed-N covariance: (sum Y_i Y_i^T - N M0 M0^T) / (N (N - 1))
            # = S2_c - (1 / (N - 1)) * M0 M0^T
            Sigma_mc = S2_c - (1.0 / (self.n_norm - 1.0)) * np.outer(M0_c, M0_c)
            Sigma_mc = 0.5 * (Sigma_mc + Sigma_mc.T)

            # Optional tau_slack: slow-tilt (ln E - <ln E>_c) remainder outside span(D_c)
            if self.tau_slack > 0.0:
                lE_ev = torch.log(ev_E)
                mlE = (ev_bw * lE_ev).sum() / ev_bw.sum().clamp_min(1e-300)
                t_vec = ((ev_bw * (lE_ev - mlE))[:, None] * X_ev).sum(dim=0).cpu().numpy() / self.n_norm
                # Project off D_c (unweighted)
                coef_t, *_ = np.linalg.lstsq(D_c, t_vec, rcond=None)
                t_perp = t_vec - D_c @ coef_t
                Sigma_c = Sigma_mc + (self.tau_slack ** 2) * np.outer(t_perp, t_perp)
            else:
                Sigma_c = Sigma_mc.copy()

            # Mild relative eigenvalue shrinkage for guaranteed SPD conditioning
            evals, evecs = np.linalg.eigh(0.5 * (Sigma_c + Sigma_c.T))
            max_ev = max(float(evals[-1]), 1e-300)
            if max_ev <= 1e-290:
                continue
            floor_ev = max(self.cov_shrinkage * max_ev, 1e-14 * max_ev)
            evals_reg = np.maximum(evals, floor_ev)
            Sigma_reg = (evecs * evals_reg[None, :]) @ evecs.T
            Sigma_inv_half = (evecs * (1.0 / np.sqrt(evals_reg))[None, :]) @ evecs.T
            Sigma_inv = (evecs * (1.0 / evals_reg)[None, :]) @ evecs.T

            # Whitened span: D_tilde = Sigma^{-1/2} D_c -> full QR gives orthonormal Q = [Q_born (3), Q_perp (K-2)]
            D_tilde = Sigma_inv_half @ D_c
            Q_full, R_full = np.linalg.qr(D_tilde, mode="complete")
            # Check rank of R_full[:3, :3]
            sv_r = np.linalg.svd(R_full[:3, :3], compute_uv=False)
            if sv_r[-1] / max(sv_r[0], 1e-30) < 1e-8:
                continue
            Q_perp = Q_full[:, 3:]  # [K+1, K-2]
            W_perp = Q_perp.T @ Sigma_inv_half  # [K-2, K+1]

            # Exact GLS coefficient map B_map = (D^T Sigma^{-1} D)^{-1} D^T Sigma^{-1}
            gram = D_tilde.T @ D_tilde  # [3, 3]
            cov_cba_c = np.linalg.inv(0.5 * (gram + gram.T))
            B_map_c = cov_cba_c @ (D_c.T @ Sigma_inv)  # [3, K+1]

            # Cell metadata (weighted means)
            w_sum = float(ev_bw.sum().item())
            w_sq = float(ev_bw.square().sum().item())
            n_eff_c = (w_sum * w_sum) / max(w_sq, 1e-300)
            q_mean = float((ev_bw * q_t[ev_idx]).sum().item() / max(w_sum, 1e-300))
            w_mean = float((ev_bw * w_t[ev_idx]).sum().item() / max(w_sum, 1e-300))
            ml_mean = float((ev_bw * m_l_t[ev_idx]).sum().item() / max(w_sum, 1e-300))
            pdg_c = int(pdg_t[ev_idx[0]].item())
            tA_c = int(tA_t[ev_idx[0]].item())
            cc_c = int(cc_t[ev_idx[0]].item())
            eta_c = float(helicity_sign_from_pdg(pdg_c))
            if c_raw < n_fine_cand:
                key_raw = int(act_f_ids[c_raw].item())
                rem = key_raw % (nq_f * nw_f)
                cell_key = (0, rem // nw_f, rem % nw_f, cc_c)  # (level=0 fine, iq, iw, is_cc)
            else:
                key_raw = int(act_c_ids[c_raw - n_fine_cand].item())
                rem = key_raw % (nq_c * nw_c)
                cell_key = (1, rem // nw_c, rem % nw_c, cc_c)  # (level=1 coarse, iq, iw, is_cc)

            c_new = len(dirs_list)
            kept_indices.append(ev_idx)
            kept_cell_ids.append(torch.full_like(ev_idx, c_new))
            dirs_list.append(D_c)
            sigma_list.append(Sigma_reg)
            wperp_list.append(W_perp)
            bmap_list.append(B_map_c)
            cov_cba_list.append(cov_cba_c)
            m0_list.append(M0_c)
            meta_rows.append((q_mean, w_mean, ml_mean, eta_c, pdg_c, tA_c, cc_c, c_elo, w_sum, n_eff_c, cell_key))

        self.n_cells = len(dirs_list)
        self.dof = self.n_cells * self.n_constrained_per_cell
        if self.n_cells == 0:
            self.idx = torch.empty(0, dtype=torch.long, device=self.device)
            self.cell_of_idx = torch.empty(0, dtype=torch.long, device=self.device)
            self.u_i = torch.empty(0, dtype=torch.float64, device=self.device)
            self.X_i = torch.empty((0, self.nb), dtype=torch.float64, device=self.device)
            self.dirs = torch.empty((0, self.nb, 3), dtype=torch.float64, device=self.device)
            self.Sigma_anchor = torch.empty((0, self.nb, self.nb), dtype=torch.float64, device=self.device)
            self.W_perp = torch.empty((0, self.n_constrained_per_cell, self.nb), dtype=torch.float64, device=self.device)
            self.B_map = torch.empty((0, 3, self.nb), dtype=torch.float64, device=self.device)
            self.cov_cba = torch.empty((0, 3, 3), dtype=torch.float64, device=self.device)
            self.M_anchor = torch.empty((0, self.nb), dtype=torch.float64, device=self.device)
            self.cell_mass_anchor = torch.empty(0, dtype=torch.float64, device=self.device)
            self.cell_q = torch.empty(0, dtype=torch.float64, device=self.device)
            self.cell_w = torch.empty(0, dtype=torch.float64, device=self.device)
            self.cell_m_l = torch.empty(0, dtype=torch.float64, device=self.device)
            self.cell_eta = torch.empty(0, dtype=torch.float64, device=self.device)
            self.cell_proj_pdg = torch.empty(0, dtype=torch.long, device=self.device)
            self.cell_target_A = torch.empty(0, dtype=torch.long, device=self.device)
            self.cell_is_cc = torch.empty(0, dtype=torch.bool, device=self.device)
            self.cell_e_lo = torch.empty(0, dtype=torch.float64, device=self.device)
            self.cell_counts = torch.empty(0, dtype=torch.float64, device=self.device)
            self.cell_n_eff = torch.empty(0, dtype=torch.float64, device=self.device)
            self.cell_keys: list[tuple[int, int, int, int]] = []
            self.E_of_idx = torch.empty(0, dtype=torch.float64, device=self.device)
            return

        self.idx = torch.cat(kept_indices, dim=0)
        self.cell_of_idx = torch.cat(kept_cell_ids, dim=0)
        self.dirs = torch.as_tensor(np.stack(dirs_list, axis=0), dtype=torch.float64, device=self.device)
        self.Sigma_anchor = torch.as_tensor(np.stack(sigma_list, axis=0), dtype=torch.float64, device=self.device)
        self.W_perp = torch.as_tensor(np.stack(wperp_list, axis=0), dtype=torch.float64, device=self.device)
        self.B_map = torch.as_tensor(np.stack(bmap_list, axis=0), dtype=torch.float64, device=self.device)
        self.cov_cba = torch.as_tensor(np.stack(cov_cba_list, axis=0), dtype=torch.float64, device=self.device)
        self.M_anchor = torch.as_tensor(np.stack(m0_list, axis=0), dtype=torch.float64, device=self.device)

        self.cell_q = torch.tensor([r[0] for r in meta_rows], dtype=torch.float64, device=self.device)
        self.cell_w = torch.tensor([r[1] for r in meta_rows], dtype=torch.float64, device=self.device)
        self.cell_m_l = torch.tensor([r[2] for r in meta_rows], dtype=torch.float64, device=self.device)
        self.cell_eta = torch.tensor([r[3] for r in meta_rows], dtype=torch.float64, device=self.device)
        self.cell_proj_pdg = torch.tensor([r[4] for r in meta_rows], dtype=torch.long, device=self.device)
        self.cell_target_A = torch.tensor([r[5] for r in meta_rows], dtype=torch.long, device=self.device)
        self.cell_is_cc = torch.tensor([bool(r[6]) for r in meta_rows], dtype=torch.bool, device=self.device)
        self.cell_e_lo = torch.tensor([r[7] for r in meta_rows], dtype=torch.float64, device=self.device)
        self.cell_counts = torch.tensor([r[8] for r in meta_rows], dtype=torch.float64, device=self.device)
        self.cell_n_eff = torch.tensor([r[9] for r in meta_rows], dtype=torch.float64, device=self.device)
        self.cell_keys = [r[10] for r in meta_rows]

        # Precompute per-included-event u_i and Legendre polynomials X_i
        self.E_of_idx = E_t[self.idx]
        elo_ev = self.cell_e_lo[self.cell_of_idx]
        delta_ev = torch.log(torch.tensor(self.e_max, dtype=torch.float64, device=self.device) / elo_ev)
        self.u_i = (2.0 * (torch.log(self.E_of_idx) - torch.log(elo_ev)) / delta_ev - 1.0).clamp(-1.0, 1.0)
        self.X_i = legendre_poly(self.u_i, self.k_max)  # [N_in, K+1]
        # Compute M_anchor using the exact same torch summation order as moments() so paired
        # residuals at anchor weights vanish identically to machine zero across all fluxes.
        self.M_anchor = self.moments(None, normalize_cell_mass=False).detach()
        self.cell_mass_anchor = self.M_anchor[:, 0].detach().clone()

    def moments(
        self,
        event_weights: torch.Tensor | None = None,
        *,
        normalize_cell_mass: bool = True,
    ) -> torch.Tensor:
        """Differentiable Legendre moments `M_{ck}` of shape `[n_cells, k_max + 1]`.

        When `normalize_cell_mass=True` (default), rescales each cell to its fixed anchor mass:
            hat_M_{ck}(w) = m_{c,0} * (sum_{i in c} w_i P_k(u_i)) / (sum_{i in c} w_i),
        which eliminates fixed-covariance mass-shrinkage gaming (0-homogeneous per cell, exact
        per-cell zero-sum gradients, and unchanged exact `W_perp` / cone-boundary covariance!)
        while preserving full energy-dependent rate-shape coupling inside every cell.
        Pass `normalize_cell_mass=False` when absolute cross-cell or cross-channel amplitudes
        are compared (e.g. LFU or charge-symmetry across channels).
        """
        if self.n_cells == 0:
            return torch.empty((0, self.nb), dtype=torch.float64, device=self.device)
        w = self.base_weights_full if event_weights is None else event_weights.to(device=self.device, dtype=torch.float64)
        if w.numel() != self.n_total_events:
            raise ValueError(f"Expected event_weights of length {self.n_total_events}, got {w.numel()}")
        w_in = w[self.idx]
        M = torch.zeros((self.n_cells, self.nb), dtype=torch.float64, device=self.device)
        M = M.index_add(0, self.cell_of_idx, w_in[:, None] * self.X_i)
        M = M / self.n_norm
        if normalize_cell_mass:
            m_cur = M[:, 0].clamp_min(1e-30)
            M = M * (self.cell_mass_anchor / m_cur).unsqueeze(-1)
        return M

    def whitened_residual(
        self,
        event_weights: torch.Tensor | None = None,
        *,
        residual_mode: str = "unpaired",
        normalize_cell_mass: bool = True,
    ) -> torch.Tensor:
        """Whitened constrained Born residual `z_perp` of shape `[n_cells * (k_max - 2)]`.

        - `residual_mode="unpaired"`: `W_perp @ M(w)` (exact for fresh-draw certificates & anchor-free checks).
        - `residual_mode="paired"`:   `W_perp @ (M(w) - M_anchor)` (identically 0 at anchor weights).
        - `normalize_cell_mass=True`: scale-invariant per cell (eliminates high-E mass-shrinkage gaming).
        """
        if self.n_cells == 0:
            return torch.empty((0,), dtype=torch.float64, device=self.device)
        rm = str(residual_mode).strip().lower()
        if rm not in ("unpaired", "paired"):
            raise ValueError(f"residual_mode must be 'unpaired' or 'paired', got {residual_mode!r}")
        M = self.moments(event_weights, normalize_cell_mass=normalize_cell_mass)
        if rm == "paired":
            M = M - self.M_anchor
        z = torch.einsum("ckj,cj->ck", self.W_perp, M)
        return z.reshape(-1)

    def extract_cba(
        self,
        event_weights: torch.Tensor | None = None,
        *,
        normalize_cell_mass: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract exact GLS Born coefficients `(C_c, B_c, A_c)` `[C, 3]` and anchor covariance `[C, 3, 3]`.

        Defaults to `normalize_cell_mass=False` so cross-channel LFU and Charge-Symmetry checks
        preserve true relative channel amplitudes. Pass `normalize_cell_mass=True` for single-channel
        Positivity Cone penalties to prevent cell mass-shrinkage gaming.
        """
        if self.n_cells == 0:
            return (
                torch.empty((0, 3), dtype=torch.float64, device=self.device),
                torch.empty((0, 3, 3), dtype=torch.float64, device=self.device),
            )
        M = self.moments(event_weights, normalize_cell_mass=normalize_cell_mass)
        cba = torch.einsum("ctk,ck->ct", self.B_map, M)
        return cba, self.cov_cba

    def event_jacobian_weights(
        self,
        grad_z_perp: torch.Tensor,
        event_weights: torch.Tensor | None = None,
        *,
        normalize_cell_mass: bool = False,
    ) -> torch.Tensor:
        """Exact analytical pullback `d(z_perp . grad_z_perp) / d w_i` of shape `[n_total_events]`."""
        out = torch.zeros(self.n_total_events, dtype=torch.float64, device=self.device)
        if self.n_cells == 0:
            return out
        gz = grad_z_perp.to(device=self.device, dtype=torch.float64).reshape(self.n_cells, self.n_constrained_per_cell)
        # d(z_perp . gz)/d M_{cj} = sum_k W_perp[c, k, j] * gz[c, k]
        grad_M = torch.einsum("ckj,ck->cj", self.W_perp, gz)  # [C, K+1]
        if normalize_cell_mass:
            M_raw = self.moments(event_weights, normalize_cell_mass=False)
            m_c = M_raw[:, 0].clamp_min(1e-30)
            X_bar = M_raw / m_c.unsqueeze(-1)
            cid = self.cell_of_idx
            scale_in = self.cell_mass_anchor[cid] / (m_c[cid] * self.n_norm)
            per_in = scale_in * (grad_M[cid] * (self.X_i - X_bar[cid])).sum(dim=-1)
        else:
            per_in = (grad_M[self.cell_of_idx] * self.X_i).sum(dim=-1) / self.n_norm
        return out.index_add(0, self.idx, per_in)

    def diagnose(
        self,
        event_weights: torch.Tensor | None = None,
        *,
        residual_mode: str = "unpaired",
        normalize_cell_mass: bool = True,
    ) -> dict[str, Any]:
        """Full Born diagnostic summary (GLS chi2, excess sigma, per-channel breakdown, CBA)."""
        with torch.no_grad():
            if self.n_cells == 0:
                return dict(
                    chi2=0.0,
                    dof=0,
                    chi2_per_dof=float("nan"),
                    z_excess=0.0,
                    rms_frac_excess=0.0,
                    n_cells=0,
                    n_events_in=0,
                    per_channel={},
                    cba=torch.empty((0, 3), dtype=torch.float64, device=self.device),
                    cov_cba=torch.empty((0, 3, 3), dtype=torch.float64, device=self.device),
                )
            M = self.moments(event_weights, normalize_cell_mass=normalize_cell_mass)
            M_eff = M - self.M_anchor if residual_mode == "paired" else M
            z_cell = torch.einsum("ckj,cj->ck", self.W_perp, M_eff)  # [C, K-2]
            chi2_cell = z_cell.square().sum(dim=-1)  # [C]
            chi2_tot = float(chi2_cell.sum().item())
            dof = int(self.dof)
            chi2_per_dof = chi2_tot / max(dof, 1)
            z_excess = (chi2_tot - dof) / math.sqrt(max(2.0 * dof, 1.0))

            # Fractional residual beyond noise: compare ||M_perp|| to M_0 scale per cell
            cba_m = torch.einsum("ctk,ck->ct", self.B_map, M)
            cba, cov_cba = self.extract_cba(event_weights, normalize_cell_mass=False)
            M_fit = torch.einsum("ckt,ct->ck", self.dirs, cba_m)
            M_perp = M - M_fit
            # Cell energy-integrated scale ~ M[:, 0]
            scale = M[:, 0].abs().clamp_min(1e-12)
            # Noise-subtracted rms fractional violation across cells
            raw_frac2 = (M_perp.square().mean(dim=-1) / scale.square()).mean().item()
            # Expected noise frac^2 from trace(Pi_perp Sigma_anchor) / scale^2
            noise_var = torch.diagonal(self.Sigma_anchor, dim1=-2, dim2=-1).mean(dim=-1)
            noise_frac2 = (noise_var / scale.square()).mean().item()
            rms_frac_excess = math.sqrt(max(raw_frac2 - noise_frac2, 0.0))

            # Per-(proj_pdg, target_A, is_cc) breakdown
            per_channel: dict[str, dict[str, float | int]] = {}
            pdgs = self.cell_proj_pdg.cpu().tolist()
            tAs = self.cell_target_A.cpu().tolist()
            ccs = self.cell_is_cc.cpu().tolist()
            keys_set = sorted(set(zip(pdgs, tAs, ccs)))
            for p_id, a_id, is_c in keys_set:
                mask = (self.cell_proj_pdg == p_id) & (self.cell_target_A == a_id) & (self.cell_is_cc == is_c)
                nc = int(mask.sum().item())
                df_c = nc * self.n_constrained_per_cell
                c2_c = float(chi2_cell[mask].sum().item())
                tag = f"pdg{p_id}_A{a_id}_{'CC' if is_c else 'NC'}"
                per_channel[tag] = dict(
                    n_cells=nc,
                    dof=df_c,
                    chi2=c2_c,
                    chi2_per_dof=c2_c / max(df_c, 1),
                    z_excess=(c2_c - df_c) / math.sqrt(max(2.0 * df_c, 1.0)),
                )

            return dict(
                chi2=chi2_tot,
                dof=dof,
                chi2_per_dof=chi2_per_dof,
                z_excess=z_excess,
                rms_frac_excess=rms_frac_excess,
                n_cells=self.n_cells,
                n_events_in=int(self.idx.numel()),
                per_channel=per_channel,
                cba=cba,
                cov_cba=cov_cba,
            )
