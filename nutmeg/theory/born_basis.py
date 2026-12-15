"""Multi-channel, flux-aware, band-free Full-Born Legendre GLS operator and outer-anchor covariance.

Kinematics helpers, energy floors, flux spectra, and Legendre polynomials live in
``nutmeg.theory.born_cells`` and are re-exported here for full backward compatibility.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Mapping

import numpy as np
import torch

from .born_cells import (
    DEFAULT_E_HI,
    DEFAULT_E_LO,
    HIGH_E_MAX_E_HI,
    M_E_GEV,
    M_MU_GEV,
    M_TAU_GEV,
    MAX_ALLOWED_E_HI,
    _composite_gl_nodes,
    _corner_energy_floor,
    _validate_energy_window,
    compose_born_weights,
    energy_floor,
    helicity_sign_from_pdg,
    legendre_poly,
    lepton_mass_from_pdg,
    make_flux_fn,
)

__all__ = [
    "M_MU_GEV",
    "M_E_GEV",
    "M_TAU_GEV",
    "DEFAULT_E_LO",
    "DEFAULT_E_HI",
    "MAX_ALLOWED_E_HI",
    "HIGH_E_MAX_E_HI",
    "lepton_mass_from_pdg",
    "helicity_sign_from_pdg",
    "energy_floor",
    "make_flux_fn",
    "legendre_poly",
    "compose_born_weights",
    "BornFreeMultiChannel",
]


class BornFreeMultiChannel:
    """Multi-channel, flux-aware, band-free Full-Born Legendre operator with fixed outer-anchor covariance."""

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
        assert isinstance(m_l_t, torch.Tensor)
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

        stratum_pdg = pdg_t if self.stratify_by_channel else torch.zeros_like(pdg_t)
        stratum_tA = tA_t if self.stratify_by_channel else torch.zeros_like(tA_t)
        stratum_cc = cc_t.to(torch.long) if self.stratify_by_cc else torch.ones_like(pdg_t)
        strat_cpu = np.stack(
            [stratum_pdg.cpu().numpy(), stratum_tA.cpu().numpy(), stratum_cc.cpu().numpy()],
            axis=1,
        )
        uniq_strata, strat_inv = np.unique(strat_cpu, axis=0, return_inverse=True)
        strat_id = torch.as_tensor(strat_inv, dtype=torch.long, device=self.device)
        n_strata = int(len(uniq_strata))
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

        open_f = (
            ok_e
            & (E_t >= elo_f)
            & (
                torch.log(torch.tensor(self.e_max, dtype=torch.float64, device=self.device) / elo_f.clamp_min(1e-12))
                >= self.min_log_span
            )
        )
        s1_f = torch.zeros(nkf, dtype=torch.float64, device=self.device).index_add_(0, kf[open_f], bw_t[open_f])
        s2_f = torch.zeros(nkf, dtype=torch.float64, device=self.device).index_add_(
            0, kf[open_f], bw_t[open_f].square()
        )
        neff_f = s1_f.square() / s2_f.clamp_min(1e-300)
        act_f = neff_f >= self.n_min
        use_f = open_f & act_f[kf]

        iq_c = (q_t / dq_c).floor().long().clamp(0, nq_c - 1)
        iw_c = (w_t.clamp_min(0.0) / dw_c).floor().long().clamp(0, nw_c - 1)
        q_lo_c = iq_c.double() * dq_c
        w_lo_c = iw_c.double() * dw_c
        thr_c = _corner_energy_floor(
            q_lo_c,
            torch.minimum(q_lo_c + dq_c, torch.full_like(q_lo_c, self.q_max)),
            w_lo_c,
            torch.minimum(w_lo_c + dw_c, torch.full_like(w_lo_c, self.w_max)),
            m_l_t,
            self.p_cut,
            self.e_min,
        )
        elo_c = torch.maximum(torch.full_like(thr_c, self.e_min), self.margin * thr_c)
        kc = (strat_id * (nq_c * nw_c)) + iq_c * nw_c + iw_c
        nkc = n_strata * nq_c * nw_c

        open_c = (
            ok_e
            & (~use_f)
            & (E_t >= elo_c)
            & (
                torch.log(torch.tensor(self.e_max, dtype=torch.float64, device=self.device) / elo_c.clamp_min(1e-12))
                >= self.min_log_span
            )
        )
        s1_c = torch.zeros(nkc, dtype=torch.float64, device=self.device).index_add_(0, kc[open_c], bw_t[open_c])
        s2_c = torch.zeros(nkc, dtype=torch.float64, device=self.device).index_add_(
            0, kc[open_c], bw_t[open_c].square()
        )
        neff_c = s1_c.square() / s2_c.clamp_min(1e-300)
        act_c = neff_c >= self.n_min
        use_c = open_c & act_c[kc]

        flux_fn = make_flux_fn(flux, e_grid=flux_e_grid, phi_vals=flux_phi)
        self.flux_fn = flux_fn
        gl_u, gl_w = _composite_gl_nodes(n_panels=16, n_order=32)

        ln_lo_g, ln_hi_g = math.log(self.e_min), math.log(self.e_max)
        e_quad_g = np.exp(0.5 * (ln_lo_g + ln_hi_g) + 0.5 * (ln_hi_g - ln_lo_g) * gl_u)
        z_phi = float(np.sum(gl_w * 0.5 * (ln_hi_g - ln_lo_g) * e_quad_g * flux_fn(e_quad_g)))
        if not (math.isfinite(z_phi) and z_phi > 0.0):
            raise ValueError(f"Flux integrates to non-positive/non-finite value {z_phi} on [{self.e_min}, {self.e_max}]")
        self.flux_integral = z_phi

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

        P_gl = np.zeros((gl_u.size, self.nb), dtype=np.float64)
        P_gl[:, 0] = 1.0
        P_gl[:, 1] = gl_u
        for k in range(1, self.k_max):
            P_gl[:, k + 1] = ((2 * k + 1) * gl_u * P_gl[:, k] - k * P_gl[:, k - 1]) / float(k + 1)

        kept_indices: list[torch.Tensor] = []
        kept_cell_ids: list[torch.Tensor] = []
        dirs_list: list[np.ndarray] = []
        sigma_list: list[np.ndarray] = []
        wperp_list: list[np.ndarray] = []
        bmap_list: list[np.ndarray] = []
        cov_cba_list: list[np.ndarray] = []
        m0_list: list[np.ndarray] = []
        meta_rows: list[
            tuple[float, float, float, float, int, int, int, float, float, float, tuple[int, int, int, int]]
        ] = []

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

            ln_e_gl = math.log(c_elo) + 0.5 * (gl_u + 1.0) * delta_ln
            e_gl = np.exp(ln_e_gl)
            phi_gl = flux_fn(e_gl) / z_phi
            jac = 0.5 * delta_ln * gl_w * phi_gl
            D_c = np.zeros((self.nb, 3), dtype=np.float64)
            for t_pow in range(3):
                wt_t = jac * (e_gl ** (1 - t_pow))
                D_c[:, t_pow] = P_gl.T @ wt_t
            col_norms = np.linalg.norm(D_c, axis=0)
            if np.any(col_norms <= 1e-14):
                continue
            sv_d = np.linalg.svd(D_c / col_norms[None, :], compute_uv=False)
            if sv_d[-1] / max(sv_d[0], 1e-30) < 1e-7:
                continue

            ev_E = E_t[ev_idx]
            ev_bw = bw_t[ev_idx]
            u_ev = (2.0 * (torch.log(ev_E) - math.log(c_elo)) / delta_ln - 1.0).clamp(-1.0, 1.0)
            X_ev = legendre_poly(u_ev, self.k_max)
            wX = ev_bw[:, None] * X_ev
            M0_c = (wX.sum(dim=0) / self.n_norm).cpu().numpy()
            S2_c = ((wX.T @ wX) / (self.n_norm * (self.n_norm - 1.0))).cpu().numpy()
            Sigma_mc = S2_c - (1.0 / (self.n_norm - 1.0)) * np.outer(M0_c, M0_c)
            Sigma_mc = 0.5 * (Sigma_mc + Sigma_mc.T)

            if self.tau_slack > 0.0:
                lE_ev = torch.log(ev_E)
                mlE = (ev_bw * lE_ev).sum() / ev_bw.sum().clamp_min(1e-300)
                t_vec = ((ev_bw * (lE_ev - mlE))[:, None] * X_ev).sum(dim=0).cpu().numpy() / self.n_norm
                coef_t, *_ = np.linalg.lstsq(D_c, t_vec, rcond=None)
                t_perp = t_vec - D_c @ coef_t
                Sigma_c = Sigma_mc + (self.tau_slack**2) * np.outer(t_perp, t_perp)
            else:
                Sigma_c = Sigma_mc.copy()

            evals, evecs = np.linalg.eigh(0.5 * (Sigma_c + Sigma_c.T))
            max_ev = max(float(evals[-1]), 1e-300)
            if max_ev <= 1e-290:
                continue
            floor_ev = max(self.cov_shrinkage * max_ev, 1e-14 * max_ev)
            evals_reg = np.maximum(evals, floor_ev)
            Sigma_reg = (evecs * evals_reg[None, :]) @ evecs.T
            Sigma_inv_half = (evecs * (1.0 / np.sqrt(evals_reg))[None, :]) @ evecs.T
            Sigma_inv = (evecs * (1.0 / evals_reg)[None, :]) @ evecs.T

            D_tilde = Sigma_inv_half @ D_c
            Q_full, R_full = np.linalg.qr(D_tilde, mode="complete")
            sv_r = np.linalg.svd(R_full[:3, :3], compute_uv=False)
            if sv_r[-1] / max(sv_r[0], 1e-30) < 1e-8:
                continue
            Q_perp = Q_full[:, 3:]
            W_perp = Q_perp.T @ Sigma_inv_half

            gram = D_tilde.T @ D_tilde
            cov_cba_c = np.linalg.inv(0.5 * (gram + gram.T))
            B_map_c = cov_cba_c @ (D_c.T @ Sigma_inv)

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
                cell_key = (0, rem // nw_f, rem % nw_f, cc_c)
            else:
                key_raw = int(act_c_ids[c_raw - n_fine_cand].item())
                rem = key_raw % (nq_c * nw_c)
                cell_key = (1, rem // nw_c, rem % nw_c, cc_c)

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
            self._init_empty_cells()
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
        self.cell_keys: list[tuple[int, int, int, int]] = [r[10] for r in meta_rows]

        self.E_of_idx = E_t[self.idx]
        elo_ev = self.cell_e_lo[self.cell_of_idx]
        delta_ev = torch.log(torch.tensor(self.e_max, dtype=torch.float64, device=self.device) / elo_ev)
        self.u_i = (2.0 * (torch.log(self.E_of_idx) - torch.log(elo_ev)) / delta_ev - 1.0).clamp(-1.0, 1.0)
        self.X_i = legendre_poly(self.u_i, self.k_max)
        self.M_anchor = self.moments(None, normalize_cell_mass=False).detach()
        self.cell_mass_anchor = self.M_anchor[:, 0].detach().clone()

    def _init_empty_cells(self) -> None:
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
        self.cell_keys = []
        self.E_of_idx = torch.empty(0, dtype=torch.float64, device=self.device)

    def moments(
        self,
        event_weights: torch.Tensor | None = None,
        *,
        normalize_cell_mass: bool = True,
    ) -> torch.Tensor:
        """Differentiable Legendre moments `M_{ck}` of shape `[n_cells, k_max + 1]`."""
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
        """Whitened constrained Born residual `z_perp` of shape `[n_cells * (k_max - 2)]`."""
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
        """Extract exact GLS Born coefficients `(C_c, B_c, A_c)` `[C, 3]` and anchor covariance `[C, 3, 3]`."""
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
        grad_M = torch.einsum("ckj,ck->cj", self.W_perp, gz)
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
            z_cell = torch.einsum("ckj,cj->ck", self.W_perp, M_eff)
            chi2_cell = z_cell.square().sum(dim=-1)
            chi2_tot = float(chi2_cell.sum().item())
            dof = int(self.dof)
            chi2_per_dof = chi2_tot / max(dof, 1)
            z_excess = (chi2_tot - dof) / math.sqrt(max(2.0 * dof, 1.0))

            cba_m = torch.einsum("ctk,ck->ct", self.B_map, M)
            cba, cov_cba = self.extract_cba(event_weights, normalize_cell_mass=False)
            M_fit = torch.einsum("ckt,ct->ck", self.dirs, cba_m)
            M_perp = M - M_fit
            scale = M[:, 0].abs().clamp_min(1e-12)
            raw_frac2 = (M_perp.square().mean(dim=-1) / scale.square()).mean().item()
            noise_var = torch.diagonal(self.Sigma_anchor, dim1=-2, dim2=-1).mean(dim=-1)
            noise_frac2 = (noise_var / scale.square()).mean().item()
            rms_frac_excess = math.sqrt(max(raw_frac2 - noise_frac2, 0.0))

            per_channel: dict[str, dict[str, float | int]] = {}
            pdgs = self.cell_proj_pdg.cpu().tolist()
            tAs = self.cell_target_A.cpu().tolist()
            ccs = self.cell_is_cc.cpu().tolist()
            for p_id, a_id, is_c in sorted(set(zip(pdgs, tAs, ccs))):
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
