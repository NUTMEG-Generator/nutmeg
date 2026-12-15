"""Soft Scattering-Theory Adaptation Layer for ``nutmeg.adapt`` & ``nutmeg.m2``."""
from __future__ import annotations

import argparse
import inspect
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.optimize import minimize

from . import _theory_ops as _ops
from ._theory_ops import (
    _SLOT_KEYS,
    ENERGY_SUPPORT_HARD_MAX_GEV,
    M_ELECTRON_GEV,
    M_MUON_GEV,
    M_NEUTRON_GEV,
    M_NUCLEON_GEV,
    M_PION_0_GEV,
    M_PION_CH_GEV,
    M_PROTON_GEV,
    BornCellGeometry,
    ChannelPhysicsSpec,
    FluxSpec,
    HadronOrthogonalizer,
    build_born_cell_geometry,
    build_ce_cell_ids,
    compose_pool_event_weights,
    compute_within_cell_logw_sd,
    enforce_energy_support,
    evaluate_azimuthal_n3_penalty,
    evaluate_born_and_cone_on_weights,
    evaluate_hadron_preservation_scorecard,
    evaluate_multichan_pair_priors,
    extract_multichan_kinematics,
    get_channel_physics_spec,
    make_broadband_flat_external_flux,
    sample_channel_events_for_theory,
    uniformize_event_weights_within_cells,
)

_build_cone_supporting_facets = _ops._build_cone_supporting_facets
_exact_finite_ml_cone_margins_and_grads = _ops._exact_finite_ml_cone_margins_and_grads
_pair_cell_operator = _ops._pair_cell_operator


@dataclass(frozen=True)
class TheoryRecipeSpec:
    """Serializable specification of a soft theory-penalty adaptation recipe."""

    name: str
    short_id: str
    description: str
    born_mode: str = "none"
    use_cone: bool = False
    use_lfu: bool = False
    use_charge_sym: bool = False
    use_az_n3: bool = False
    gradient_routing: str = "full"
    loss_shape: str = "quadratic"
    lam_born: float = 0.0
    lam_cone: float = 0.0
    lam_lfu: float = 0.0
    lam_charge: float = 0.0
    lam_az: float = 0.0
    k_max_legendre: int = 6
    huber_delta: float = 3.0
    born_deadzone_tau: float = 0.0
    pair_anchor_diff: bool = False
    cone_margin: float = 0.0
    al_budget_z: float = 2.0
    al_rho: float = 1.0
    al_outer_iters: int = 1
    hadron_orth_mode: str = "soft_fisher"
    hadron_orth_tau: float = 0.50
    scale_by_dof: bool = True
    use_fresh_anchor_cov: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def with_overrides(self, **kwargs: Any) -> "TheoryRecipeSpec":
        d = asdict(self)
        for k, v in kwargs.items():
            if k not in d:
                raise KeyError(f"Unknown TheoryRecipeSpec field {k!r}")
            d[k] = v
        return TheoryRecipeSpec(**d)


RECIPE_REGISTRY: Dict[str, TheoryRecipeSpec] = {
    "R0_unconstrained": TheoryRecipeSpec("R0_unconstrained", "R0", "Unconstrained baseline (112D).", born_mode="none"),
    "R1_shape_only_born": TheoryRecipeSpec("R1_shape_only_born", "R1", "Shape-only Full Born control.", born_mode="shape_only", lam_born=1.0),
    "R2_rate_coupled_born": TheoryRecipeSpec("R2_rate_coupled_born", "R2", "Rate-coupled Full Born with fresh-draw Sigma_Born.", born_mode="rate_coupled", lam_born=1.0),
    "R3_positivity_cone": TheoryRecipeSpec("R3_positivity_cone", "R3", "Fixed-Phi Helicity Positivity Cone one-sided hinge only.", born_mode="rate_coupled", use_cone=True, lam_born=0.0, lam_cone=1.0),
    "R4_born_plus_cone": TheoryRecipeSpec("R4_born_plus_cone", "R4", "Joint Rate-coupled Full Born + Helicity Positivity Cone.", born_mode="rate_coupled", use_cone=True, lam_born=1.0, lam_cone=1.0),
    "R5_decoupled_born_cone": TheoryRecipeSpec("R5_decoupled_born_cone", "R5", "Parameter-decoupled Born + Cone on (z', C, theta_rate).", born_mode="rate_coupled", use_cone=True, gradient_routing="decoupled_z_c_rate", lam_born=1.0, lam_cone=1.0),
    "R6_hadron_orth_born_cone": TheoryRecipeSpec("R6_hadron_orth_born_cone", "R6", "Within-cell hadron-orthogonalized Born + Cone.", born_mode="rate_coupled", use_cone=True, gradient_routing="hadron_orth", lam_born=1.0, lam_cone=1.0, hadron_orth_mode="hard_proj", hadron_orth_tau=0.85),
    "R7_robust_huber_al_born_cone": TheoryRecipeSpec("R7_robust_huber_al_born_cone", "R7", "Robust Huber + Augmented-Lagrangian Born + Cone.", born_mode="rate_coupled", use_cone=True, gradient_routing="hadron_orth", hadron_orth_mode="hard_proj", hadron_orth_tau=0.85, loss_shape="augmented_lagrangian", lam_born=1.0, lam_cone=1.0, huber_delta=3.0, al_budget_z=2.0, al_rho=0.5, al_outer_iters=3),
    "R8_multichan_full_theory": TheoryRecipeSpec("R8_multichan_full_theory", "R8", "Multi-channel Born + Cone + LFU + Charge Symmetry (hadron-orth).", born_mode="rate_coupled", use_cone=True, use_lfu=True, use_charge_sym=True, gradient_routing="hadron_orth", hadron_orth_mode="hard_proj", hadron_orth_tau=0.85, loss_shape="huber", lam_born=1.0, lam_cone=1.0, lam_lfu=1.0, lam_charge=1.0, huber_delta=3.5),
    "R9_anchored_multichan": TheoryRecipeSpec("R9_anchored_multichan", "R9", "Unpaired Born + Cone + anchor-paired LFU/CSym + hadron-orth.", born_mode="rate_coupled", use_cone=True, use_lfu=True, use_charge_sym=True, pair_anchor_diff=True, gradient_routing="hadron_orth", hadron_orth_mode="hard_proj", hadron_orth_tau=0.85, loss_shape="huber", lam_born=1.0, lam_cone=1.0, lam_lfu=1.0, lam_charge=1.0, huber_delta=3.5),
    "R9_full_anchored_multichan": TheoryRecipeSpec("R9_full_anchored_multichan", "R9_full", "Conservative full-routing anchored Born + Cone + LFU/CSym.", born_mode="rate_coupled", use_cone=True, use_lfu=True, use_charge_sym=True, pair_anchor_diff=True, gradient_routing="full", loss_shape="huber", lam_born=1.0, lam_cone=1.0, lam_lfu=1.0, lam_charge=1.0, huber_delta=3.5),
    "R10_deadzone_anchored_theory": TheoryRecipeSpec("R10_deadzone_anchored_theory", "R10", "Dead-zone Huber Born (tau=0.75) + Cone + anchored LFU/CSym + hadron-orth.", born_mode="rate_coupled", use_cone=True, use_lfu=True, use_charge_sym=True, pair_anchor_diff=True, gradient_routing="hadron_orth", hadron_orth_mode="hard_proj", hadron_orth_tau=0.85, loss_shape="deadzone_huber", lam_born=1.0, lam_cone=1.0, lam_lfu=1.0, lam_charge=1.0, huber_delta=3.0, born_deadzone_tau=0.75),
    "R10_full_deadzone_anchored": TheoryRecipeSpec("R10_full_deadzone_anchored", "R10_full", "Conservative full-routing dead-zone Huber Born (tau=0.75) + Cone + anchored LFU/CSym.", born_mode="rate_coupled", use_cone=True, use_lfu=True, use_charge_sym=True, pair_anchor_diff=True, gradient_routing="full", loss_shape="deadzone_huber", lam_born=1.0, lam_cone=1.0, lam_lfu=1.0, lam_charge=1.0, huber_delta=3.0, born_deadzone_tau=0.75),
}
_SHORT_TO_NAME: Dict[str, str] = {spec.short_id: name for name, spec in RECIPE_REGISTRY.items()}


def list_recipes() -> List[str]:
    return list(RECIPE_REGISTRY.keys())


def get_recipe(name_or_id: str, **overrides: Any) -> TheoryRecipeSpec:
    key = _SHORT_TO_NAME.get(str(name_or_id).strip(), str(name_or_id).strip())
    if key not in RECIPE_REGISTRY:
        raise KeyError(f"Unknown recipe {name_or_id!r}; expected one of {list_recipes()} or R0..R10")
    return RECIPE_REGISTRY[key].with_overrides(**overrides) if overrides else RECIPE_REGISTRY[key]


def _iter_active_channel_pairs(
    active_channels: Sequence[str], specs_by_ch: Mapping[str, ChannelPhysicsSpec], recipe: TheoryRecipeSpec
) -> Iterator[Tuple[str, str, str, float, str]]:
    if not ((recipe.use_lfu and recipe.lam_lfu > 0.0) or (recipe.use_charge_sym and recipe.lam_charge > 0.0)):
        return
    pair_shape = recipe.loss_shape if recipe.loss_shape not in ("augmented_lagrangian", "deadzone_huber") else "huber"
    active_set, seen = set(active_channels), set()
    for ch in active_channels:
        sp = specs_by_ch[ch]
        for rel, partner, lam_r, act_r in (("lfu", sp.lfu_partner, recipe.lam_lfu, recipe.use_lfu), ("charge_sym", sp.charge_partner, recipe.lam_charge, recipe.use_charge_sym)):
            if act_r and lam_r > 0.0 and partner is not None and partner in active_set:
                pk = (rel, tuple(sorted((ch, partner))))
                if pk not in seen:
                    seen.add(pk)
                    yield rel, ch, partner, float(lam_r), pair_shape


@dataclass
class RateShapeExperimentTarget:
    """Rate-shape or shape-only experimental target defined on an event pool."""

    name: str
    channel: str
    y_data: np.ndarray
    w_metric: np.ndarray
    b_ind: np.ndarray
    m_proj: Optional[np.ndarray] = None
    observable_mode: str = "rate_shape"
    cov_exact: Optional[np.ndarray] = None
    weight_in_fit: float = 1.0

    @property
    def n_obs(self) -> int:
        return int(self.y_data.size)

    def project(self, raw_vec: np.ndarray) -> np.ndarray:
        return raw_vec if self.m_proj is None else (self.m_proj @ raw_vec)

    def project_transpose(self, obs_vec: np.ndarray) -> np.ndarray:
        return obs_vec if self.m_proj is None else (self.m_proj.T @ obs_vec)


@dataclass
class TangentChannelBank:
    """Event bank + 112-D tangent scores + rate-spline basis for one channel."""

    channel: str
    psi: np.ndarray
    w0: np.ndarray
    kin: Dict[str, np.ndarray]
    flux: FluxSpec
    sigma_tot_anchor: float = 1.0
    rate_basis: Optional[np.ndarray] = None
    rate_prior_prec: Optional[np.ndarray] = None
    n_z: int = 16
    n_c: int = 32
    n_k: int = 64
    born_geom: Optional[BornCellGeometry] = None
    ce_ids: Optional[np.ndarray] = None
    hadron_orth: Optional[HadronOrthogonalizer] = None

    def __post_init__(self) -> None:
        self.psi = np.ascontiguousarray(self.psi, dtype=np.float64)
        self.w0 = np.maximum(np.asarray(self.w0, dtype=np.float64).reshape(-1), 0.0)
        self.w0 = self.w0 / max(float(np.sum(self.w0)), 1e-300)
        if self.ce_ids is None:
            self.ce_ids = build_ce_cell_ids(self.kin["q_mag"], self.kin["omega"], self.kin["has_cc"], self.kin["e_nu"], e_lo=self.flux.e_lo, e_hi=self.flux.e_hi, allow_high_e=bool(getattr(self.flux, "allow_high_e", False)))

    @property
    def spec(self) -> ChannelPhysicsSpec:
        return get_channel_physics_spec(self.channel)

    @property
    def n_ev(self) -> int:
        return int(self.psi.shape[0])

    @property
    def k_tan(self) -> int:
        return int(self.psi.shape[1])

    @property
    def k_rate(self) -> int:
        return 0 if self.rate_basis is None else int(self.rate_basis.shape[1])

    def ensure_born_geom(self, *, k_max: int = 6, min_cell_events: int = 150, **kwargs: Any) -> BornCellGeometry:
        if self.born_geom is None or self.born_geom.k_max != int(k_max):
            self.born_geom = build_born_cell_geometry(self.kin, self.channel, self.flux, w0=self.w0, sigma_tot_anchor=self.sigma_tot_anchor, k_max=int(k_max), min_cell_events=int(min_cell_events), **kwargs)
        return self.born_geom

    def ensure_hadron_orth(self, *, mode: str = "soft_fisher", hard_tau: float = 0.50) -> HadronOrthogonalizer:
        k_slice = slice(min(self.n_z + self.n_c, self.k_tan), self.k_tan)
        if self.hadron_orth is None or self.hadron_orth.mode != mode or abs(self.hadron_orth.hard_tau - float(hard_tau)) > 1e-9:
            assert self.ce_ids is not None
            self.hadron_orth = HadronOrthogonalizer.from_scores(self.psi, self.w0, self.ce_ids, k_slice, mode=mode, hard_tau=hard_tau)
        return self.hadron_orth


def build_default_log_e_rate_basis(e_nu: np.ndarray, *, n_knots: int = 5, e_lo: float = 0.11, e_hi: float = ENERGY_SUPPORT_HARD_MAX_GEV) -> Tuple[np.ndarray, np.ndarray]:
    e = np.clip(np.asarray(e_nu, dtype=np.float64), e_lo, e_hi)
    P = _ops._legendre_poly_np(2.0 * (np.log(e) - math.log(e_lo)) / max(math.log(e_hi) - math.log(e_lo), 1e-6) - 1.0, max(int(n_knots) - 1, 0))
    B = np.empty_like(P)
    B[:, 0] = 1.0
    for j in range(1, P.shape[1]):
        col = P[:, j] - float(np.mean(P[:, j]))
        B[:, j] = col / max(float(np.std(col)), 1e-8)
    return B, np.diag(np.array([1.0 / (0.35 ** 2)] + [float(j * j) / (0.20 ** 2) for j in range(1, P.shape[1])], dtype=np.float64))


class TheoryConstrained112DSolver:
    """Joint ``(alpha [K_tan], theta_rate [K_rate])`` exponential-tilt solver with R0..R10 theory penalties."""

    def __init__(self, banks: Mapping[str, TangentChannelBank], targets: Sequence[RateShapeExperimentTarget], *, primary_channel: Optional[str] = None, shared_rate_spline: bool = True, lock_norm_offset: bool = False, clip_logw: float = 5.0, lam_kl: float = 200.0, lam_rate_prior: float = 1.0, rate_grad_from_alpha: bool = False):
        if not banks:
            raise ValueError("Need at least one TangentChannelBank")
        self.banks, self.channels = dict(banks), list(banks.keys())
        self.primary_channel = primary_channel or self.channels[0]
        if self.primary_channel not in self.banks:
            raise KeyError(f"primary_channel={self.primary_channel!r} not in banks")
        self.targets = list(targets)
        for t in self.targets:
            if t.channel not in self.banks:
                raise KeyError(f"Target {t.name!r} references unknown channel {t.channel!r}")
        self.k_tan = self.banks[self.primary_channel].k_tan
        for ch, b in self.banks.items():
            if b.k_tan != self.k_tan:
                raise ValueError(f"Channel {ch} has k_tan={b.k_tan}, expected {self.k_tan}")
        self.shared_rate_spline, self.lock_norm_offset = bool(shared_rate_spline), bool(lock_norm_offset)
        self.clip_logw, self.lam_kl, self.lam_rate_prior, self.rate_grad_from_alpha = float(clip_logw), float(lam_kl), float(lam_rate_prior), bool(rate_grad_from_alpha)
        self.rate_slices: Dict[str, slice] = {}
        off = self.k_tan
        if self.shared_rate_spline:
            k_r = self.banks[self.primary_channel].k_rate
            for ch in self.channels:
                self.rate_slices[ch] = slice(off, off + k_r)
            off += k_r
        else:
            for ch in self.channels:
                k_r = self.banks[ch].k_rate
                self.rate_slices[ch] = slice(off, off + k_r)
                off += k_r
        self.dim_total, self.n_data_dof = off, max(int(sum(t.n_obs for t in self.targets)), 1)

    def unpack_eta(self, eta: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        e = np.asarray(eta, dtype=np.float64).reshape(self.dim_total)
        th_map: Dict[str, np.ndarray] = {}
        for ch in self.channels:
            th = e[self.rate_slices[ch]].copy()
            if self.lock_norm_offset and th.size > 0:
                th[0] = 0.0
            th_map[ch] = th
        return e[: self.k_tan], th_map

    def eval_channel_state(self, ch: str, alpha: np.ndarray, theta_rate: np.ndarray) -> Dict[str, Any]:
        bank = self.banks[ch]
        eta_alpha = bank.psi @ alpha
        if bank.rate_basis is not None and theta_rate.size > 0:
            th_eff = theta_rate.copy()
            if self.lock_norm_offset:
                th_eff[0] = 0.0
            delta_rate = bank.rate_basis @ th_eff
            dr_clip = np.clip(delta_rate, -self.clip_logw, self.clip_logw)
            dr_max = float(np.max(dr_clip))
            w_dr = bank.w0 * np.exp(dr_clip - dr_max)
            sum_w_dr = max(float(np.sum(w_dr)), 1e-300)
            log_sigma_ratio = dr_max + math.log(sum_w_dr)
            d_log_sig_dth = ((w_dr / sum_w_dr) * ((delta_rate > -self.clip_logw) & (delta_rate < self.clip_logw))) @ bank.rate_basis
            if self.lock_norm_offset:
                d_log_sig_dth[0] = 0.0
            eta_raw = eta_alpha + delta_rate
        else:
            log_sigma_ratio, d_log_sig_dth, eta_raw = 0.0, np.zeros(0, dtype=np.float64), eta_alpha
        active = (eta_raw > -self.clip_logw) & (eta_raw < self.clip_logw)
        eta_c = np.clip(eta_raw, -self.clip_logw, self.clip_logw)
        eta_s = eta_c - float(np.max(eta_c))
        w_unnorm = bank.w0 * np.exp(eta_s)
        z_norm = max(float(np.sum(w_unnorm)), 1e-300)
        w = w_unnorm / z_norm
        kl = float(np.sum(w * (eta_s - math.log(z_norm))))
        ess0, ess = 1.0 / max(float(np.sum(bank.w0 ** 2)), 1e-300), 1.0 / max(float(np.sum(w ** 2)), 1e-300)
        return {"w": w, "active": active, "eta_raw": eta_raw, "kl": max(kl, 0.0), "dkl_deta_raw": (w * (eta_s - float(np.sum(w * eta_s)))) * active, "sigma_tot": float(bank.sigma_tot_anchor * math.exp(log_sigma_ratio)), "log_sigma_ratio": log_sigma_ratio, "d_log_sigma_dth": d_log_sig_dth, "ess_frac": float(ess / max(ess0, 1e-12))}

    def _backprop_event_grad(self, ch: str, st: Dict[str, Any], dL_dw: np.ndarray, dL_dlog_sig: float) -> Tuple[np.ndarray, np.ndarray]:
        bank, w = self.banks[ch], st["w"]
        dL_deta = w * (dL_dw - float(np.sum(w * dL_dw))) * st["active"]
        g_alpha = bank.psi.T @ dL_deta
        if bank.rate_basis is not None and bank.k_rate > 0:
            g_th = bank.rate_basis.T @ dL_deta + float(dL_dlog_sig) * st["d_log_sigma_dth"]
            if self.lock_norm_offset:
                g_th[0] = 0.0
            return g_alpha, g_th
        return g_alpha, np.zeros(0, dtype=np.float64)

    def _route_theory_gradient(self, ch: str, g_alpha_th: np.ndarray, g_th_rate: np.ndarray, recipe: TheoryRecipeSpec) -> Tuple[np.ndarray, np.ndarray, float]:
        bank, routing = self.banks[ch], recipe.gradient_routing
        g_a, g_r = np.array(g_alpha_th, dtype=np.float64, copy=True), np.array(g_th_rate, dtype=np.float64, copy=True)
        if routing == "full":
            return g_a, g_r, (bank.hadron_orth.hadron_leakage_fraction(g_a) if bank.hadron_orth is not None else 0.0)
        if routing in ("decoupled_z_rate", "decoupled_z_c_rate"):
            g_a[(bank.n_z if routing == "decoupled_z_rate" else bank.n_z + bank.n_c) :] = 0.0
            return g_a, g_r, 0.0
        if routing == "hadron_orth":
            ho = self.banks[self.primary_channel].ensure_hadron_orth(mode=recipe.hadron_orth_mode, hard_tau=recipe.hadron_orth_tau)
            g_p = ho.project_grad(g_a)
            return g_p, g_r, ho.hadron_leakage_fraction(g_p)
        raise ValueError(f"Unknown gradient_routing={routing!r}")

    def loss_and_grad(self, eta: np.ndarray, recipe: TheoryRecipeSpec, *, al_state: Optional[Dict[str, Dict[str, np.ndarray]]] = None, want_grad: bool = True, use_exact_routing_in_grad: bool = True) -> Tuple[float, np.ndarray, Dict[str, Any]]:
        alpha, th_map = self.unpack_eta(eta)
        states = {ch: self.eval_channel_state(ch, alpha, th_map[ch]) for ch in self.channels}
        g_alpha_tot = np.zeros(self.k_tan, dtype=np.float64)
        g_rate_tot = {ch: np.zeros(self.banks[ch].k_rate, dtype=np.float64) for ch in self.channels}
        data_loss, per_target_diag = 0.0, {}
        for tgt in self.targets:
            ch, st = tgt.channel, states[tgt.channel]
            sig_s = st["sigma_tot"] if tgt.observable_mode == "rate_shape" else self.banks[ch].sigma_tot_anchor
            y_pred = sig_s * tgt.project(st["w"] @ tgt.b_ind)
            res = y_pred - tgt.y_data
            w_res = tgt.w_metric @ res
            chi2_w = float(res @ w_res)
            data_loss += 0.5 * float(tgt.weight_in_fit) * chi2_w
            per_target_diag[tgt.name] = {"chi2_woodbury": chi2_w, "chi2_exact": (float(res @ np.linalg.solve(tgt.cov_exact, res)) if tgt.cov_exact is not None else chi2_w), "dof": float(tgt.n_obs), "chi2_per_dof": float(chi2_w / max(tgt.n_obs, 1)), "sigma_tot": float(sig_s)}
            if want_grad:
                dy = float(tgt.weight_in_fit) * w_res
                ga, gr = self._backprop_event_grad(ch, st, tgt.b_ind @ (sig_s * tgt.project_transpose(dy)), float(dy @ y_pred) if tgt.observable_mode == "rate_shape" else 0.0)
                g_alpha_tot += ga
                g_rate_tot[ch] += gr

        kl_tot, rate_prior_loss, w_ch = 0.0, 0.0, 1.0 / float(len(self.channels))
        for ch in self.channels:
            st, bank = states[ch], self.banks[ch]
            kl_tot += w_ch * st["kl"]
            if want_grad and self.lam_kl > 0.0:
                g_alpha_tot += (self.lam_kl * w_ch) * (bank.psi.T @ st["dkl_deta_raw"])
                if bank.rate_basis is not None and bank.k_rate > 0:
                    g_kl_r = (self.lam_kl * w_ch) * (bank.rate_basis.T @ st["dkl_deta_raw"])
                    if self.lock_norm_offset:
                        g_kl_r[0] = 0.0
                    g_rate_tot[ch] += g_kl_r
            if bank.rate_prior_prec is not None and bank.k_rate > 0 and self.lam_rate_prior > 0.0 and ((not self.shared_rate_spline) or (ch == self.primary_channel)):
                th = th_map[ch]
                rate_prior_loss += 0.5 * self.lam_rate_prior * float(th @ (bank.rate_prior_prec @ th))
                if want_grad:
                    g_rp = self.lam_rate_prior * (bank.rate_prior_prec @ th)
                    if self.lock_norm_offset:
                        g_rp[0] = 0.0
                    g_rate_tot[ch] += g_rp

        theory_loss, theory_diag, hadron_leak_list = 0.0, {"channels": {}, "pairs": {}}, []
        want_single = (recipe.born_mode != "none" and recipe.lam_born > 0.0) or (recipe.use_cone and recipe.lam_cone > 0.0)
        for ch in self.channels:
            bank = self.banks[ch]
            geom = bank.ensure_born_geom(k_max=recipe.k_max_legendre)
            dof_b = (float(self.n_data_dof) / float(max(geom.n_born_dof, 1))) if recipe.scale_by_dof else 1.0
            dof_c = (float(self.n_data_dof) / float(max(2 * geom.n_cells, 1))) if recipe.scale_by_dof else 1.0
            st_born = self.eval_channel_state(ch, alpha, np.zeros_like(th_map[ch])) if recipe.born_mode == "shape_only" else states[ch]
            al_ch = None if al_state is None else al_state.get(ch)
            bc = evaluate_born_and_cone_on_weights(geom, st_born["w"], st_born["sigma_tot"], born_mode=recipe.born_mode if recipe.born_mode != "none" else "rate_coupled", use_cone=recipe.use_cone, lam_born=(recipe.lam_born * dof_b) if recipe.born_mode != "none" else 0.0, lam_cone=(recipe.lam_cone * dof_c) if recipe.use_cone else 0.0, loss_shape=recipe.loss_shape, huber_delta=recipe.huber_delta, born_deadzone_tau=recipe.born_deadzone_tau, cone_margin=recipe.cone_margin, al_multipliers_born=None if al_ch is None else al_ch.get("born"), al_multipliers_cone=None if al_ch is None else al_ch.get("cone"), al_budget_z=recipe.al_budget_z, al_rho=recipe.al_rho, scale_invariant_cells=True, want_grad=(want_grad and want_single))
            theory_diag["channels"][ch] = {k: bc[k] for k in ("born_chi2", "born_dof", "born_chi2_per_dof", "born_z_score", "cone_chi2", "cone_n_viol_3sigma", "cone_min_z", "penalty_born", "penalty_cone", "z_born_vec", "cone_viol_vec")}
            if want_single:
                theory_loss += bc["penalty_total"]
                if want_grad and bc["dP_dw"] is not None:
                    ga_th, gr_th = self._backprop_event_grad(ch, st_born, bc["dP_dw"], bc["dP_dlog_sigma"])
                    if recipe.born_mode == "shape_only":
                        gr_th = np.zeros_like(gr_th)
                    if use_exact_routing_in_grad:
                        ga_th, gr_th, leak = self._route_theory_gradient(ch, ga_th, gr_th, recipe)
                        hadron_leak_list.append(leak)
                    g_alpha_tot += ga_th
                    g_rate_tot[ch] += gr_th
            if recipe.use_az_n3 and recipe.lam_az > 0.0:
                az = evaluate_azimuthal_n3_penalty(bank.kin, states[ch]["w"], w0=bank.w0, lam_az=recipe.lam_az, want_grad=want_grad)
                theory_loss += az["penalty"]
                theory_diag["channels"][ch]["az_z_score"] = az["z_score"]
                if want_grad and az["dP_dw"] is not None:
                    ga_az, gr_az = self._backprop_event_grad(ch, states[ch], az["dP_dw"], 0.0)
                    if use_exact_routing_in_grad:
                        ga_az, gr_az, _ = self._route_theory_gradient(ch, ga_az, gr_az, recipe)
                    g_alpha_tot += ga_az
                    g_rate_tot[ch] += gr_az

        for rel, ch, partner, lam_rel, pair_shape in _iter_active_channel_pairs(self.channels, {c: self.banks[c].spec for c in self.channels}, recipe):
            ga_g, gb_g = self.banks[ch].ensure_born_geom(k_max=recipe.k_max_legendre), self.banks[partner].ensure_born_geom(k_max=recipe.k_max_legendre)
            dof_sc = (float(self.n_data_dof) / float(max(3 * min(ga_g.n_cells, gb_g.n_cells), 1))) if recipe.scale_by_dof else 1.0
            pr = evaluate_multichan_pair_priors(ga_g, states[ch]["w"], states[ch]["sigma_tot"], gb_g, states[partner]["w"], states[partner]["sigma_tot"], relation=rel, lam=lam_rel * dof_sc, loss_shape=pair_shape, huber_delta=recipe.huber_delta, anchor_paired=recipe.pair_anchor_diff, want_grad=want_grad)
            theory_loss += pr["penalty"]
            theory_diag["pairs"][f"{rel}:{ch}<->{partner}"] = {k: pr[k] for k in ("chi2", "dof", "chi2_per_dof", "z_score", "n_matched_cells", "penalty")}
            if want_grad and pr["dP_dwa"] is not None and pr["dP_dwb"] is not None:
                ga_a, gr_a = self._backprop_event_grad(ch, states[ch], pr["dP_dwa"], pr["dP_dlog_sa"])
                ga_b, gr_b = self._backprop_event_grad(partner, states[partner], pr["dP_dwb"], pr["dP_dlog_sb"])
                if use_exact_routing_in_grad:
                    ga_a, gr_a, _ = self._route_theory_gradient(ch, ga_a, gr_a, recipe)
                    ga_b, gr_b, _ = self._route_theory_gradient(partner, ga_b, gr_b, recipe)
                g_alpha_tot += ga_a + ga_b
                g_rate_tot[ch] += gr_a
                g_rate_tot[partner] += gr_b

        grad_eta = np.zeros(self.dim_total, dtype=np.float64)
        grad_eta[: self.k_tan] = g_alpha_tot
        if self.shared_rate_spline:
            g_sum = sum(g_rate_tot.values())
            if self.lock_norm_offset and g_sum.size > 0:
                g_sum[0] = 0.0
            grad_eta[self.rate_slices[self.primary_channel]] = g_sum
        else:
            for ch in self.channels:
                grad_eta[self.rate_slices[ch]] = g_rate_tot[ch]
        total_loss = float(data_loss + self.lam_kl * kl_tot + rate_prior_loss + theory_loss)
        return total_loss, grad_eta, {"total_loss": total_loss, "data_loss": float(data_loss), "kl": float(kl_tot), "rate_prior_loss": float(rate_prior_loss), "theory_loss": float(theory_loss), "ess_min": float(min(st["ess_frac"] for st in states.values())), "ess_by_channel": {ch: float(st["ess_frac"]) for ch, st in states.items()}, "sigma_tot_by_channel": {ch: float(st["sigma_tot"]) for ch, st in states.items()}, "targets": per_target_diag, "theory": theory_diag, "hadron_leakage_mean": float(np.mean(hadron_leak_list)) if hadron_leak_list else 0.0}

    def solve(self, recipe: TheoryRecipeSpec | str, *, eta_init: Optional[np.ndarray] = None, max_iter: int = 80, tol: float = 1e-6) -> Dict[str, Any]:
        spec = get_recipe(recipe) if isinstance(recipe, str) else recipe
        for ch in self.channels:
            self.banks[ch].ensure_born_geom(k_max=spec.k_max_legendre)
            if spec.gradient_routing == "hadron_orth":
                self.banks[ch].ensure_hadron_orth(mode=spec.hadron_orth_mode, hard_tau=spec.hadron_orth_tau)
        eta = np.zeros(self.dim_total, dtype=np.float64) if eta_init is None else np.array(eta_init, dtype=np.float64).copy()
        n_outer = max(1, int(spec.al_outer_iters)) if spec.loss_shape == "augmented_lagrangian" else 1
        al_state = ({ch: {"born": np.zeros(self.banks[ch].born_geom.n_born_dof), "cone": np.zeros(self.banks[ch].born_geom.n_cone_facets)} for ch in self.channels} if spec.loss_shape == "augmented_lagrangian" else None)  # type: ignore[union-attr]
        total_nit, converged, spec_no_theory = 0, True, get_recipe("R0_unconstrained")
        prim_bank = self.banks[self.primary_channel]
        n_z, k_start, k_end = int(prim_bank.n_z), int(prim_bank.n_z + prim_bank.n_c), self.k_tan
        n_k, n_rate, lbfgs_opts = max(k_end - k_start, 0), self.dim_total - k_end, {"gtol": float(tol), "ftol": 1e-11, "maxcor": 12}

        for outer_i in range(n_outer):
            if spec.gradient_routing == "full":
                res = minimize(lambda x: self.loss_and_grad(x, spec, al_state=al_state, want_grad=True)[:2], eta, method="L-BFGS-B", jac=True, options={**lbfgs_opts, "maxiter": int(max_iter)})
                eta, total_nit, converged = np.asarray(res.x, dtype=np.float64), total_nit + int(res.nit), converged and bool(res.success or res.status in (0, 2))
            else:
                b1_mi, b2_mi = max(40, int(max_iter)), max(20, int(max_iter) // 2)
                if spec.gradient_routing in ("decoupled_z_rate", "decoupled_z_c_rate"):
                    cut = n_z if spec.gradient_routing == "decoupled_z_rate" else k_start
                    b1_idx, b2_idx = np.concatenate([np.arange(0, cut), np.arange(k_end, self.dim_total)]), np.arange(cut, k_end)
                    for _ in range(6):
                        eta_prev = eta.copy()
                        for idx_blk, sp_blk, al_blk, mi_blk in ((b1_idx, spec, al_state, b1_mi), (b2_idx, spec_no_theory, None, b2_mi)):
                            if idx_blk.size > 0:
                                ef0 = eta.copy()

                                def _fg_idx(xs: np.ndarray, _ef: np.ndarray = ef0, _ix: np.ndarray = idx_blk, _sp: TheoryRecipeSpec = sp_blk, _al: Any = al_blk) -> Tuple[float, np.ndarray]:
                                    ef = _ef.copy()
                                    ef[_ix] = xs
                                    v, g, _ = self.loss_and_grad(ef, _sp, al_state=_al, want_grad=True, use_exact_routing_in_grad=False)
                                    return v, g[_ix]

                                rb = minimize(_fg_idx, eta[idx_blk].copy(), method="L-BFGS-B", jac=True, options={**lbfgs_opts, "maxiter": mi_blk})
                                eta[idx_blk], total_nit = np.asarray(rb.x, dtype=np.float64), total_nit + int(rb.nit)
                        _, g_chk, _ = self.loss_and_grad(eta, spec, al_state=al_state, want_grad=True)
                        if float(np.linalg.norm(eta - eta_prev)) < max(float(tol) * 10.0, 1e-4) or float(np.linalg.norm(g_chk)) < float(tol):
                            break
                elif spec.gradient_routing == "hadron_orth":
                    ho = prim_bank.ensure_hadron_orth(mode=spec.hadron_orth_mode, hard_tau=spec.hadron_orth_tau)
                    b_lep, b_had, i_lep, i_had = ho.basis_lep, ho.basis_had, ho.inv_lep, ho.inv_had
                    m_lep, m_had = int(b_lep.shape[1]), int(b_had.shape[1])
                    for _ in range(6):
                        eta_prev, ak = eta.copy(), eta[k_start:k_end]
                        u_lep0 = i_lep @ ak if m_lep > 0 else np.zeros(0, dtype=np.float64)
                        ak_had_fix = (b_had @ (i_had @ ak)) if m_had > 0 else np.zeros(n_k, dtype=np.float64)

                        def _fg_s1(x1: np.ndarray, _akh: np.ndarray = ak_had_fix) -> Tuple[float, np.ndarray]:
                            ef = np.empty(self.dim_total, dtype=np.float64)
                            ef[:k_start], ef[k_start:k_end] = x1[:k_start], _akh + (b_lep @ x1[k_start : k_start + m_lep] if m_lep > 0 else 0.0)
                            if n_rate > 0:
                                ef[k_end:] = x1[k_start + m_lep :]
                            v, g, _ = self.loss_and_grad(ef, spec, al_state=al_state, want_grad=True, use_exact_routing_in_grad=False)
                            return v, np.concatenate([g[:k_start], b_lep.T @ g[k_start:k_end] if m_lep > 0 else np.zeros(0), g[k_end:]])

                        r1 = minimize(_fg_s1, np.concatenate([eta[:k_start], u_lep0, eta[k_end:]]), method="L-BFGS-B", jac=True, options={**lbfgs_opts, "maxiter": b1_mi})
                        x1_s = np.asarray(r1.x, dtype=np.float64)
                        eta[:k_start], total_nit = x1_s[:k_start], total_nit + int(r1.nit)
                        if m_lep > 0:
                            eta[k_start:k_end] = ak_had_fix + b_lep @ x1_s[k_start : k_start + m_lep]
                        if n_rate > 0:
                            eta[k_end:] = x1_s[k_start + m_lep :]
                        if m_had > 0:
                            ak_mid = eta[k_start:k_end]
                            ak_lep_fix = (b_lep @ (i_lep @ ak_mid)) if m_lep > 0 else np.zeros(n_k, dtype=np.float64)
                            ef_mid = eta.copy()

                            def _fg_s2(uh: np.ndarray, _ef: np.ndarray = ef_mid, _akl: np.ndarray = ak_lep_fix) -> Tuple[float, np.ndarray]:
                                ef = _ef.copy()
                                ef[k_start:k_end] = _akl + b_had @ uh
                                v, g, _ = self.loss_and_grad(ef, spec_no_theory, al_state=None, want_grad=True, use_exact_routing_in_grad=False)
                                return v, b_had.T @ g[k_start:k_end]

                            r2 = minimize(_fg_s2, i_had @ ak_mid, method="L-BFGS-B", jac=True, options={**lbfgs_opts, "maxiter": b2_mi})
                            eta[k_start:k_end], total_nit = ak_lep_fix + b_had @ np.asarray(r2.x, dtype=np.float64), total_nit + int(r2.nit)
                        _, g_chk, _ = self.loss_and_grad(eta, spec, al_state=al_state, want_grad=True)
                        if float(np.linalg.norm(eta - eta_prev)) < max(float(tol) * 10.0, 1e-4) or float(np.linalg.norm(g_chk)) < float(tol):
                            break
                else:
                    raise ValueError(f"Unknown gradient_routing={spec.gradient_routing!r}")

            if al_state is not None and outer_i + 1 < n_outer:
                _, _, d_now = self.loss_and_grad(eta, spec, al_state=al_state, want_grad=False)
                if float(d_now.get("ess_min", 1.0)) >= 0.25:
                    for ch in self.channels:
                        zb, vc = d_now["theory"]["channels"][ch]["z_born_vec"], d_now["theory"]["channels"][ch]["cone_viol_vec"]
                        al_state[ch]["born"] = np.clip(al_state[ch]["born"] + float(spec.al_rho) * np.maximum(np.abs(zb) - float(spec.al_budget_z), 0.0) * np.sign(zb), -10.0, 10.0)
                        al_state[ch]["cone"] = np.clip(al_state[ch]["cone"] + float(spec.al_rho) * np.maximum(vc - float(spec.al_budget_z), 0.0), 0.0, 10.0)

        final_loss, final_grad, final_diag = self.loss_and_grad(eta, spec, al_state=al_state, want_grad=True)
        alpha_star, th_star = self.unpack_eta(eta)
        for ch_d in final_diag["theory"]["channels"].values():
            ch_d.pop("z_born_vec", None)
            ch_d.pop("cone_viol_vec", None)
        return {"recipe": spec.name, "short_id": spec.short_id, "eta": eta, "alpha": alpha_star, "theta_rate_by_channel": th_star, "states": {ch: self.eval_channel_state(ch, alpha_star, th_star[ch]) for ch in self.channels}, "loss": float(final_loss), "grad_norm": float(np.linalg.norm(final_grad)), "n_iter": int(total_nit), "converged": bool(converged), "diagnostics": final_diag}


@dataclass
class Stage23TheoryPool:
    """One channel's refreshed unweighted outer-round auxiliary pool for Stage-2/3 theory penalties."""

    channel: str
    flux: FluxSpec
    kin: Dict[str, np.ndarray]
    logq: np.ndarray
    ok0: np.ndarray
    sigma_tot_anchor: float
    born_geom: BornCellGeometry
    ce_ids: np.ndarray


class Stage23TheoryAdapter:
    """Soft-theory guardrail adapter for Stage-2 ``(z', theta_rate)`` GN & Stage-3 LoRA/Full NG."""

    def __init__(self, recipe: TheoryRecipeSpec | str, *, n_data_dof: int = 100, n_data_dof_by_ch: Optional[Mapping[str, int]] = None, max_dof_scale: Optional[float] = 1.0, allow_high_e_beyond_9_gev: bool = False):
        self.recipe = get_recipe(recipe) if isinstance(recipe, str) else recipe
        self.n_data_dof, self.n_data_dof_by_ch = max(int(n_data_dof), 1), {str(k): max(int(v), 1) for k, v in (n_data_dof_by_ch or {}).items()}
        self.max_dof_scale = None if max_dof_scale is None else max(float(max_dof_scale), 1e-6)
        self.allow_high_e_beyond_9_gev = bool(allow_high_e_beyond_9_gev)
        self.pools: Dict[str, Stage23TheoryPool] = {}
        self.al_state: Dict[str, Dict[str, np.ndarray]] = {}

    def _channel_dof_scales(self, channel: str, geom: BornCellGeometry) -> Tuple[float, float]:
        if not self.recipe.scale_by_dof:
            return 1.0, 1.0
        n_ch = float(self.n_data_dof_by_ch.get(channel, self.n_data_dof))
        sc_b, sc_c = n_ch / float(max(geom.n_born_dof, 1)), n_ch / float(max(2 * geom.n_cells, 1))
        if self.max_dof_scale is not None and math.isfinite(self.max_dof_scale):
            sc_b, sc_c = min(sc_b, self.max_dof_scale), min(sc_c, self.max_dof_scale)
        return float(sc_b), float(sc_c)

    def _pair_dof_scale(self, ch_a: str, ch_b: str, ga: BornCellGeometry, gb: BornCellGeometry) -> float:
        if not self.recipe.scale_by_dof:
            return 1.0
        sc = float(min(self.n_data_dof_by_ch.get(ch_a, self.n_data_dof), self.n_data_dof_by_ch.get(ch_b, self.n_data_dof))) / float(max(3 * min(ga.n_cells, gb.n_cells), 1))
        return float(min(sc, self.max_dof_scale)) if (self.max_dof_scale is not None and math.isfinite(self.max_dof_scale)) else float(sc)

    def register_outer_pool(self, channel: str, kin: Dict[str, np.ndarray], flux: FluxSpec, logq: np.ndarray, ok0: np.ndarray, sigma_tot_anchor: float, *, min_cell_events: int = 150, w0_prior: Optional[np.ndarray] = None) -> Stage23TheoryPool:
        ok = np.asarray(ok0, dtype=bool).reshape(-1)
        w0 = np.where(ok, np.maximum(np.asarray(w0_prior, dtype=np.float64).reshape(-1), 0.0) if w0_prior is not None else 1.0, 0.0)
        w0 = w0 / max(float(np.sum(w0)), 1e-300)
        geom = build_born_cell_geometry(kin, channel, flux, w0=w0, sigma_tot_anchor=float(sigma_tot_anchor), k_max=self.recipe.k_max_legendre, min_cell_events=int(min_cell_events))
        ce_ids = build_ce_cell_ids(kin["q_mag"], kin["omega"], kin["has_cc"], kin["e_nu"], e_lo=flux.e_lo, e_hi=flux.e_hi, allow_high_e=bool(getattr(flux, "allow_high_e", False)))
        pool = Stage23TheoryPool(channel, flux, kin, np.asarray(logq, dtype=np.float64).reshape(-1), ok, float(sigma_tot_anchor), geom, ce_ids)
        self.pools[channel] = pool
        if self.recipe.loss_shape == "augmented_lagrangian":
            self.al_state[channel] = {"born": np.zeros(geom.n_born_dof, dtype=np.float64), "cone": np.zeros(geom.n_cone_facets, dtype=np.float64)}
        return pool

    @staticmethod
    def _is_weights(logp: np.ndarray, logq: np.ndarray, ok: np.ndarray, clip_logw: float = 8.0) -> Tuple[np.ndarray, float]:
        lp, lq = np.asarray(logp, dtype=np.float64).reshape(-1), np.asarray(logq, dtype=np.float64).reshape(-1)
        m, w = np.asarray(ok, dtype=bool).reshape(-1) & np.isfinite(lp) & np.isfinite(lq), np.zeros_like(lp)
        if not np.any(m):
            return w, 0.0
        dl = np.clip(lp[m] - lq[m], -clip_logw, clip_logw)
        ew = np.exp(dl - float(np.max(dl)))
        w[m] = ew / max(float(np.sum(ew)), 1e-300)
        return w, float((1.0 / max(float(np.sum(w[m] ** 2)), 1e-300)) / max(float(np.sum(m)), 1.0))

    def evaluate_penalty_and_event_weights(self, logp_by_ch: Mapping[str, np.ndarray], ok_by_ch: Mapping[str, np.ndarray], sigma_tot_by_ch: Mapping[str, float], *, want_grad: bool = True) -> Dict[str, Any]:
        rec = self.recipe
        w_by_ch, ok_eff_by_ch, ess_by_ch = {}, {}, {}
        for ch, pool in self.pools.items():
            if ch in logp_by_ch:
                ok_e = pool.ok0 & np.asarray(ok_by_ch[ch], dtype=bool)
                w_by_ch[ch], ess_by_ch[ch] = self._is_weights(logp_by_ch[ch], pool.logq, ok_e)
                ok_eff_by_ch[ch] = ok_e
        dP_dw_by_ch, c_log_sig_by_ch = {ch: np.zeros(pool.born_geom.n_ev, dtype=np.float64) for ch, pool in self.pools.items()}, {ch: 0.0 for ch in self.pools}
        pen_total, diag_ch, diag_pairs = 0.0, {}, {}
        want_single = (rec.born_mode != "none" and rec.lam_born > 0.0) or (rec.use_cone and rec.lam_cone > 0.0)

        for ch, pool in self.pools.items():
            if ch not in w_by_ch:
                continue
            geom = pool.born_geom
            dof_sc_b, dof_sc_c = self._channel_dof_scales(ch, geom)
            al_c = self.al_state.get(ch)
            bc = evaluate_born_and_cone_on_weights(
                geom, w_by_ch[ch], float(sigma_tot_by_ch[ch]), born_mode=rec.born_mode if rec.born_mode != "none" else "rate_coupled",
                use_cone=rec.use_cone, lam_born=(rec.lam_born * dof_sc_b) if rec.born_mode != "none" else 0.0,
                lam_cone=(rec.lam_cone * dof_sc_c) if rec.use_cone else 0.0, loss_shape=rec.loss_shape,
                huber_delta=rec.huber_delta, born_deadzone_tau=rec.born_deadzone_tau, cone_margin=rec.cone_margin,
                al_multipliers_born=None if al_c is None else al_c.get("born"), al_multipliers_cone=None if al_c is None else al_c.get("cone"),
                al_budget_z=rec.al_budget_z, al_rho=rec.al_rho, want_grad=(want_grad and want_single),
            )
            diag_ch[ch] = {"born_chi2": bc["born_chi2"], "born_dof": bc["born_dof"], "born_z_score": bc["born_z_score"], "cone_chi2": bc["cone_chi2"], "cone_n_viol_3sigma": bc["cone_n_viol_3sigma"], "cone_min_z": bc["cone_min_z"], "ess_frac": ess_by_ch[ch], "dof_scale_born": dof_sc_b, "dof_scale_cone": dof_sc_c, "penalty": bc["penalty_total"]}
            if want_single:
                pen_total += bc["penalty_total"]
                if want_grad and bc["dP_dw"] is not None:
                    dP_dw_by_ch[ch] += bc["dP_dw"]
                    c_log_sig_by_ch[ch] += bc["dP_dlog_sigma"]

        act_chs = [ch for ch in self.pools if ch in w_by_ch]
        for rel, ch, partner, lam_r, pair_shape in _iter_active_channel_pairs(act_chs, {c: self.pools[c].born_geom.spec for c in act_chs}, rec):
            ga, gb = self.pools[ch].born_geom, self.pools[partner].born_geom
            pr = evaluate_multichan_pair_priors(ga, w_by_ch[ch], float(sigma_tot_by_ch[ch]), gb, w_by_ch[partner], float(sigma_tot_by_ch[partner]), relation=rel, lam=lam_r * self._pair_dof_scale(ch, partner, ga, gb), loss_shape=pair_shape, huber_delta=rec.huber_delta, anchor_paired=rec.pair_anchor_diff, want_grad=want_grad)
            pen_total += pr["penalty"]
            diag_pairs[f"{rel}:{ch}<->{partner}"] = {k: pr[k] for k in ("chi2", "dof", "z_score", "penalty")}
            if want_grad and pr["dP_dwa"] is not None and pr["dP_dwb"] is not None:
                dP_dw_by_ch[ch] += pr["dP_dwa"]
                dP_dw_by_ch[partner] += pr["dP_dwb"]
                c_log_sig_by_ch[ch] += pr["dP_dlog_sa"]
                c_log_sig_by_ch[partner] += pr["dP_dlog_sb"]

        c_events_raw, c_events_routed = {}, {}
        for ch in act_chs:
            w_c, g_w = w_by_ch[ch], dP_dw_by_ch[ch]
            c_raw = w_c * (g_w - float(np.sum(w_c * g_w)))
            c_events_raw[ch] = c_raw
            c_events_routed[ch] = np.zeros_like(c_raw) if rec.gradient_routing == "decoupled_z_rate" else (uniformize_event_weights_within_cells(c_raw, self.pools[ch].ce_ids, valid_mask=ok_eff_by_ch[ch]) if rec.gradient_routing == "hadron_orth" else c_raw.copy())
        neural_targets: Tuple[str, ...] = () if rec.gradient_routing == "decoupled_z_rate" else (("composition",) if rec.gradient_routing == "decoupled_z_c_rate" else ("composition", "kinematics"))
        return {"penalty_total": float(pen_total), "c_events_raw_by_ch": c_events_raw, "c_events_neural_by_ch": c_events_routed, "c_log_sigma_by_ch": c_log_sig_by_ch, "neural_backprop_modules": neural_targets, "diagnostics": {"channels": diag_ch, "pairs": diag_pairs}}

    def eval_xi_gn_terms(self, logp_by_ch: Mapping[str, np.ndarray], ok_by_ch: Mapping[str, np.ndarray], scores_xi_by_ch: Mapping[str, np.ndarray], sigma_tot_by_ch: Mapping[str, float], d_log_sigma_dxi_by_ch: Mapping[str, np.ndarray]) -> Dict[str, Any]:
        missing = [ch for ch in logp_by_ch if ch not in scores_xi_by_ch]
        if missing:
            raise ValueError(f"eval_xi_gn_terms: channel(s) {missing} present in logp_by_ch but absent from scores_xi_by_ch")
        ev_res = self.evaluate_penalty_and_event_weights(logp_by_ch, ok_by_ch, sigma_tot_by_ch, want_grad=True)
        if not scores_xi_by_ch:
            raise ValueError("eval_xi_gn_terms: scores_xi_by_ch must be non-empty")
        d_xi, rec = int(np.asarray(scores_xi_by_ch[next(iter(scores_xi_by_ch))]).shape[1]), self.recipe
        g_th, H_th = np.zeros(d_xi, dtype=np.float64), np.zeros((d_xi, d_xi), dtype=np.float64)
        w_by_ch, s_xi_by_ch, s_bar_by_ch, dls_by_ch = {}, {}, {}, {}

        for ch, pool in self.pools.items():
            if ch not in scores_xi_by_ch or ch not in logp_by_ch or ch not in sigma_tot_by_ch:
                continue
            s_xi, dls, geom = np.asarray(scores_xi_by_ch[ch], dtype=np.float64), np.asarray(d_log_sigma_dxi_by_ch[ch], dtype=np.float64).reshape(d_xi), pool.born_geom
            ok_e = pool.ok0 & np.asarray(ok_by_ch[ch], dtype=bool)
            w_c, _ = self._is_weights(logp_by_ch[ch], pool.logq, ok_e)
            s_xi_ok = np.where((ok_e & (w_c > 0.0))[:, None], np.where(ok_e[:, None], s_xi, 0.0), 0.0)
            g_th += ev_res["c_events_raw_by_ch"][ch] @ s_xi_ok + float(ev_res["c_log_sigma_by_ch"][ch]) * dls
            w_by_ch[ch], s_xi_by_ch[ch], s_bar_by_ch[ch], dls_by_ch[ch] = w_c, s_xi_ok, (w_c @ s_xi_ok), dls
            dof_sc_b, dof_sc_c = self._channel_dof_scales(ch, geom)
            for c in range(geom.n_cells):
                idx_c = geom.cell_event_indices[c]
                P_c, wc_i = geom.event_pk[idx_c], w_c[idx_c]
                w_norm_c, m0_c = wc_i / max(float(np.sum(wc_i)), 1e-300), float(geom.cell_mass_anchor[c])
                p_bar_c = w_norm_c @ P_c
                M_c = m0_c * p_bar_c
                dM_dxi = m0_c * (((P_c - p_bar_c[None, :]) * w_norm_c[:, None]).T @ (s_xi_ok[idx_c] - (w_norm_c @ s_xi_ok[idx_c])[None, :]))
                if rec.born_mode != "none" and rec.lam_born > 0.0:
                    J_z = geom.sigma_perp_inv_sqrt_list[c] @ (geom.pi_perp_list[c] @ dM_dxi)
                    if rec.loss_shape in ("deadzone_huber", "huber"):
                        z_b = geom.sigma_perp_inv_sqrt_list[c] @ (geom.pi_perp_list[c] @ M_c)
                        tau_dz = max(float(rec.born_deadzone_tau), 0.0) if rec.loss_shape == "deadzone_huber" else 0.0
                        w_h = np.where(np.abs(z_b) > tau_dz, np.minimum(1.0, float(rec.huber_delta) / np.maximum(np.abs(z_b) - tau_dz, 1e-12)), 0.0) if rec.loss_shape == "deadzone_huber" else np.minimum(1.0, float(rec.huber_delta) / np.maximum(np.abs(z_b), 1e-12))
                        if np.any(w_h > 0.0):
                            H_th += (rec.lam_born * dof_sc_b) * (J_z.T @ (w_h[:, None] * J_z))
                    else:
                        H_th += (rec.lam_born * dof_sc_b) * (J_z.T @ J_z)
                if rec.use_cone and rec.lam_cone > 0.0:
                    F_c, se_f = geom.cell_cone_normals_list[c], geom.cell_cone_se_list[c]
                    act_idx = np.where((F_c @ (geom.cba_map_list[c] @ M_c)) / se_f + float(rec.cone_margin) < 0.0)[0]
                    if act_idx.size > 0:
                        j_f = ((F_c[act_idx] / se_f[act_idx, None]) @ geom.cba_map_list[c]) @ dM_dxi
                        H_th += (rec.lam_cone * dof_sc_c) * (j_f.T @ j_f)

        act_chs = [ch for ch in self.pools if ch in w_by_ch]
        for rel, ch, partner, lam_r, pair_shape in _iter_active_channel_pairs(act_chs, {c: self.pools[c].born_geom.spec for c in act_chs}, rec):
            ga, gb = self.pools[ch].born_geom, self.pools[partner].born_geom
            lam_eff = lam_r * self._pair_dof_scale(ch, partner, ga, gb)
            if lam_eff <= 0.0:
                continue
            wa, wb, Sa, Sb = w_by_ch[ch], w_by_ch[partner], float(sigma_tot_by_ch[ch]), float(sigma_tot_by_ch[partner])
            s_xi_a, s_xi_b, s_bar_a, s_bar_b, dls_a, dls_b = s_xi_by_ch[ch], s_xi_by_ch[partner], s_bar_by_ch[ch], s_bar_by_ch[partner], dls_by_ch[ch], dls_by_ch[partner]
            key_b = {(round(float(gb.cell_q_center[j]), 4), round(float(gb.cell_w_center[j]), 4), bool(gb.cell_is_cc[j])): j for j in range(gb.n_cells)}
            for i in range(ga.n_cells):
                k_cell = (round(float(ga.cell_q_center[i]), 4), round(float(ga.cell_w_center[i]), 4), bool(ga.cell_is_cc[i]))
                if k_cell not in key_b:
                    continue
                j = key_b[k_cell]
                idx_a, idx_b = ga.cell_event_indices[i], gb.cell_event_indices[j]
                Pa, Pb, wa_i, wb_j = ga.event_pk[idx_a], gb.event_pk[idx_b], wa[idx_a], wb[idx_b]
                Ma, Mb = Sa * (wa_i @ Pa), Sb * (wb_j @ Pb)
                cba_a = (ga.cba_map_list[i] @ Ma) - (ga.cell_cba_anchor[i] if rec.pair_anchor_diff else 0.0)
                cba_b = (gb.cba_map_list[j] @ Mb) - (gb.cell_cba_anchor[j] if rec.pair_anchor_diff else 0.0)
                R_mat, L_inv = _pair_cell_operator(ga, i, gb, j, rel)
                z_diff = L_inv @ (R_mat @ (cba_a - cba_b))
                dMa_dxi = np.outer(Ma, dls_a) + Sa * ((Pa * wa_i[:, None]).T @ (s_xi_a[idx_a] - s_bar_a[None, :]))
                dMb_dxi = np.outer(Mb, dls_b) + Sb * ((Pb * wb_j[:, None]).T @ (s_xi_b[idx_b] - s_bar_b[None, :]))
                J_diff_xi = L_inv @ (R_mat @ (ga.cba_map_list[i] @ dMa_dxi - gb.cba_map_list[j] @ dMb_dxi))
                w_h = np.ones_like(z_diff) if pair_shape == "quadratic" else np.minimum(1.0, float(rec.huber_delta) / np.maximum(np.abs(z_diff), 1e-12))
                H_th += lam_eff * (J_diff_xi.T @ (w_h[:, None] * J_diff_xi))
        return {"penalty_total": ev_res["penalty_total"], "g_th_xi": g_th, "H_th_xi": 0.5 * (H_th + H_th.T), "diagnostics": ev_res["diagnostics"]}


def build_3block_orthogonal_whitener(psi_raw: np.ndarray, w_fit: np.ndarray, n_z: int, n_c: int, *, clip_sigma: float = 20.0, rcond: float = 1e-8) -> Dict[str, Any]:
    """Fit exact 3-block ``[z' | C_perp_z | K_perp_zC]`` Fisher whitener compatible with ``TangentBasisV112``."""
    raw, w = np.asarray(psi_raw, dtype=np.float64), np.asarray(w_fit, dtype=np.float64)
    if raw.ndim != 2:
        raise ValueError(f"psi_raw must be 2-D, got shape {raw.shape}")
    N, M = raw.shape
    if w.shape != (N,):
        raise ValueError(f"w_fit shape {w.shape} != ({N},)")
    w_sum = float(np.sum(np.maximum(w, 0.0)))
    if w_sum <= 0.0:
        raise ValueError("w_fit must have positive total weight")
    wn, nz, nc = np.maximum(w, 0.0) / w_sum, int(n_z), int(n_c)
    if nz < 0 or nc < 0 or (M - nz - nc) < 0:
        raise ValueError(f"Invalid block dims n_z={nz}, n_c={nc} for M={M}")
    mu_raw = np.sum(wn[:, None] * raw, axis=0)
    xc = raw - mu_raw[None, :]
    sd_raw = np.sqrt(np.maximum(np.sum(wn[:, None] * (xc ** 2), axis=0), 1e-24))
    z_std = np.clip(xc / sd_raw[None, :], -float(clip_sigma), float(clip_sigma)) if clip_sigma > 0.0 else (xc / sd_raw[None, :])
    mu_post = np.sum(wn[:, None] * z_std, axis=0)
    zc = z_std - mu_post[None, :]

    w_blocks, psi_blocks, counts = [], [], []
    for s0, s1 in ((0, nz), (nz, nz + nc), (nz + nc, M)):
        if s1 <= s0:
            counts.append(0)
            continue
        Z_b = zc[:, s0:s1]
        if psi_blocks:
            psi_prev, W_prev = np.hstack(psi_blocks), np.hstack(w_blocks)
            B_proj = (psi_prev * wn[:, None]).T @ Z_b
            Z_perp = Z_b - psi_prev @ B_proj
        else:
            W_prev, B_proj, Z_perp = None, None, Z_b
        G = (Z_perp * wn[:, None]).T @ Z_perp
        ev, U = np.linalg.eigh(0.5 * (G + G.T))
        order = np.argsort(ev)[::-1]
        ev, U = ev[order], U[:, order]
        keep = ev > float(rcond) * max(float(ev[0]), 1e-30)
        W_sub = U[:, keep] / np.sqrt(ev[keep])[None, :]
        k_b = int(W_sub.shape[1])
        counts.append(k_b)
        if k_b > 0:
            W_full = np.zeros((M, k_b), dtype=np.float64)
            if W_prev is not None and B_proj is not None:
                W_full[:s0, :] = -(W_prev[:s0, :] @ B_proj) @ W_sub
            W_full[s0:s1, :] = W_sub
            w_blocks.append(W_full)
            psi_blocks.append(Z_perp @ W_sub)

    W_ortho = np.hstack(w_blocks) if w_blocks else np.zeros((M, 0), dtype=np.float64)
    psi_ortho = zc @ W_ortho
    return {"mu_raw": mu_raw, "sd_raw": sd_raw, "clip_sigma": float(clip_sigma), "mu_post": mu_post, "W_ortho": W_ortho, "psi_ortho": psi_ortho, "n_z": counts[0], "n_c": counts[1], "n_k": counts[2], "ortho_err": float(np.linalg.norm(((psi_ortho * wn[:, None]).T @ psi_ortho) - np.eye(W_ortho.shape[1]), ord="fro"))}


DEFAULT_ADAPTATION_THEORY_RECIPE: str = "R10_full"
DEFAULT_ADAPTATION_THEORY_LAM_SCALE: float = 0.50
DEFAULT_ADAPTATION_THEORY_FLUX_MODE: str = "broadband"
DEFAULT_ADAPTATION_THEORY_E_LO: float = 0.15
DEFAULT_ADAPTATION_THEORY_E_HI: float = 6.0
DEFAULT_ADAPTATION_THEORY_MAX_DOF_SCALE: float = 1.0
DEFAULT_ADAPTATION_THEORY_POOL_EVENTS: int = 8192
DEFAULT_ADAPTATION_THEORY_CHANNELS: Tuple[str, ...] = ("nu14_Ar40", "nu12_Ar40", "nu14_C12", "nu-14_C12")


def resolve_adaptation_theory_recipe(recipe: Optional[str] = DEFAULT_ADAPTATION_THEORY_RECIPE, *, lam_scale: float = DEFAULT_ADAPTATION_THEORY_LAM_SCALE) -> Optional[TheoryRecipeSpec]:
    if recipe is None or float(lam_scale) <= 0.0:
        return None
    key = str(recipe).strip()
    if not key or key.lower() in ("none", "off", "r0", "r0_unconstrained"):
        return None
    base, sc = get_recipe(key), float(lam_scale)
    if base.short_id == "R0" or (base.born_mode == "none" and not (base.use_cone or base.use_lfu or base.use_charge_sym or base.use_az_n3)):
        return None
    return base.with_overrides(lam_born=base.lam_born * sc, lam_cone=base.lam_cone * sc, lam_lfu=base.lam_lfu * sc, lam_charge=base.lam_charge * sc, lam_az=base.lam_az * sc)


def build_default_stage23_theory_adapter(*, recipe: Optional[str] = DEFAULT_ADAPTATION_THEORY_RECIPE, lam_scale: float = DEFAULT_ADAPTATION_THEORY_LAM_SCALE, n_data_dof: int = 100, n_data_dof_by_ch: Optional[Mapping[str, int]] = None, max_dof_scale: Optional[float] = DEFAULT_ADAPTATION_THEORY_MAX_DOF_SCALE, allow_high_e_beyond_9_gev: bool = False) -> Optional[Stage23TheoryAdapter]:
    spec = resolve_adaptation_theory_recipe(recipe, lam_scale=lam_scale)
    return None if spec is None else Stage23TheoryAdapter(spec, n_data_dof=n_data_dof, n_data_dof_by_ch=n_data_dof_by_ch, max_dof_scale=max_dof_scale, allow_high_e_beyond_9_gev=allow_high_e_beyond_9_gev)


def add_theory_adaptation_cli_args(parser: argparse.ArgumentParser, *, default_recipe: Optional[str] = None, default_lam_scale: Optional[float] = None, default_flux_mode: Optional[str] = None, default_e_lo: float = DEFAULT_ADAPTATION_THEORY_E_LO, default_e_hi: float = DEFAULT_ADAPTATION_THEORY_E_HI, default_pool_events: int = DEFAULT_ADAPTATION_THEORY_POOL_EVENTS, default_max_dof_scale: float = DEFAULT_ADAPTATION_THEORY_MAX_DOF_SCALE, default_channels: Sequence[str] = DEFAULT_ADAPTATION_THEORY_CHANNELS) -> None:
    eff_recipe = str(default_recipe) if default_recipe is not None else os.environ.get("SC_UQ_THEORY_RECIPE", DEFAULT_ADAPTATION_THEORY_RECIPE)
    eff_lam = float(default_lam_scale) if default_lam_scale is not None else float(os.environ.get("SC_UQ_THEORY_LAM_SCALE", str(DEFAULT_ADAPTATION_THEORY_LAM_SCALE)))
    eff_flux = str(default_flux_mode) if default_flux_mode is not None else os.environ.get("SC_UQ_THEORY_FLUX_MODE", DEFAULT_ADAPTATION_THEORY_FLUX_MODE)
    parser.add_argument("--theory-recipe", default=eff_recipe, help="Soft scattering-theory guardrail recipe (default: R10_full; 'R0' or 'none' disables)")
    parser.add_argument("--theory-lam-scale", type=float, default=eff_lam, help="Global multiplier on soft-theory penalty lambdas (default: 0.50; <=0 disables)")
    parser.add_argument("--theory-flux-mode", choices=("broadband", "exp"), default=eff_flux, help="Theory pool flux: broadband flat flux or experimental data flux")
    parser.add_argument("--theory-e-lo", type=float, default=float(default_e_lo), help="Lower energy bound (GeV) for broadband theory pools")
    parser.add_argument("--theory-e-hi", type=float, default=float(default_e_hi), help="Upper energy bound (GeV, <=9.0) for broadband theory pools")
    parser.add_argument("--theory-pool-events", type=int, default=int(default_pool_events), help="Outer-round unweighted events per broadband theory channel pool")
    parser.add_argument("--theory-max-dof-scale", type=float, default=float(default_max_dof_scale), help="Per-channel upper cap on Born/Cone DoF scaling factor")
    parser.add_argument("--theory-channels", default=",".join(str(c) for c in default_channels), help="Comma-separated multi-channel theory pool roster")


def discover_channel_template_shards(explicit_templates: Mapping[str, str | Path], channels: Sequence[str], *, search_dirs: Sequence[str | Path] = ()) -> Dict[str, Path]:
    resolved, cand_dirs = {}, []
    for ch, path_val in explicit_templates.items():
        if path_val and Path(path_val).is_file():
            p = Path(path_val)
            resolved[str(ch)] = p
            if p.parent not in cand_dirs:
                cand_dirs.append(p.parent)
    for d in search_dirs:
        if d and Path(d).is_dir() and Path(d) not in cand_dirs:
            cand_dirs.append(Path(d))
    for ch in channels:
        ch_s = str(ch).strip()
        if ch_s and ch_s not in resolved:
            for dp in cand_dirs:
                hits = sorted(dp.glob(f"ar_mix_{ch_s}_*.pt"))
                if hits:
                    resolved[ch_s] = hits[0]
                    break
    return resolved


class Stage23RuntimeTheoryHook:
    """Unified multi-channel broadband soft-theory guardrail hook for Stage-2/3 neural pipelines."""

    def __init__(self, *, recipe: Optional[str] = DEFAULT_ADAPTATION_THEORY_RECIPE, lam_scale: float = DEFAULT_ADAPTATION_THEORY_LAM_SCALE, flux_mode: str = DEFAULT_ADAPTATION_THEORY_FLUX_MODE, e_lo: float = DEFAULT_ADAPTATION_THEORY_E_LO, e_hi: float = DEFAULT_ADAPTATION_THEORY_E_HI, pool_events: int = DEFAULT_ADAPTATION_THEORY_POOL_EVENTS, max_dof_scale: Optional[float] = DEFAULT_ADAPTATION_THEORY_MAX_DOF_SCALE, n_data_dof: int = 100, n_data_dof_by_ch: Optional[Mapping[str, int]] = None, channels: Sequence[str] = DEFAULT_ADAPTATION_THEORY_CHANNELS, template_shards: Optional[Mapping[str, str | Path]] = None, min_cell_events: int = 120, allow_high_e_beyond_9_gev: bool = False, runtime: Any = None) -> None:
        self.recipe_name_arg = str(recipe) if recipe is not None else "none"
        self.lam_scale, self.flux_mode, self.allow_high_e_beyond_9_gev = float(lam_scale), str(flux_mode).strip().lower(), bool(allow_high_e_beyond_9_gev)
        self.e_lo = float(e_lo)
        self.e_hi = min(float(e_hi), float(getattr(runtime, "e_hi_support", 50.0)) if self.allow_high_e_beyond_9_gev else ENERGY_SUPPORT_HARD_MAX_GEV)
        self.pool_events, self.max_dof_scale, self.min_cell_events = max(int(pool_events), 512), max_dof_scale, max(int(min_cell_events), 32)
        self.requested_channels = tuple(str(c).strip() for c in channels if str(c).strip())
        self.adapter = build_default_stage23_theory_adapter(recipe=recipe, lam_scale=lam_scale, n_data_dof=n_data_dof, n_data_dof_by_ch=n_data_dof_by_ch, max_dof_scale=max_dof_scale, allow_high_e_beyond_9_gev=self.allow_high_e_beyond_9_gev)
        self.template_paths = discover_channel_template_shards(template_shards or {}, self.requested_channels) if self.adapter is not None else {}
        self._tmpl_rows_cache: Dict[str, Dict[str, Any]] = {}
        self._rate_grid_cache: Dict[Tuple[Any, ...], Any] = {}
        self._round_state: Dict[str, Dict[str, Any]] = {}
        self.last_diagnostics: Dict[str, Any] = {}

    @classmethod
    def from_args(cls, args: Any, *, n_data_dof: int, n_data_dof_by_ch: Optional[Mapping[str, int]] = None, template_shards: Optional[Mapping[str, str | Path]] = None, min_cell_events: int = 120, allow_high_e_beyond_9_gev: Optional[bool] = None, runtime: Any = None) -> "Stage23RuntimeTheoryHook":
        ch_raw = getattr(args, "theory_channels", ",".join(DEFAULT_ADAPTATION_THEORY_CHANNELS))
        chs = tuple(s.strip() for s in ch_raw.split(",") if s.strip()) if isinstance(ch_raw, str) else tuple(str(s).strip() for s in ch_raw if str(s).strip())
        eff_allow = bool(allow_high_e_beyond_9_gev) if allow_high_e_beyond_9_gev is not None else bool(getattr(args, "allow_high_e_beyond_9_gev", getattr(args, "theory_allow_high_e_beyond_9_gev", False)))
        return cls(recipe=getattr(args, "theory_recipe", DEFAULT_ADAPTATION_THEORY_RECIPE), lam_scale=float(getattr(args, "theory_lam_scale", DEFAULT_ADAPTATION_THEORY_LAM_SCALE)), flux_mode=str(getattr(args, "theory_flux_mode", DEFAULT_ADAPTATION_THEORY_FLUX_MODE)), e_lo=float(getattr(args, "theory_e_lo", DEFAULT_ADAPTATION_THEORY_E_LO)), e_hi=float(getattr(args, "theory_e_hi", DEFAULT_ADAPTATION_THEORY_E_HI)), pool_events=int(getattr(args, "theory_pool_events", DEFAULT_ADAPTATION_THEORY_POOL_EVENTS)), max_dof_scale=float(getattr(args, "theory_max_dof_scale", DEFAULT_ADAPTATION_THEORY_MAX_DOF_SCALE)), n_data_dof=n_data_dof, n_data_dof_by_ch=n_data_dof_by_ch, channels=chs, template_shards=template_shards, min_cell_events=min_cell_events, allow_high_e_beyond_9_gev=eff_allow, runtime=runtime)

    @property
    def enabled(self) -> bool:
        return self.adapter is not None

    @property
    def is_penalty_nonnegative(self) -> bool:
        return True if ((not self.enabled) or (self.adapter is None)) else (str(self.adapter.recipe.loss_shape) in ("quadratic", "huber", "deadzone_huber"))

    def config_summary(self) -> Dict[str, Any]:
        if not self.enabled or self.adapter is None:
            return {"enabled": False, "recipe": self.recipe_name_arg, "lam_scale": float(self.lam_scale)}
        return {"enabled": True, "recipe": self.adapter.recipe.name, "short_id": self.adapter.recipe.short_id, "lam_scale": float(self.lam_scale), "flux_mode": self.flux_mode, "e_lo_gev": float(self.e_lo), "e_hi_gev": float(self.e_hi), "allow_high_e_beyond_9_gev": bool(self.allow_high_e_beyond_9_gev), "pool_events": int(self.pool_events), "max_dof_scale": None if self.max_dof_scale is None else float(self.max_dof_scale), "requested_channels": list(self.requested_channels), "active_channels": sorted(self._round_state.keys()), "discovered_templates": {k: str(v) for k, v in sorted(self.template_paths.items())}}

    def _load_template_row(self, channel: str, rt: Any) -> Optional[Dict[str, Any]]:
        if channel in self._tmpl_rows_cache:
            return self._tmpl_rows_cache[channel]
        rt_rows = getattr(rt, "template_rows", None)
        if isinstance(rt_rows, Mapping) and channel in rt_rows and rt_rows[channel] is not None:
            self._tmpl_rows_cache[channel] = rt_rows[channel]
            return rt_rows[channel]
        for ch_match, attr in (("nu14_Ar40", "template_row"), ("nu14_Ar40", "ar40_template_row"), ("nu14_C12", "c12_template_row"), ("nu14_p", "p_template_row")):
            if channel == ch_match and getattr(rt, attr, None) is not None:
                self._tmpl_rows_cache[channel] = getattr(rt, attr)
                return self._tmpl_rows_cache[channel]
        p = self.template_paths.get(channel)
        if p is None or not p.is_file():
            return None
        raw = torch.load(str(p), map_location="cpu", weights_only=True)
        tbl = getattr(getattr(rt, "c", None), "reactions", {}).get(channel)
        self._tmpl_rows_cache[channel] = _ops._gather_ragged_row0(raw, max_slots=int(getattr(tbl, "slot_cap", 33)) if tbl is not None else 33)
        return self._tmpl_rows_cache[channel]

    def _cached_grid_tensors(self, e_lo_b: np.ndarray, e_hi_b: np.ndarray, device: Any) -> Tuple[np.ndarray, Any, Any, Any, float]:
        e_lo_a, e_hi_a = np.asarray(e_lo_b, dtype=np.float64), np.asarray(e_hi_b, dtype=np.float64)
        key = ("grid", str(device), e_lo_a.shape[0], float(e_lo_a[0]), float(e_hi_a[-1]), float(e_lo_a.sum()), float(e_hi_a.sum()))
        hit = self._rate_grid_cache.get(key)
        if hit is None:
            e_mid, de = 0.5 * (e_lo_a + e_hi_a), e_hi_a - e_lo_a
            hit = (e_mid, torch.as_tensor(de, dtype=torch.float64, device=device), torch.as_tensor(e_mid, dtype=torch.float64, device=device), torch.as_tensor(e_hi_a, dtype=torch.float64, device=device), float(np.sum(de)))
            self._rate_grid_cache[key] = hit
        return hit

    def _channel_flat_rate_info_torch(self, rt: Any, channel: str, z_t: Any, *, e_lo_b: np.ndarray, e_hi_b: np.ndarray, theta_rate_ar40: Optional[np.ndarray] = None, theta_rate_c12: Optional[np.ndarray] = None, c12_spline: Any = None, theta_rate_p: Optional[np.ndarray] = None, p_spline: Any = None, rate_shift_mode: str = "per_nucleus_spline") -> Dict[str, Any]:
        e_mid, de_t, e_mid_t, e_hi_t, de_sum = self._cached_grid_tensors(e_lo_b, e_hi_b, rt.device)
        if channel == "nu14_Ar40" and hasattr(rt, "bnb_energy_log_probs_and_sigma") and (getattr(rt, "rate_model", None) is not None or getattr(rt.c, "rate_head", None) is None):
            bi = rt.bnb_energy_log_probs_and_sigma(z_t, theta_rate=theta_rate_ar40)
            bnb_lo, bnb_hi = np.asarray(rt.bnb_e_lo, dtype=np.float64), np.asarray(rt.bnb_e_hi, dtype=np.float64)
            in_band = (bnb_lo >= float(e_lo_b[0]) - 1e-9) & (bnb_hi <= float(e_hi_b[-1]) + 1e-9)
            if int(np.sum(in_band)) < 5:
                in_band = np.ones_like(bnb_lo, dtype=bool)
            de_b = torch.as_tensor(bnb_hi[in_band] - bnb_lo[in_band], dtype=torch.float64, device=rt.device)
            ls_b = bi["log_sigma_b_1e38"].double()[in_band]
            log_sig_flat = torch.logsumexp(ls_b + torch.log(de_b.clamp_min(1e-30)), dim=0) - math.log(max(float(de_b.sum().item()), 1e-30))
            return {"mode": "ar40_bnb_grid", "log_sigma_b": ls_b, "delta_b": bi["delta_log_sigma_b"].double(), "e_hi_grid_t": torch.as_tensor(bnb_hi, dtype=torch.float64, device=rt.device), "log_sigma_flat": log_sig_flat, "sigma_flat_1e38": torch.exp(log_sig_flat), "in_band": in_band}

        if channel == "nu14_C12" and hasattr(rt, "c12_energy_log_probs_and_sigma"):
            flux_ext = make_broadband_flat_external_flux(e_lo=float(e_lo_b[0]), e_hi=float(e_hi_b[-1]), n_bins=len(e_lo_b), e_lo_bins=e_lo_b, e_hi_bins=e_hi_b, allow_high_e=(self.allow_high_e_beyond_9_gev and float(e_hi_b[-1]) > ENERGY_SUPPORT_HARD_MAX_GEV))
            ri = rt.c12_energy_log_probs_and_sigma(flux_ext, z_t, rate_shift_mode=rate_shift_mode, c12_spline=c12_spline, theta_rate_c12=theta_rate_c12, theta_rate_ar40=theta_rate_ar40)
            return {"mode": "c12_runtime", "log_sigma_b": ri["log_sigma_b_1e38"].double(), "delta_b": ri["delta_total_b"].double(), "e_hi_grid_t": torch.as_tensor(flux_ext.e_hi, dtype=torch.float64, device=rt.device), "e_mid_t": torch.as_tensor(flux_ext.e_mid, dtype=torch.float64, device=rt.device), "h1": ri.get("h1"), "log_sigma_flat": ri["log_sigma_tot"].double(), "sigma_flat_1e38": ri["sigma_tot_1e38"].double(), "flux_ext": flux_ext, "basis_c12": ri.get("basis_c12"), "basis_carried_ar40": ri.get("basis_carried_ar40")}

        def _ar40_basis() -> Tuple[np.ndarray, Any]:
            from nutmeg.uq.rate_flux import interpolate_ar40_spline_delta_to_grid
            rm, k_ar = rt.rate_model, int(rt.rate_model.n_knots)
            b_key = ("ar40_b", id(rm), k_ar, bool(getattr(rm, "lock_norm_offset", False)), str(rt.device), e_mid.shape[0], float(e_mid[0]), float(e_mid[-1]))
            if b_key not in self._rate_grid_cache:
                _, b_ar = interpolate_ar40_spline_delta_to_grid(rm, np.zeros(k_ar, dtype=np.float64), e_mid)
                self._rate_grid_cache[b_key] = (b_ar, torch.as_tensor(b_ar, dtype=torch.float64, device=rt.device))
            return self._rate_grid_cache[b_key]

        def _spline_shift(label: str, n_k: int, th_raw: Any, get_b: Any, mode_tag: str, meta_key: str) -> Tuple[str, Any, Dict[str, Any]]:
            th_t = th_raw.to(device=rt.device, dtype=torch.float64).view(-1) if torch.is_tensor(th_raw) else torch.as_tensor(th_raw, dtype=torch.float64, device=rt.device).view(-1)
            if int(th_t.numel()) != n_k:
                raise ValueError(f"{label} length {int(th_t.numel())} != n_knots={n_k}")
            b_np, b_t = get_b()
            return mode_tag, b_t @ th_t, {meta_key: b_np}

        mode_out, extra_shift, extra_meta = "generic_rate_head", None, {}
        if channel == "nu12_Ar40" and theta_rate_ar40 is not None and getattr(rt, "rate_model", None) is not None and int(rt.rate_model.n_knots) > 0:
            mode_out, extra_shift, extra_meta = _spline_shift("nu12_Ar40 theta_rate_ar40", int(rt.rate_model.n_knots), theta_rate_ar40, _ar40_basis, "ar40_partner_rate_head", "basis_ar40")
        elif channel == "nu-14_C12":
            if rate_shift_mode == "per_nucleus_spline" and c12_spline is not None and int(getattr(c12_spline, "n_knots", 0)) > 0 and theta_rate_c12 is not None:
                mode_out, extra_shift, extra_meta = _spline_shift("nu-14_C12 theta_rate_c12", int(c12_spline.n_knots), theta_rate_c12, lambda: (b := c12_spline.eval_basis(e_mid), torch.as_tensor(b, dtype=torch.float64, device=rt.device)), "c12_partner_rate_head", "basis_c12")
            elif rate_shift_mode == "carried_ar40_spline" and theta_rate_ar40 is not None and getattr(rt, "rate_model", None) is not None and int(rt.rate_model.n_knots) > 0:
                mode_out, extra_shift, extra_meta = _spline_shift("nu-14_C12 carried theta_rate_ar40", int(rt.rate_model.n_knots), theta_rate_ar40, _ar40_basis, "ar40_partner_rate_head", "basis_ar40")
        elif channel == "nu14_p" and p_spline is not None and int(getattr(p_spline, "n_knots", 0)) > 0 and theta_rate_p is not None:
            mode_out, extra_shift, extra_meta = _spline_shift("nu14_p theta_rate_p", int(p_spline.n_knots), theta_rate_p, lambda: (b := p_spline.eval_basis(e_mid), torch.as_tensor(b, dtype=torch.float64, device=rt.device)), "p_rate_head", "basis_p")

        h1 = rt.c.prefix_h1(channel, z_t[None, :])
        ls_2d, _ = rt.c._log_sigma_from_h1(channel, h1, e_mid_t[None, :]) if hasattr(rt.c, "_log_sigma_from_h1") else rt.c.predict_log_sigma_tot(channel, e_mid_t[None, :], z_t[None, :])
        ls_b = ls_2d[0].double()
        delta_b = rt.c.rate_head.delta_log_sigma(h1, e_mid_t[None, :])[0].double() if getattr(rt.c, "rate_head", None) is not None else torch.zeros_like(ls_b)
        if extra_shift is not None:
            ls_b, delta_b = ls_b + extra_shift, delta_b + extra_shift
        log_sig_flat = torch.logsumexp(ls_b + torch.log(de_t.clamp_min(1e-30)), dim=0) - math.log(max(de_sum, 1e-30))
        return {"mode": mode_out, "log_sigma_b": ls_b, "delta_b": delta_b, "e_hi_grid_t": e_hi_t, "e_mid_t": e_mid_t, "h1": h1, "log_sigma_flat": log_sig_flat, "sigma_flat_1e38": torch.exp(log_sig_flat), **extra_meta}

    @staticmethod
    def _m2_ops() -> Tuple[Any, ...]:
        from nutmeg.m2 import fast_inference as fi
        from nutmeg.m2 import kinematics as km
        return fi.ensure_geo_chunk_on_device, fi.exact_fp32_matmul_ctx, fi.fast_score_channel_cached, fi.DEFAULT_GEO_VRAM_RESERVE_GIB, fi.maybe_move_geo_chunk_to_device, km.k_compile_policy, km.k_geometry_multichan, km.pack_k_encoded, km.set_lepton_chart

    def _eval_generic_channel_chunks(self, rt: Any, channel: str, geo_chunks: Sequence[Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]], z_t: Any, *, e_hi_grid_t: Any, delta_b: Any, log_z_norm: Any, want_z_scores: bool = False, d_delta_dz: Optional[np.ndarray] = None, g_lz_z: Optional[np.ndarray] = None, d_xi: int = 16) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        ensure_geo_chunk_on_device, exact_fp32_matmul_ctx, fast_score_channel_cached, _, _, k_compile_policy, _, pack_k_encoded, set_lepton_chart = self._m2_ops()
        tbl, zdim, ndial, n_b = rt.c.reactions[channel], int(rt.zdim), int(rt.ndial), int(delta_b.shape[0])
        lp_parts, ok_parts, g_ev_parts, b_ix_parts = [], [], [], []
        is_direct_rh = channel != "nu14_Ar40" and getattr(getattr(rt.c, "rate_head", None), "rate_mode", "s_head_residual") == "direct_log_sigma_over_e"
        set_lepton_chart(rt.ucat, channel, rt.device)
        with exact_fp32_matmul_ctx(), k_compile_policy(rt.k, eager=True), torch.set_grad_enabled(bool(want_z_scores)):
            for r_sub, phys, geo in geo_chunks:
                bsz = int(r_sub["W"].shape[0])
                rows_d, phys_d, geo_d = ensure_geo_chunk_on_device(r_sub, phys, geo, rt.device)
                rows_d["zp_world"] = torch.full((bsz,), -1, dtype=torch.long, device=rt.device)
                rows_d["zp_dial"] = torch.zeros((bsz, 1, ndial), dtype=torch.float32, device=rt.device)
                rows_d["zp_sfac"] = torch.ones((bsz,), dtype=torch.float64, device=rt.device)
                z_ev = z_t.view(1, 1, zdim).expand(bsz, 1, zdim).clone().detach().requires_grad_(True) if want_z_scores else z_t.view(1, 1, zdim).expand(bsz, 1, zdim)
                rows_d["zp_free"] = z_ev
                _, k_out = rt.k.nll(pack_k_encoded(rt.context(channel, tbl, phys_d), rows_d, rt.zmap), geo_d, aux=0.0)
                knll = k_out["nll59"] if "nll59" in k_out else -k_out["lp_split"].sum(1)
                cnll, c_info = fast_score_channel_cached(rt.c, channel, rows_d, geo=geo, geo_d=geo_d, r_sub=r_sub, device=rt.device, include_s_loss=(not is_direct_rh))
                ok = geo_d["row_ok"].bool() & torch.isfinite(knll) & torch.isfinite(cnll) & (~c_info["masked_truth"].bool())
                e_ev = rows_d["initial_p4"][:, 0, 0].double().contiguous()
                lp_raw = -(knll.double() + cnll.double()) + (torch.log(e_ev.clamp_min(1e-12)) if is_direct_rh else 0.0)
                b_ix = torch.searchsorted(e_hi_grid_t, e_ev, right=False).clamp(0, n_b - 1)
                if want_z_scores:
                    g_ev_parts.append(torch.autograd.grad(torch.where(ok, lp_raw, torch.zeros_like(lp_raw)).sum(), z_ev)[0].squeeze(1).detach().double())
                    b_ix_parts.append(b_ix)
                lp_parts.append(torch.where(ok, lp_raw + delta_b[b_ix] - log_z_norm, torch.zeros_like(lp_raw)).detach())
                ok_parts.append(ok)

        lp_all, ok_all = torch.cat(lp_parts, dim=0).cpu().numpy(), torch.cat(ok_parts, dim=0).cpu().numpy()
        if not want_z_scores:
            return lp_all, ok_all, None
        gz, b_ix_all = torch.cat(g_ev_parts, dim=0).cpu().numpy(), torch.cat(b_ix_parts, dim=0).cpu().numpy()
        if d_delta_dz is not None:
            gz = gz + d_delta_dz[b_ix_all]
        if g_lz_z is not None:
            gz = gz - g_lz_z[None, :]
        gz[~ok_all] = 0.0
        sc_full = np.zeros((int(ok_all.size), int(d_xi)), dtype=np.float64)
        sc_full[:, :zdim] = gz
        return lp_all, ok_all, sc_full

    def refresh_outer_pools(self, rt: Any, z_cur: np.ndarray, *, theta_rate_ar40: Optional[np.ndarray] = None, theta_rate_c12: Optional[np.ndarray] = None, c12_spline: Any = None, theta_rate_p: Optional[np.ndarray] = None, p_spline: Any = None, rate_shift_mode: str = "per_nucleus_spline", rate_cfg: Any = None, exp_pools: Optional[Mapping[str, Dict[str, Any]]] = None, seed: int = 20261206, sample_chunk: int = 32768, score_chunk: int = 2048) -> List[str]:
        _ = rate_cfg
        if not self.enabled or self.adapter is None:
            return []
        self._round_state.clear()
        self.adapter.pools.clear()
        self.adapter.al_state.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if self.flux_mode == "exp" and exp_pools:
            for ch, ep in exp_pools.items():
                self.adapter.register_outer_pool(ch, ep["kin"], ep["flux"], ep["logq"], ep["ok0"], float(ep["sigma_tot_anchor"]), min_cell_events=self.min_cell_events)
                self._round_state[ch] = dict(ep, source="exp")
            return sorted(self._round_state.keys())

        allow_high_e = bool(self.allow_high_e_beyond_9_gev and getattr(rt, "allow_high_e_beyond_9_gev", True))
        e_rt_lo = float(getattr(rt, "e_lo", getattr(rt, "e_lo_support", 0.11)))
        e_rt_hi_raw = float(getattr(rt, "e_hi", getattr(rt, "e_hi_support", 50.0 if allow_high_e else ENERGY_SUPPORT_HARD_MAX_GEV)))
        e_rt_hi = e_rt_hi_raw if allow_high_e else min(e_rt_hi_raw, ENERGY_SUPPORT_HARD_MAX_GEV)
        lo_eff, hi_eff = max(self.e_lo, e_rt_lo), min(self.e_hi, e_rt_hi)
        if hi_eff <= lo_eff + 0.25:
            lo_eff, hi_eff = e_rt_lo, min(e_rt_hi, 6.0)
        edges_flat = np.concatenate([np.linspace(lo_eff, 6.0, 81)[:-1], np.geomspace(6.0, hi_eff, 38)]) if (hi_eff > 9.5 and lo_eff < 6.0 - 1e-6) else np.linspace(lo_eff, hi_eff, 118, dtype=np.float64)
        e_lo_flat, e_hi_flat, z_t = edges_flat[:-1], edges_flat[1:], torch.as_tensor(z_cur, dtype=torch.float32, device=rt.device)
        m_wrap = {"c": rt.c, "k": rt.k, "context": rt.context, "zmap": rt.zmap, "k_trainer": rt.k_trainer, "ucat": rt.ucat, "e_lo": e_rt_lo, "e_hi": e_rt_hi, "kmag_fn": getattr(rt, "kmag_fn", None), "scalar_fn": getattr(rt, "scalar_fn", None)}
        has_rate_head, sampler_fn = getattr(rt.c, "rate_head", None) is not None, (getattr(rt, "sample_channel_events", None) or sample_channel_events_for_theory)

        for ci, ch in enumerate(self.requested_channels):
            if ch not in getattr(rt.c, "reactions", {}) or (ch != "nu14_Ar40" and not (ch == "nu14_C12" and hasattr(rt, "c12_energy_log_probs_and_sigma")) and not has_rate_head):
                continue
            tmpl = self._load_template_row(ch, rt)
            if tmpl is None:
                continue
            with torch.no_grad():
                r_info = self._channel_flat_rate_info_torch(rt, ch, z_t, e_lo_b=e_lo_flat, e_hi_b=e_hi_flat, theta_rate_ar40=theta_rate_ar40, theta_rate_c12=theta_rate_c12, c12_spline=c12_spline, theta_rate_p=theta_rate_p, p_spline=p_spline, rate_shift_mode=rate_shift_mode)
            lo_b, hi_b = (np.asarray(rt.bnb_e_lo, dtype=np.float64)[r_info["in_band"]], np.asarray(rt.bnb_e_hi, dtype=np.float64)[r_info["in_band"]]) if r_info["mode"] == "ar40_bnb_grid" else ((np.asarray(r_info["flux_ext"].e_lo, dtype=np.float64), np.asarray(r_info["flux_ext"].e_hi, dtype=np.float64)) if r_info["mode"] == "c12_runtime" else (e_lo_flat, e_hi_flat))
            de_b = hi_b - lo_b
            w_b = de_b * np.exp(np.clip(r_info["log_sigma_b"].detach().cpu().numpy(), -20.0, 20.0))
            rng, n_pool_ev = np.random.default_rng(int(seed) + 4001 * (ci + 1)), int(self.pool_events)
            lo_mask, w0_strat, log_p_over_q = (0.5 * (lo_b + hi_b)) < 6.0, None, None
            if hi_eff > 9.5 and bool(np.any(lo_mask)) and bool(np.any(~lo_mask)):
                n_lo_ev, n_hi_ev = n_pool_ev // 2, n_pool_ev - (n_pool_ev // 2)
                w_tot, w_lo_s, w_hi_s = max(float(np.sum(w_b)), 1e-300), max(float(np.sum(w_b[lo_mask])), 1e-300), max(float(np.sum(w_b[~lo_mask])), 1e-300)
                bi_all = np.concatenate([rng.choice(np.flatnonzero(lo_mask), size=n_lo_ev, p=w_b[lo_mask] / w_lo_s), rng.choice(np.flatnonzero(~lo_mask), size=n_hi_ev, p=w_b[~lo_mask] / w_hi_s)])
                r_all = np.concatenate([np.full(n_lo_ev, (w_lo_s / w_tot) / (n_lo_ev / float(n_pool_ev))), np.full(n_hi_ev, (w_hi_s / w_tot) / (n_hi_ev / float(n_pool_ev)))])
                perm = rng.permutation(n_pool_ev)
                bi_draw, w0_strat = bi_all[perm], r_all[perm]
                log_p_over_q = np.log(np.maximum(w0_strat, 1e-300))
            else:
                bi_draw = rng.choice(len(lo_b), size=n_pool_ev, p=w_b / max(float(np.sum(w_b)), 1e-300))

            e_draws = np.clip(lo_b[bi_draw] + rng.uniform(0.0, 1.0, size=n_pool_ev) * de_b[bi_draw], e_rt_lo + 1e-5, e_rt_hi - 1e-5)
            smp = sampler_fn(m_wrap, ch, tmpl, e_draws, z_cur, rt.device, seed=int(seed) + 4001 * (ci + 1), chunk=int(sample_chunk), keep_scoring_rows=True)
            kin = extract_multichan_kinematics(smp["pdg"], smp["p4_lab"], smp["slot_mask"], smp["initial_p4"][:, 0, 0], ch)
            flux_ch = FluxSpec.flat(float(lo_b[0]), float(hi_b[-1]), name=f"broadband_flat_{ch}", allow_high_e=allow_high_e)
            if hasattr(rt, "build_pool_geometry_chunks_channel"):
                geo_ch = rt.build_pool_geometry_chunks_channel(ch, smp["scoring_rows"], chunk=int(score_chunk))
            elif hasattr(rt, "build_pool_geometry_chunks") and "channel" in inspect.signature(rt.build_pool_geometry_chunks).parameters:
                geo_ch = rt.build_pool_geometry_chunks(ch, smp["scoring_rows"], chunk=int(score_chunk))
            elif ch == "nu14_Ar40" and hasattr(rt, "build_pool_geometry_chunks"):
                geo_ch = rt.build_pool_geometry_chunks(smp["scoring_rows"], chunk=int(score_chunk))
            else:
                geo_ch = self._build_generic_geo_chunks(rt, ch, smp["scoring_rows"], chunk=int(score_chunk))

            sig_anchor = float(r_info["sigma_flat_1e38"].item())
            lp0, ok0, _ = self._eval_generic_channel_chunks(rt, ch, geo_ch, z_t, e_hi_grid_t=r_info["e_hi_grid_t"], delta_b=r_info["delta_b"].detach(), log_z_norm=r_info["log_sigma_flat"].detach(), want_z_scores=False)
            if log_p_over_q is not None:
                if "kept_indices" in smp:
                    kept = np.asarray(smp["kept_indices"], dtype=np.int64)
                    if kept.ndim != 1 or len(kept) != len(lp0):
                        raise ValueError(f"Stratified broadband kept_indices shape mismatch ({kept.shape} vs {len(lp0)})")
                    assert w0_strat is not None
                    w0_strat, log_p_over_q = w0_strat[kept], log_p_over_q[kept]
                elif len(lp0) != len(log_p_over_q):
                    raise ValueError(f"Stratified broadband pool size mismatch ({len(lp0)} vs {len(log_p_over_q)}) without smp['kept_indices']")
            logq_anchor = (lp0 - log_p_over_q) if log_p_over_q is not None else lp0
            self.adapter.register_outer_pool(ch, kin, flux_ch, logq_anchor, ok0, sig_anchor, min_cell_events=self.min_cell_events, w0_prior=w0_strat)
            self._round_state[ch] = {"source": "broadband", "mode": r_info["mode"], "geo": geo_ch, "flux": flux_ch, "e_lo_b": lo_b, "e_hi_b": hi_b, "logq": logq_anchor, "ok0": ok0, "sigma_tot_anchor": sig_anchor}
        return sorted(self._round_state.keys())

    @staticmethod
    def _build_generic_geo_chunks(rt: Any, channel: str, rows_dict: Mapping[str, Any], *, chunk: int = 2048, max_score_slots: int = 131_072) -> List[Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]]:
        _, _, _, DEFAULT_GEO_VRAM_RESERVE_GIB, maybe_move_geo_chunk_to_device, _, k_geometry_multichan, _, set_lepton_chart = Stage23RuntimeTheoryHook._m2_ops()
        n_tot, proxy_tbl, slot_counts = int(rows_dict["W"].shape[0]), rt.ucat["proxy_class"].long(), rows_dict["slot_mask"].sum(1).long()
        chunks: List[Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]] = []
        move_gpu = bool(getattr(rt, "geo_on_gpu", True)) and str(getattr(rt, "device", "cpu")).startswith("cuda")
        reserve_gib, off = float(getattr(rt, "geo_vram_reserve_gib", DEFAULT_GEO_VRAM_RESERVE_GIB)), 0
        while off < n_tot:
            hi = min(off + int(chunk), n_tot)
            if int(max_score_slots) > 0 and hi - off > 1:
                for _ in range(2):
                    m_sub = int(slot_counts[off:hi].max().item())
                    if (hi - off) * m_sub > int(max_score_slots):
                        hi = max(off + 1, off + int(max_score_slots) // max(m_sub, 1))
            r_sub = {k: v[off:hi] for k, v in rows_dict.items()}
            off, b = hi, int(r_sub["W"].shape[0])
            if "c63_perm" in r_sub and "p_c63" in r_sub:
                mb = int(r_sub["slot_mask"].sum(1).max())
                set_lepton_chart(rt.ucat, channel, "cpu")
                physical, perm = r_sub["classes"][:, :mb].long(), r_sub["c63_perm"][:, :mb].long().clamp(0, mb - 1)
                pr = {k: (v[:, :mb] if (k in _SLOT_KEYS and torch.is_tensor(v) and v.ndim >= 2 and v.shape[1] >= mb) else v) for k, v in r_sub.items() if k not in ("p_c63", "c63_perm")}
                pr["classes"] = proxy_tbl[physical].to(r_sub["classes"].dtype)
                for sk in _SLOT_KEYS:
                    if sk in pr and sk != "p" and torch.is_tensor(pr[sk]) and pr[sk].ndim >= 2:
                        v = pr[sk]
                        pr[sk] = v.gather(1, perm.view(perm.shape + (1,) * (v.dim() - 2)).expand_as(v))
                pr["p"] = r_sub["p_c63"][:, :mb].double()
                if "lep_slot" in pr:
                    pr["lep_slot"] = torch.argsort(perm, 1).gather(1, r_sub["lep_slot"].long().clamp(0, mb - 1)[:, None])[:, 0].to(r_sub["lep_slot"].dtype)
                pr.update(g61_top=torch.zeros((b, 1), dtype=torch.int64), g61_sub=torch.zeros((b, 1), dtype=torch.int64), o63_perm=perm)
                geo = rt.k_trainer.GF.geometry(pr, mb, rt.k_trainer.C.rule_of("O65B"), rt.k_trainer.C.switch_of("O65B"))
                phys = dict(pr, classes=physical.gather(1, perm).to(r_sub["classes"].dtype))
            else:
                proxy_r = dict(r_sub, classes=proxy_tbl[r_sub["classes"].long()].to(r_sub["classes"].dtype), g61_top=torch.zeros((b, 1), dtype=torch.int64), g61_sub=torch.zeros((b, 1), dtype=torch.int64))
                phys, geo = k_geometry_multichan(rt.k_trainer, rt.ucat, channel, r_sub, 0, parsed_proxy=proxy_r)
            chunk_item = (r_sub, phys, geo)
            if move_gpu:
                chunk_item, moved = maybe_move_geo_chunk_to_device(r_sub, phys, geo, rt.device, reserve_gib=reserve_gib)
                if not moved:
                    move_gpu = False
            chunks.append(chunk_item)
        return chunks

    def _eval_all_channels(self, rt: Any, z_cur: np.ndarray, *, theta_rate_ar40: Optional[np.ndarray] = None, theta_rate_c12: Optional[np.ndarray] = None, c12_spline: Any = None, theta_rate_p: Optional[np.ndarray] = None, p_spline: Any = None, rate_shift_mode: str = "per_nucleus_spline", rate_cfg: Any = None, want_scores: bool = False, d_xi: int = 16) -> Dict[str, Any]:
        exact_fp32_matmul_ctx = self._m2_ops()[1]
        with exact_fp32_matmul_ctx():
            zdim, z_t = int(rt.zdim), torch.as_tensor(z_cur, dtype=torch.float32, device=rt.device)
            logp_by_ch, ok_by_ch, sig_by_ch, scores_by_ch, dls_by_ch = {}, {}, {}, {}, {}
            for ch, st in self._round_state.items():
                if not want_scores:
                    with torch.no_grad():
                        r_info = self._channel_flat_rate_info_torch(rt, ch, z_t, e_lo_b=st["e_lo_b"], e_hi_b=st["e_hi_b"], theta_rate_ar40=theta_rate_ar40, theta_rate_c12=theta_rate_c12, c12_spline=c12_spline, theta_rate_p=theta_rate_p, p_spline=p_spline, rate_shift_mode=rate_shift_mode)
                    lp, ok, _ = self._eval_generic_channel_chunks(rt, ch, st["geo"], z_t, e_hi_grid_t=r_info["e_hi_grid_t"], delta_b=r_info["delta_b"].detach(), log_z_norm=r_info["log_sigma_flat"].detach(), want_z_scores=False)
                    logp_by_ch[ch], ok_by_ch[ch], sig_by_ch[ch] = lp, (ok & st["ok0"]), float(r_info["sigma_flat_1e38"].item())
                    continue

                z_g = z_t.clone().detach().requires_grad_(True)
                th_specs = [
                    ("ar40", theta_rate_ar40, None if rate_cfg is None else rate_cfg.slice_ar40, True),
                    ("c12", theta_rate_c12, None if rate_cfg is None else rate_cfg.slice_c12, False),
                    ("p", theta_rate_p, None if (rate_cfg is None or getattr(rate_cfg, "k_p", 0) <= 0) else rate_cfg.slice_p, False),
                ]
                th_vars = {nm: (torch.as_tensor(val, dtype=torch.float64, device=rt.device).clone().detach().requires_grad_(True) if (val is not None and len(val) > 0) else None) for nm, val, _, _ in th_specs}
                r_info = self._channel_flat_rate_info_torch(rt, ch, z_g, e_lo_b=st["e_lo_b"], e_hi_b=st["e_hi_b"], theta_rate_ar40=th_vars["ar40"], theta_rate_c12=th_vars["c12"], c12_spline=c12_spline, theta_rate_p=th_vars["p"], p_spline=p_spline, rate_shift_mode=rate_shift_mode)
                sig_by_ch[ch], ls_flat = float(r_info["sigma_flat_1e38"].item()), r_info["log_sigma_flat"]
                active_vars = [z_g] + [th_vars[nm] for nm, _, _, _ in th_specs if th_vars[nm] is not None]
                grads_flat = torch.autograd.grad(ls_flat, active_vars, retain_graph=True, allow_unused=True)
                g_ls_z = np.zeros(zdim, dtype=np.float64) if grads_flat[0] is None else grads_flat[0].detach().cpu().double().numpy().reshape(zdim)
                dls_xi, g_ls_map, idx_v = np.zeros(int(d_xi), dtype=np.float64), {}, 1
                dls_xi[:zdim] = g_ls_z
                for nm, val, sl, allow_fallback in th_specs:
                    if th_vars[nm] is not None and val is not None:
                        gv = np.zeros(len(val), dtype=np.float64) if grads_flat[idx_v] is None else grads_flat[idx_v].detach().cpu().double().numpy().reshape(-1)
                        idx_v += 1
                        g_ls_map[nm] = gv
                        if rate_cfg is not None and sl is not None:
                            dls_xi[sl] = gv
                        elif rate_cfg is None and allow_fallback and d_xi >= zdim + len(gv):
                            dls_xi[zdim : zdim + len(gv)] = gv
                dls_by_ch[ch] = dls_xi

                delta_b, n_b = r_info["delta_b"], int(r_info["delta_b"].shape[0])
                d_delta_dz, d_delta_dth_ar = np.zeros((n_b, zdim), dtype=np.float64), None
                if r_info["mode"] == "ar40_bnb_grid" and getattr(rt, "rate_model", None) is not None:
                    z_wh = rt.w_wh @ (np.asarray(z_cur, dtype=np.float64) - rt.z_mean_wh)
                    off_d = rt.rate_model.eval_offset_and_grads(z_wh, np.zeros(int(rt.rate_model.n_knots), dtype=np.float64) if theta_rate_ar40 is None else np.asarray(theta_rate_ar40, dtype=np.float64))
                    d_delta_dz, d_delta_dth_ar = np.asarray(off_d["d_delta_dz_white"], dtype=np.float64) @ rt.w_wh, np.asarray(off_d["d_delta_dtheta_rate"], dtype=np.float64)
                else:
                    rh, h1_g, e_mid_g_t = getattr(rt.c, "rate_head", None), r_info.get("h1"), r_info.get("e_mid_t")
                    if delta_b.requires_grad and rh is not None and hasattr(rh, "eval_b_perp") and hasattr(rh, "rate_knots") and h1_g is not None and e_mid_g_t is not None:
                        di_g, th_sh_g = rh(h1_g)
                        rh_raw = torch.cat([di_g.unsqueeze(-1), th_sh_g], dim=-1).double()[0]
                        k_rh = int(rh_raw.numel())
                        d_rh_raw_dz = np.zeros((k_rh, zdim), dtype=np.float64)
                        for j_rh in range(k_rh):
                            gj = torch.autograd.grad(rh_raw[j_rh], z_g, retain_graph=(j_rh + 1 < k_rh), allow_unused=True)[0]
                            if gj is not None:
                                d_rh_raw_dz[j_rh, :] = gj.detach().cpu().double().numpy().reshape(zdim)
                        d_delta_dz = np.concatenate([np.ones((n_b, 1), dtype=np.float64), rh.eval_b_perp(e_mid_g_t).detach().cpu().double().numpy()], axis=1) @ d_rh_raw_dz
                    elif delta_b.requires_grad:
                        for bi_i in range(n_b):
                            gb_i = torch.autograd.grad(delta_b[bi_i], z_g, retain_graph=(bi_i + 1 < n_b), allow_unused=True)[0]
                            if gb_i is not None:
                                d_delta_dz[bi_i] = gb_i.detach().cpu().double().numpy().reshape(zdim)

                lp, ok, sc_z = self._eval_generic_channel_chunks(rt, ch, st["geo"], z_t, e_hi_grid_t=r_info["e_hi_grid_t"], delta_b=delta_b.detach(), log_z_norm=ls_flat.detach(), want_z_scores=True, d_delta_dz=d_delta_dz, g_lz_z=g_ls_z, d_xi=int(d_xi))
                assert sc_z is not None
                mode_ch, basis_bins, nm_sel = r_info["mode"], None, None
                if mode_ch == "ar40_bnb_grid" and d_delta_dth_ar is not None:
                    basis_bins, nm_sel = d_delta_dth_ar, "ar40"
                elif mode_ch == "c12_runtime":
                    basis_bins, nm_sel = (r_info.get("basis_c12"), "c12") if rate_shift_mode == "per_nucleus_spline" else ((r_info.get("basis_carried_ar40"), "ar40") if rate_shift_mode == "carried_ar40_spline" else (None, None))
                elif mode_ch in ("ar40_partner_rate_head", "c12_partner_rate_head", "p_rate_head"):
                    nm_sel = {"ar40_partner_rate_head": "ar40", "c12_partner_rate_head": "c12", "p_rate_head": "p"}[mode_ch]
                    basis_bins = r_info.get(f"basis_{nm_sel}")
                if basis_bins is not None and nm_sel in g_ls_map and len(g_ls_map[nm_sel]) > 0:
                    g_ls = g_ls_map[nm_sel]
                    e_all = np.concatenate([r_sub["initial_p4"][:, 0, 0].detach().cpu().double().numpy() for r_sub, _, _ in st["geo"]], axis=0)
                    b_idx = np.clip(np.searchsorted(r_info["e_hi_grid_t"].detach().cpu().numpy(), e_all, side="left"), 0, n_b - 1)
                    g_th = np.asarray(basis_bins, dtype=np.float64)[b_idx] - g_ls[None, :]
                    g_th[~ok] = 0.0
                    sl = dict((nm, s) for nm, _, s, _ in th_specs)[nm_sel]
                    if rate_cfg is not None and sl is not None:
                        sc_z[:, sl] = g_th
                    elif rate_cfg is None:
                        sc_z[:, zdim : zdim + len(g_ls)] = g_th
                logp_by_ch[ch], ok_by_ch[ch], scores_by_ch[ch] = lp, (ok & st["ok0"]), sc_z
            return {"logp_by_ch": logp_by_ch, "ok_by_ch": ok_by_ch, "sigma_tot_by_ch": sig_by_ch, "scores_by_ch": scores_by_ch, "d_log_sigma_by_ch": dls_by_ch}

    def eval_xi_gn_terms(self, rt: Any, z_cur: np.ndarray, *, theta_rate_ar40: Optional[np.ndarray] = None, theta_rate_c12: Optional[np.ndarray] = None, c12_spline: Any = None, theta_rate_p: Optional[np.ndarray] = None, p_spline: Any = None, rate_shift_mode: str = "per_nucleus_spline", rate_cfg: Any = None, d_xi: int = 16) -> Dict[str, Any]:
        if (not self.enabled) or (self.adapter is None) or (not self._round_state):
            return {"penalty_total": 0.0, "g_th_xi": None, "H_th_xi": None, "diagnostics": {}}
        ev = self._eval_all_channels(rt, z_cur, theta_rate_ar40=theta_rate_ar40, theta_rate_c12=theta_rate_c12, c12_spline=c12_spline, theta_rate_p=theta_rate_p, p_spline=p_spline, rate_shift_mode=rate_shift_mode, rate_cfg=rate_cfg, want_scores=True, d_xi=int(d_xi))
        res = self.adapter.eval_xi_gn_terms(ev["logp_by_ch"], ev["ok_by_ch"], ev["scores_by_ch"], ev["sigma_tot_by_ch"], ev["d_log_sigma_by_ch"])
        self.last_diagnostics = res["diagnostics"]
        return res

    def eval_penalty_only(self, rt: Any, z_cur: np.ndarray, *, theta_rate_ar40: Optional[np.ndarray] = None, theta_rate_c12: Optional[np.ndarray] = None, c12_spline: Any = None, theta_rate_p: Optional[np.ndarray] = None, p_spline: Any = None, rate_shift_mode: str = "per_nucleus_spline", rate_cfg: Any = None) -> Dict[str, Any]:
        if (not self.enabled) or (self.adapter is None) or (not self._round_state):
            return {"penalty_total": 0.0, "min_ess_frac": 1.0, "diagnostics": {}}
        ev = self._eval_all_channels(rt, z_cur, theta_rate_ar40=theta_rate_ar40, theta_rate_c12=theta_rate_c12, c12_spline=c12_spline, theta_rate_p=theta_rate_p, p_spline=p_spline, rate_shift_mode=rate_shift_mode, rate_cfg=rate_cfg, want_scores=False)
        res = self.adapter.evaluate_penalty_and_event_weights(ev["logp_by_ch"], ev["ok_by_ch"], ev["sigma_tot_by_ch"], want_grad=False)
        ch_ess = [float(d.get("ess_frac", 1.0)) for d in res["diagnostics"].get("channels", {}).values()]
        return {"penalty_total": float(res["penalty_total"]), "min_ess_frac": min(ch_ess) if ch_ess else 1.0, "diagnostics": res["diagnostics"]}

    def backward_neural(self, rt: Any, neural_params: Sequence[Any], z_cur: np.ndarray, *, theta_rate_ar40: Optional[np.ndarray] = None, theta_rate_c12: Optional[np.ndarray] = None, c12_spline: Any = None, theta_rate_p: Optional[np.ndarray] = None, p_spline: Any = None, rate_shift_mode: str = "per_nucleus_spline", rate_cfg: Any = None, k_params_subset: Optional[Sequence[Any]] = None) -> Dict[str, Any]:
        """Accumulate exact continuous-energy zero-sum soft-theory gradients onto ``neural_params``."""
        _ = neural_params
        if (not self.enabled) or (self.adapter is None) or (not self._round_state):
            return {"penalty_total": 0.0, "diagnostics": {}}
        ensure_geo_chunk_on_device, exact_fp32_matmul_ctx, fast_score_channel_cached, _, _, k_compile_policy, _, pack_k_encoded, set_lepton_chart = self._m2_ops()
        ev = self._eval_all_channels(rt, z_cur, theta_rate_ar40=theta_rate_ar40, theta_rate_c12=theta_rate_c12, c12_spline=c12_spline, theta_rate_p=theta_rate_p, p_spline=p_spline, rate_shift_mode=rate_shift_mode, rate_cfg=rate_cfg, want_scores=False)
        res = self.adapter.evaluate_penalty_and_event_weights(ev["logp_by_ch"], ev["ok_by_ch"], ev["sigma_tot_by_ch"], want_grad=True)
        self.last_diagnostics = res["diagnostics"]
        if not res["neural_backprop_modules"]:
            return {"penalty_total": float(res["penalty_total"]), "diagnostics": res["diagnostics"]}

        z_t, zdim, ndial = torch.as_tensor(z_cur, dtype=torch.float32, device=rt.device), int(rt.zdim), int(rt.ndial)
        rh = getattr(rt.c, "rate_head", None)
        can_hoist_rh = (rh is not None) and hasattr(rh, "eval_b_perp") and hasattr(rh, "n_shape")
        rh_params = list(rh.parameters()) if (rh is not None and hasattr(rh, "parameters")) else []
        rh_was_req = [bool(p.requires_grad) for p in rh_params]
        for p_ in rh_params:
            if p_.requires_grad:
                p_.requires_grad_(False)
        block_k = ("kinematics" not in res["neural_backprop_modules"]) and (k_params_subset is not None)
        k_was_req = [bool(p.requires_grad) for p in (k_params_subset or ())]
        if block_k:
            for p_ in k_params_subset or ():
                p_.requires_grad_(False)
        try:
            with exact_fp32_matmul_ctx(), k_compile_policy(rt.k, eager=True):
                for ch, st in self._round_state.items():
                    c_lsig = float(res["c_log_sigma_by_ch"].get(ch, 0.0))
                    if abs(c_lsig) > 0.0:
                        r_live = self._channel_flat_rate_info_torch(rt, ch, z_t, e_lo_b=st["e_lo_b"], e_hi_b=st["e_hi_b"], theta_rate_ar40=theta_rate_ar40, theta_rate_c12=theta_rate_c12, c12_spline=c12_spline, theta_rate_p=theta_rate_p, p_spline=p_spline, rate_shift_mode=rate_shift_mode)
                        if r_live["log_sigma_flat"].requires_grad:
                            (c_lsig * r_live["log_sigma_flat"]).backward()

                    c_ev = res["c_events_neural_by_ch"].get(ch)
                    if c_ev is None or float(np.max(np.abs(c_ev))) == 0.0:
                        continue
                    tbl = rt.c.reactions[ch]
                    set_lepton_chart(rt.ucat, ch, rt.device)
                    need_rh_ev = ch != "nu14_Ar40" and rh is not None
                    n_sh = int(rh.n_shape) if (need_rh_ev and can_hoist_rh) else 0
                    w_sum = torch.zeros((), dtype=torch.float64, device=rt.device) if (need_rh_ev and can_hoist_rh) else None
                    w_bperp = torch.zeros((n_sh,), dtype=torch.float64, device=rt.device) if (need_rh_ev and can_hoist_rh) else None
                    has_rh_active, off_ev = False, 0

                    for r_sub, phys, geo in st["geo"]:
                        bsz = int(r_sub["W"].shape[0])
                        c_slice = c_ev[off_ev : off_ev + bsz]
                        off_ev += bsz
                        if not np.any(c_slice != 0.0):
                            continue
                        c_ck = torch.as_tensor(c_slice, dtype=torch.float64, device=rt.device)
                        rows_d, phys_d, geo_d = ensure_geo_chunk_on_device(r_sub, phys, geo, rt.device)
                        rows_d["zp_world"] = torch.full((bsz,), -1, dtype=torch.long, device=rt.device)
                        rows_d["zp_dial"] = torch.zeros((bsz, 1, ndial), dtype=torch.float32, device=rt.device)
                        rows_d["zp_free"] = z_t.view(1, 1, zdim).expand(bsz, 1, zdim)
                        rows_d["zp_sfac"] = torch.ones((bsz,), dtype=torch.float64, device=rt.device)
                        _, k_out = rt.k.nll(pack_k_encoded(rt.context(ch, tbl, phys_d), rows_d, rt.zmap), geo_d, aux=0.0)
                        knll = k_out["nll59"] if "nll59" in k_out else -k_out["lp_split"].sum(1)
                        is_direct_rh = ch != "nu14_Ar40" and getattr(rh, "rate_mode", "s_head_residual") == "direct_log_sigma_over_e"
                        cnll, c_info = fast_score_channel_cached(rt.c, ch, rows_d, geo=geo, geo_d=geo_d, r_sub=r_sub, device=rt.device, include_s_loss=(not is_direct_rh), capture_prep=False)
                        ok = geo_d["row_ok"].bool() & torch.isfinite(knll) & torch.isfinite(cnll) & (~c_info["masked_truth"].bool())
                        lp = -(knll.double() + cnll.double())
                        w_ok = torch.where(ok, c_ck, torch.zeros_like(c_ck))
                        if need_rh_ev:
                            e_ev = rows_d["initial_p4"][:, 0, 0].double().contiguous()
                            if is_direct_rh:
                                lp = lp + torch.log(e_ev.clamp_min(1e-12))
                            if can_hoist_rh:
                                assert w_sum is not None and w_bperp is not None
                                if bool(ok.any()):
                                    with torch.no_grad():
                                        w_sum = w_sum + w_ok.sum()
                                        if n_sh > 0:
                                            w_bperp = w_bperp + (w_ok[:, None] * rh.eval_b_perp(e_ev).double()).sum(dim=0)
                                        has_rh_active = True
                            else:
                                lp = lp + rh.delta_log_sigma(rt.c.prefix_h1(ch, z_t[None, :]), e_ev[None, :])[0].double()
                        surr = (w_ok * lp).sum()
                        if surr.requires_grad:
                            surr.backward()

                    if need_rh_ev and can_hoist_rh and has_rh_active:
                        assert w_sum is not None and w_bperp is not None
                        di_l, th_l = rh(rt.c.prefix_h1(ch, z_t[None, :]))
                        log_i_ref = getattr(rh, "log_i_ref", None)
                        base_l = di_l.double()[0] if log_i_ref is None else (log_i_ref.to(di_l.device).double() + di_l.double()[0])
                        sur_rh = w_sum * base_l + ((w_bperp * th_l.double()[0]).sum() if n_sh > 0 else 0.0)
                        if sur_rh.requires_grad:
                            sur_rh.backward()
        finally:
            for p_, rq in zip(rh_params, rh_was_req):
                p_.requires_grad_(rq)
            if block_k:
                for p_, rq in zip(k_params_subset or (), k_was_req):
                    p_.requires_grad_(rq)
        return {"penalty_total": float(res["penalty_total"]), "diagnostics": res["diagnostics"]}


__all__ = [
    "ENERGY_SUPPORT_HARD_MAX_GEV", "DEFAULT_ADAPTATION_THEORY_RECIPE", "DEFAULT_ADAPTATION_THEORY_LAM_SCALE",
    "DEFAULT_ADAPTATION_THEORY_FLUX_MODE", "DEFAULT_ADAPTATION_THEORY_E_LO", "DEFAULT_ADAPTATION_THEORY_E_HI",
    "DEFAULT_ADAPTATION_THEORY_MAX_DOF_SCALE", "DEFAULT_ADAPTATION_THEORY_POOL_EVENTS", "DEFAULT_ADAPTATION_THEORY_CHANNELS",
    "M_MUON_GEV", "M_ELECTRON_GEV", "M_NUCLEON_GEV", "M_PROTON_GEV", "M_NEUTRON_GEV", "M_PION_CH_GEV", "M_PION_0_GEV",
    "ChannelPhysicsSpec", "get_channel_physics_spec", "enforce_energy_support", "FluxSpec", "extract_multichan_kinematics",
    "compute_within_cell_logw_sd", "evaluate_hadron_preservation_scorecard", "TheoryRecipeSpec", "RECIPE_REGISTRY",
    "list_recipes", "get_recipe", "resolve_adaptation_theory_recipe", "build_default_stage23_theory_adapter",
    "add_theory_adaptation_cli_args", "make_broadband_flat_external_flux", "discover_channel_template_shards",
    "build_ce_cell_ids", "HadronOrthogonalizer", "uniformize_event_weights_within_cells", "compose_pool_event_weights",
    "BornCellGeometry", "build_born_cell_geometry", "evaluate_born_and_cone_on_weights", "evaluate_multichan_pair_priors",
    "evaluate_azimuthal_n3_penalty", "RateShapeExperimentTarget", "TangentChannelBank", "build_default_log_e_rate_basis",
    "TheoryConstrained112DSolver", "Stage23TheoryPool", "Stage23TheoryAdapter", "Stage23RuntimeTheoryHook",
    "build_3block_orthogonal_whitener", "sample_channel_events_for_theory",
]
