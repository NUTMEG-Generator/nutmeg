"""Unit tests for adversarial-audit fixes in ``nutmeg.adapt.theory``:
  - [CRITICAL-3] Freeze ``rt.c.rate_head`` inside ``Stage23RuntimeTheoryHook.backward_neural``
  - [HIGH-5] Multi-channel pair-prior (``lfu``, ``charge_sym``) Gauss-Newton curvature in ``eval_xi_gn_terms``
  - [MEDIUM-1] ``nu14_p`` free-proton channel support in ``Stage23RuntimeTheoryHook``
  - [LOW-1] Optional ``allow_high_e_beyond_9_gev`` guardrail & high-E support
"""
from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import pytest
import torch
import torch.nn as nn

import nutmeg.adapt.theory as adapt_theory
from nutmeg.adapt.theory import (
    DEFAULT_ADAPTATION_THEORY_CHANNELS,
    M_NUCLEON_GEV,
    FluxSpec,
    Stage23RuntimeTheoryHook,
    Stage23TheoryAdapter,
    _pair_cell_operator,
    build_default_stage23_theory_adapter,
    get_channel_physics_spec,
    get_recipe,
    make_broadband_flat_external_flux,
)


def _make_synthetic_kinematics(
    n_events: int,
    *,
    channel: str,
    flux: FluxSpec,
    seed: int,
    non_born_amp: float = 0.0,
) -> Dict[str, np.ndarray]:
    """Generate synthetic channel kinematics inside valid ``[flux.e_lo, flux.e_hi)`` support."""
    rng = np.random.default_rng(seed)
    spec = get_channel_physics_spec(channel)
    m_l = spec.lepton_mass_gev

    cell_centers = [
        (0.625, 0.1875),
        (0.875, 0.3125),
        (1.125, 0.4375),
        (1.375, 0.5625),
    ]
    e_out: List[np.ndarray] = []
    q_out: List[np.ndarray] = []
    w_out: List[np.ndarray] = []
    while sum(len(x) for x in e_out) < n_events:
        batch = n_events * 3
        e_cand = flux.sample_energies(batch, rng)
        ci = rng.integers(0, len(cell_centers), size=batch)
        q_c = np.array([cell_centers[k][0] for k in ci], dtype=np.float64) + rng.uniform(-0.09, 0.09, size=batch)
        w_c = np.array([cell_centers[k][1] for k in ci], dtype=np.float64) + rng.uniform(-0.04, 0.04, size=batch)
        e_min = 0.5 * (q_c + w_c) + 0.5 * (m_l ** 2) / np.maximum(q_c - w_c, 1e-6)
        ok = (q_c > w_c + 0.05) & (e_cand > 1.08 * e_min) & (e_cand < flux.e_hi)
        if non_born_amp != 0.0:
            prob = np.clip(0.6 + non_born_amp * np.sin(2.0 * np.log(np.maximum(e_cand, 0.1))), 0.1, 1.0)
            ok = ok & (rng.uniform(0.0, 1.0, size=batch) < prob)
        e_out.append(e_cand[ok])
        q_out.append(q_c[ok])
        w_out.append(w_c[ok])

    e_arr = np.concatenate(e_out)[:n_events]
    q_arr = np.concatenate(q_out)[:n_events]
    w_arr = np.concatenate(w_out)[:n_events]
    q2_arr = np.maximum(q_arr ** 2 - w_arr ** 2, 0.0)
    return {
        "e_nu": e_arr,
        "q_mag": q_arr,
        "omega": w_arr,
        "q2": q2_arr,
        "has_cc": np.ones(n_events, dtype=bool),
        "is_nc": np.zeros(n_events, dtype=bool),
        "has_lep": np.ones(n_events, dtype=bool),
        "n_p": np.ones(n_events, dtype=np.int32),
        "n_n": np.zeros(n_events, dtype=np.int32),
        "n_pi": np.zeros(n_events, dtype=np.int32),
        "phi_q": rng.uniform(-math.pi, math.pi, size=n_events),
    }


def _kin_to_mock_scoring_rows(kin: Dict[str, np.ndarray], channel: str) -> tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, Any]]:
    """Build minimal ``(r_sub, phys, geo)`` chunk compatible with ``Stage23RuntimeTheoryHook``."""
    spec = get_channel_physics_spec(channel)
    n = int(len(kin["e_nu"]))
    e_nu = torch.tensor(kin["e_nu"], dtype=torch.float64)
    w_ev = torch.tensor(kin["omega"], dtype=torch.float64)
    q_mag = torch.tensor(kin["q_mag"], dtype=torch.float64)
    e_lep = (e_nu - w_ev).clamp_min(spec.lepton_mass_gev + 1e-3)
    p_lep = torch.sqrt((e_lep ** 2 - spec.lepton_mass_gev ** 2).clamp_min(1e-6))
    cos_l = ((e_nu ** 2 + p_lep ** 2 - q_mag ** 2) / (2.0 * e_nu * p_lep).clamp_min(1e-6)).clamp(-0.999, 0.999)
    sin_l = torch.sqrt((1.0 - cos_l ** 2).clamp_min(0.0))

    initial_p4 = torch.zeros((n, 2, 4), dtype=torch.float64)
    initial_p4[:, 0, 0] = e_nu
    initial_p4[:, 0, 3] = e_nu
    initial_p4[:, 1, 0] = M_NUCLEON_GEV

    p4 = torch.zeros((n, 2, 4), dtype=torch.float64)
    p4[:, 0, 0] = e_lep
    p4[:, 0, 1] = p_lep * sin_l
    p4[:, 0, 3] = p_lep * cos_l
    p4[:, 1, 0] = (M_NUCLEON_GEV + w_ev).clamp_min(M_NUCLEON_GEV)
    p4[:, 1, 1] = -p4[:, 0, 1]
    p4[:, 1, 3] = e_nu - p4[:, 0, 3]

    pdg = torch.zeros((n, 2), dtype=torch.long)
    pdg[:, 0] = spec.cc_lepton_pdg
    pdg[:, 1] = 2212
    slot_mask = torch.ones((n, 2), dtype=torch.bool)
    r_sub = {
        "W": torch.ones((n,), dtype=torch.float64),
        "initial_p4": initial_p4,
        "p4": p4,
        "pdg": pdg,
        "slot_mask": slot_mask,
    }
    phys = {"e_nu": e_nu, "pdg": pdg}
    geo = {"row_ok": torch.ones((n,), dtype=torch.bool)}
    return r_sub, phys, geo


class _MockRateHead(nn.Module):
    def __init__(self, h_dim: int = 8, n_shape: int = 2, rate_mode: str = "s_head_residual") -> None:
        super().__init__()
        self._n_shape = int(n_shape)
        self.n_shape = int(n_shape)
        self.rate_knots = int(n_shape) + 1
        self.rate_mode = rate_mode
        self.register_buffer("log_i_ref", torch.tensor(0.0, dtype=torch.float64))
        self.fc = nn.Linear(h_dim, 1 + n_shape)
        self.frozen_extra = nn.Parameter(torch.ones(2, dtype=torch.float32), requires_grad=False)
        with torch.no_grad():
            self.fc.weight.fill_(0.05)
            self.fc.bias.fill_(0.02)

    def eval_b_perp(self, e_ev: torch.Tensor) -> torch.Tensor:
        le = torch.log(e_ev.double().clamp_min(0.1))
        return torch.stack([le, le * le], dim=-1)[:, : self._n_shape]

    def forward(self, h1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.fc(h1.to(dtype=self.fc.weight.dtype)) + 0.0 * self.frozen_extra.sum()
        return out[:, 0], out[:, 1:]

    def delta_log_sigma(self, h1: torch.Tensor, e_grid: torch.Tensor) -> torch.Tensor:
        di, th = self.forward(h1)
        b_perp = self.eval_b_perp(e_grid.reshape(-1)).to(dtype=th.dtype)
        sh = torch.einsum("bs,es->be", th, b_perp)
        return di[:, None] + sh


class _MockComposition(nn.Module):
    def __init__(self, channels: tuple[str, ...], zdim: int = 4, h_dim: int = 8, rate_mode: str = "s_head_residual") -> None:
        super().__init__()
        self.reactions = {ch: {"idx": idx} for idx, ch in enumerate(channels)}
        self.prefix_proj = nn.Linear(zdim, h_dim)
        self.s_proj = nn.Linear(h_dim, 1)
        self.c_event_proj = nn.Linear(h_dim + 1, 1)
        self.rate_head = _MockRateHead(h_dim=h_dim, n_shape=2, rate_mode=rate_mode)
        with torch.no_grad():
            self.prefix_proj.weight.normal_(0.0, 0.2)
            self.s_proj.weight.normal_(0.0, 0.2)
            self.c_event_proj.weight.normal_(0.0, 0.2)

    def prefix_h1(self, channel: str, z: torch.Tensor) -> torch.Tensor:
        ch_off = 0.05 * float(self.reactions[channel]["idx"])
        return torch.tanh(self.prefix_proj(z.to(dtype=self.prefix_proj.weight.dtype)) + ch_off)

    def _log_sigma_from_h1(self, channel: str, h1: torch.Tensor, e_grid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        s_base = self.s_proj(h1) + 0.1 * torch.log(e_grid.to(dtype=h1.dtype).clamp_min(0.1))
        delta = self.rate_head.delta_log_sigma(h1, e_grid)
        return s_base + delta, s_base

    def fast_score_channel(
        self,
        channel: str,
        rows_d: Dict[str, Any],
        *,
        node_worlds: Any = None,
        want_mds_cache: bool = False,
        include_s_loss: bool = True,
    ) -> tuple[torch.Tensor, Dict[str, Any]]:
        z = rows_d["zp_free"][:, 0, :]
        h1 = self.prefix_h1(channel, z)
        e_ev = rows_d["initial_p4"][:, 0, 0].to(dtype=h1.dtype)
        feats = torch.cat([h1, torch.log(e_ev.clamp_min(0.1))[:, None]], dim=-1)
        cnll = (self.c_event_proj(feats)[:, 0] ** 2)
        if include_s_loss:
            cnll = cnll + 0.1 * (self.s_proj(h1)[:, 0] - 0.05 * torch.log(e_ev.clamp_min(0.1))) ** 2
        return cnll, {"masked_truth": torch.zeros(e_ev.shape[0], dtype=torch.bool)}


class _MockKinematics(nn.Module):
    def __init__(self, zdim: int = 4, fail_on_nll: bool = False) -> None:
        super().__init__()
        self.k_proj = nn.Linear(zdim + 1, 1)
        self.fail_on_nll = bool(fail_on_nll)
        with torch.no_grad():
            self.k_proj.weight.normal_(0.0, 0.2)

    def nll(self, enc: torch.Tensor, geo_d: Dict[str, Any], aux: float = 0.0) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if self.fail_on_nll:
            raise RuntimeError("Injected failure inside rt.k.nll to test finally restoration")
        v = self.k_proj(enc.to(dtype=self.k_proj.weight.dtype))[:, 0]
        nll59 = 0.5 * (v ** 2)
        return nll59.mean(), {"nll59": nll59}


def _make_mock_runtime(
    channels: tuple[str, ...],
    *,
    zdim: int = 4,
    rate_mode: str = "s_head_residual",
    e_lo: float = 0.15,
    e_hi: float = 6.0,
    allow_high_e_beyond_9_gev: bool = False,
    fail_on_nll: bool = False,
) -> Any:
    c_mod = _MockComposition(channels, zdim=zdim, rate_mode=rate_mode)
    k_mod = _MockKinematics(zdim=zdim, fail_on_nll=fail_on_nll)

    def _context(ch: str, tbl: Any, phys_d: Dict[str, Any]) -> torch.Tensor:
        return torch.log(phys_d["e_nu"].float().clamp_min(0.1))[:, None]

    return SimpleNamespace(
        device=torch.device("cpu"),
        zdim=zdim,
        ndial=2,
        c=c_mod,
        k=k_mod,
        ucat={"proxy_class": torch.zeros(10, dtype=torch.long)},
        zmap=None,
        k_trainer=None,
        context=_context,
        kmag_fn=None,
        scalar_fn=None,
        e_lo_support=e_lo,
        e_hi_support=e_hi,
        allow_high_e_beyond_9_gev=allow_high_e_beyond_9_gev,
        template_rows={ch: {"W": torch.ones(1)} for ch in channels},
    )


def test_critical3_rate_head_frozen_in_backward_neural(monkeypatch: pytest.MonkeyPatch) -> None:
    """[CRITICAL-3] ``rt.c.rate_head`` never receives gradients in ``backward_neural`` and restores ``requires_grad``."""
    import nutmeg.m2.kinematics as km

    monkeypatch.setattr(km, "set_lepton_chart", lambda ucat, ch, dev: None)
    monkeypatch.setattr(km, "pack_k_encoded", lambda ctx, rows_d, zmap: torch.cat([rows_d["zp_free"][:, 0, :].float(), ctx], dim=-1))

    channels = ("nu14_C12", "nu-14_C12")
    rt = _make_mock_runtime(channels, zdim=4, rate_mode="s_head_residual")
    hook = Stage23RuntimeTheoryHook(
        recipe="R9_full",
        lam_scale=0.5,
        channels=channels,
        min_cell_events=60,
        n_data_dof=40,
    )
    assert hook.enabled and hook.adapter is not None

    flux = FluxSpec.flat(0.20, 6.0, name="flat_test")
    z_cur = np.array([0.2, -0.15, 0.1, -0.05], dtype=np.float64)
    for idx, ch in enumerate(channels):
        n_ev = 1200
        kin = _make_synthetic_kinematics(n_ev, channel=ch, flux=flux, seed=101 + idx, non_born_amp=0.25)
        r_sub, phys, geo = _kin_to_mock_scoring_rows(kin, ch)
        e_lo_b = np.linspace(0.20, 5.5, 12)
        e_hi_b = e_lo_b + 0.5
        logq = np.zeros(n_ev, dtype=np.float64)
        ok0 = np.ones(n_ev, dtype=bool)
        sig0 = 1.2 if ch == "nu14_C12" else 0.55
        hook.adapter.register_outer_pool(ch, kin, flux, logq, ok0, sig0, min_cell_events=60)
        hook._round_state[ch] = {
            "source": "broadband",
            "mode": "generic_rate_head",
            "geo": [(r_sub, phys, geo)],
            "flux": flux,
            "e_lo_b": e_lo_b,
            "e_hi_b": e_hi_b,
            "logq": logq,
            "ok0": ok0,
            "sigma_tot_anchor": sig0,
        }

    # Caller intentionally passes ALL parameters including rate_head (unfiltered!)
    all_params = list(rt.c.parameters()) + list(rt.k.parameters())
    for p in all_params:
        p.grad = None
    orig_rh_flags = [bool(p.requires_grad) for p in rt.c.rate_head.parameters()]
    assert any(orig_rh_flags) and (not all(orig_rh_flags))

    res = hook.backward_neural(rt, all_params, z_cur)
    assert res["penalty_total"] > 0.0
    # Verify both pair-prior c_log_sigma and event weights were active
    assert any(abs(v) > 0.0 for v in res["diagnostics"]["pairs"][next(iter(res["diagnostics"]["pairs"]))].values() if isinstance(v, (int, float)))

    # rate_head must receive ZERO gradients & restore exact original requires_grad flags
    for p, flag in zip(rt.c.rate_head.parameters(), orig_rh_flags):
        assert p.grad is None, "rt.c.rate_head parameter received a theory gradient!"
        assert bool(p.requires_grad) is flag

    # Meanwhile rt.c.prefix_proj, rt.c.s_proj, rt.c.c_event_proj, and rt.k.k_proj MUST receive finite nonzero grads
    for mod in (rt.c.prefix_proj, rt.c.s_proj, rt.c.c_event_proj, rt.k.k_proj):
        assert any(p.grad is not None and float(p.grad.abs().max()) > 0.0 for p in mod.parameters())

    # Exception safety: requires_grad flags restored even if backward raises mid-flight
    rt.k.fail_on_nll = True
    with pytest.raises(RuntimeError, match="Injected failure"):
        hook.backward_neural(rt, all_params, z_cur)
    for p, flag in zip(rt.c.rate_head.parameters(), orig_rh_flags):
        assert bool(p.requires_grad) is flag


def test_high5_pair_prior_gauss_newton_curvature_parity_and_psd() -> None:
    """[HIGH-5] Pair-prior GN curvature is symmetric PSD and matches FD Jacobian + rate-derivative parity."""
    rng = np.random.default_rng(20261208)
    flux = FluxSpec.flat(0.20, 6.0, name="flat_pair")
    channels = ("nu14_Ar40", "nu12_Ar40", "nu14_C12", "nu-14_C12")

    n_ev = 1800
    d_xi = 6  # [0:4] shape/z' + [4:6] rate-spline modes
    kin_by_ch = {
        ch: _make_synthetic_kinematics(n_ev, channel=ch, flux=flux, seed=300 + i, non_born_amp=0.15)
        for i, ch in enumerate(channels)
    }

    # Linear shape scores + nonlinear log(sigma_tot) coupling across both z' and rate modes
    scores_by_ch: Dict[str, np.ndarray] = {}
    rate_vec_by_ch: Dict[str, np.ndarray] = {}
    rate_q_by_ch: Dict[str, np.ndarray] = {}
    sig0_by_ch = {"nu14_Ar40": 1.8, "nu12_Ar40": 1.75, "nu14_C12": 1.2, "nu-14_C12": 0.55}
    for i, ch in enumerate(channels):
        e_nu = kin_by_ch[ch]["e_nu"]
        s = rng.normal(scale=0.18, size=(n_ev, d_xi))
        s[:, 4] = 0.4 * (np.log(e_nu) - np.mean(np.log(e_nu)))
        s[:, 5] = 0.25 * (np.log(e_nu) ** 2 - np.mean(np.log(e_nu) ** 2))
        scores_by_ch[ch] = s
        rv = rng.normal(scale=0.25, size=d_xi)
        rv[4 + (i % 2)] += 0.65
        rate_vec_by_ch[ch] = rv
        a_q = rng.normal(scale=0.15, size=(d_xi, d_xi))
        rate_q_by_ch[ch] = 0.5 * (a_q + a_q.T)

    ok_by_ch = {ch: np.ones(n_ev, dtype=bool) for ch in channels}
    logq_by_ch = {ch: np.zeros(n_ev, dtype=np.float64) for ch in channels}

    def _eval_xi(xi: np.ndarray) -> tuple[Dict[str, np.ndarray], Dict[str, float], Dict[str, np.ndarray]]:
        lp_m: Dict[str, np.ndarray] = {}
        sig_m: Dict[str, float] = {}
        dls_m: Dict[str, np.ndarray] = {}
        for ch in channels:
            lp_m[ch] = scores_by_ch[ch] @ xi
            lsig = math.log(sig0_by_ch[ch]) + float(rate_vec_by_ch[ch] @ xi) + 0.5 * float(xi @ (rate_q_by_ch[ch] @ xi))
            sig_m[ch] = math.exp(lsig)
            dls_m[ch] = rate_vec_by_ch[ch] + rate_q_by_ch[ch] @ xi
        return lp_m, sig_m, dls_m

    # Test 1: Pair-only adapter (quadratic AND Huber, both anchor-paired and unpaired)
    for loss_shape, anchor_paired in (("quadratic", False), ("huber", True)):
        rec_pair_only = get_recipe("R10_full").with_overrides(
            born_mode="none",
            use_cone=False,
            lam_born=0.0,
            lam_cone=0.0,
            use_lfu=True,
            use_charge_sym=True,
            lam_lfu=0.8,
            lam_charge=0.8,
            loss_shape=loss_shape,
            huber_delta=1.2,
            pair_anchor_diff=anchor_paired,
        )
        ad_pair = Stage23TheoryAdapter(rec_pair_only, n_data_dof=40)
        for ch in channels:
            ad_pair.register_outer_pool(
                ch, kin_by_ch[ch], flux, logq_by_ch[ch], ok_by_ch[ch], sig0_by_ch[ch], min_cell_events=60
            )

        xi0 = np.array([0.12, -0.09, 0.07, -0.04, 0.18, -0.14], dtype=np.float64)
        lp0, sig0, dls0 = _eval_xi(xi0)
        gn = ad_pair.eval_xi_gn_terms(lp0, ok_by_ch, scores_by_ch, sig0, dls0)
        H = gn["H_th_xi"]
        g = gn["g_th_xi"]

        # Symmetry, strict PSD, and nonzero curvature along pure rate modes
        np.testing.assert_allclose(H, H.T, atol=1e-13)
        eigs = np.linalg.eigvalsh(H)
        assert float(np.min(eigs)) >= -1e-11
        assert float(np.max(eigs)) > 1e-2
        assert float(H[4, 4]) > 1e-2 and float(H[5, 5]) > 1e-2

        # Exact gradient parity vs finite difference
        eps = 1e-6
        g_fd = np.zeros(d_xi, dtype=np.float64)
        for j in range(d_xi):
            ej = np.zeros(d_xi, dtype=np.float64)
            ej[j] = eps
            lpp, sp, _ = _eval_xi(xi0 + ej)
            lpm, sm, _ = _eval_xi(xi0 - ej)
            pp = ad_pair.evaluate_penalty_and_event_weights(lpp, ok_by_ch, sp, want_grad=False)["penalty_total"]
            pm = ad_pair.evaluate_penalty_and_event_weights(lpm, ok_by_ch, sm, want_grad=False)["penalty_total"]
            g_fd[j] = (pp - pm) / (2.0 * eps)
        np.testing.assert_allclose(g, g_fd, rtol=1e-5, atol=1e-6)

        # Independent finite-difference Jacobian J_diff_xi parity check for pair-prior GN Hessian
        def _z_diff_vector(xi_v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            lpi, sigi, _ = _eval_xi(xi_v)
            w_m = {
                ch: ad_pair._is_weights(lpi[ch], ad_pair.pools[ch].logq, ok_by_ch[ch])[0]
                for ch in channels
            }
            z_parts: List[np.ndarray] = []
            wt_parts: List[np.ndarray] = []
            for rel, ca, cb, lam_r in (
                ("lfu", "nu14_Ar40", "nu12_Ar40", rec_pair_only.lam_lfu),
                ("charge_sym", "nu14_C12", "nu-14_C12", rec_pair_only.lam_charge),
            ):
                ga = ad_pair.pools[ca].born_geom
                gb = ad_pair.pools[cb].born_geom
                lam_eff = float(lam_r) * ad_pair._pair_dof_scale(ca, cb, ga, gb)
                key_b = {
                    (round(float(gb.cell_q_center[jb]), 4), round(float(gb.cell_w_center[jb]), 4), bool(gb.cell_is_cc[jb])): jb
                    for jb in range(gb.n_cells)
                }
                for ia in range(ga.n_cells):
                    kc = (round(float(ga.cell_q_center[ia]), 4), round(float(ga.cell_w_center[ia]), 4), bool(ga.cell_is_cc[ia]))
                    if kc not in key_b:
                        continue
                    jb = key_b[kc]
                    Ma = sigi[ca] * (w_m[ca][ga.cell_event_indices[ia]] @ ga.event_pk[ga.cell_event_indices[ia]])
                    Mb = sigi[cb] * (w_m[cb][gb.cell_event_indices[jb]] @ gb.event_pk[gb.cell_event_indices[jb]])
                    cba_a = ga.cba_map_list[ia] @ Ma
                    cba_b = gb.cba_map_list[jb] @ Mb
                    if anchor_paired:
                        cba_a = cba_a - ga.cell_cba_anchor[ia]
                        cba_b = cba_b - gb.cell_cba_anchor[jb]
                    R_mat, L_inv = _pair_cell_operator(ga, ia, gb, jb, rel)
                    zd = L_inv @ (R_mat @ (cba_a - cba_b))
                    if loss_shape == "quadratic":
                        wh = np.ones_like(zd)
                    else:
                        wh = np.minimum(1.0, float(rec_pair_only.huber_delta) / np.maximum(np.abs(zd), 1e-12))
                    z_parts.append(zd)
                    wt_parts.append(lam_eff * wh)
            return np.concatenate(z_parts), np.concatenate(wt_parts)

        z0, wt0 = _z_diff_vector(xi0)
        J_fd = np.zeros((z0.size, d_xi), dtype=np.float64)
        for j in range(d_xi):
            ej = np.zeros(d_xi, dtype=np.float64)
            ej[j] = eps
            zp, _ = _z_diff_vector(xi0 + ej)
            zm, _ = _z_diff_vector(xi0 - ej)
            J_fd[:, j] = (zp - zm) / (2.0 * eps)

        H_fd = J_fd.T @ (wt0[:, None] * J_fd)
        g_from_j = J_fd.T @ (wt0 * z0)
        np.testing.assert_allclose(g, g_from_j, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(H, H_fd, rtol=1e-5, atol=1e-6)

    # Test 2: Full R10_full (Born + Cone + LFU + Charge-Sym) has strictly larger curvature than Born+Cone alone
    ad_full = Stage23TheoryAdapter(get_recipe("R10_full"), n_data_dof=40)
    ad_single = Stage23TheoryAdapter(
        get_recipe("R10_full").with_overrides(use_lfu=False, use_charge_sym=False), n_data_dof=40
    )
    for ad in (ad_full, ad_single):
        for ch in channels:
            ad.register_outer_pool(
                ch, kin_by_ch[ch], flux, logq_by_ch[ch], ok_by_ch[ch], sig0_by_ch[ch], min_cell_events=60
            )
    lp0, sig0, dls0 = _eval_xi(np.array([0.1, -0.08, 0.05, -0.02, 0.15, -0.1]))
    gn_full = ad_full.eval_xi_gn_terms(lp0, ok_by_ch, scores_by_ch, sig0, dls0)
    gn_single = ad_single.eval_xi_gn_terms(lp0, ok_by_ch, scores_by_ch, sig0, dls0)
    H_diff = gn_full["H_th_xi"] - gn_single["H_th_xi"]
    assert float(np.min(np.linalg.eigvalsh(0.5 * (H_diff + H_diff.T)))) >= -1e-11
    assert float(np.trace(H_diff)) > 1e-2


def test_medium1_nu14_p_channel_support_in_hook_and_adapter(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[MEDIUM-1] ``nu14_p`` works cleanly in ``Stage23RuntimeTheoryHook`` while keeping defaults backward-compatible."""
    import nutmeg.m2.kinematics as km

    assert DEFAULT_ADAPTATION_THEORY_CHANNELS == ("nu14_Ar40", "nu12_Ar40", "nu14_C12", "nu-14_C12")

    monkeypatch.setattr(km, "set_lepton_chart", lambda ucat, ch, dev: None)
    monkeypatch.setattr(
        km, "pack_k_encoded", lambda ctx, rows_d, zmap: torch.cat([rows_d["zp_free"][:, 0, :].float(), ctx], dim=-1)
    )

    flux = FluxSpec.flat(0.20, 6.0, name="flat_p")

    def _fake_sample_channel_events(m_wrap, ch, tmpl, e_draws, z_cur, device, seed=0, chunk=1024, keep_scoring_rows=True):
        kin = _make_synthetic_kinematics(len(e_draws), channel=ch, flux=flux, seed=int(seed) + 7, non_born_amp=0.2)
        r_sub, _, _ = _kin_to_mock_scoring_rows(kin, ch)
        return {
            "pdg": r_sub["pdg"].numpy(),
            "p4_lab": r_sub["p4"].numpy(),
            "slot_mask": r_sub["slot_mask"].numpy(),
            "initial_p4": r_sub["initial_p4"].numpy(),
            "scoring_rows": r_sub,
        }

    monkeypatch.setattr(adapt_theory, "sample_channel_events_for_theory", _fake_sample_channel_events)

    channels = ("nu14_Ar40", "nu14_C12", "nu14_p")
    rt = _make_mock_runtime(channels, zdim=4, rate_mode="s_head_residual")
    rt.build_pool_geometry_chunks_channel = lambda ch, rows_dict, chunk=2048: [
        _kin_to_mock_scoring_rows(
            {
                "e_nu": rows_dict["initial_p4"][:, 0, 0].numpy(),
                "omega": (rows_dict["initial_p4"][:, 0, 0] - rows_dict["p4"][:, 0, 0]).numpy(),
                "q_mag": np.sqrt(
                    np.maximum(
                        (rows_dict["initial_p4"][:, 0, 3].numpy() - rows_dict["p4"][:, 0, 3].numpy()) ** 2
                        + rows_dict["p4"][:, 0, 1].numpy() ** 2,
                        1e-6,
                    )
                ),
            },
            ch,
        )
    ]

    # Verify _load_template_row supports template_rows, p_template_row, and shard discovery
    hook = Stage23RuntimeTheoryHook(
        recipe="R10_full",
        lam_scale=0.5,
        pool_events=1200,
        channels=("nu14_p",),
        min_cell_events=50,
        n_data_dof=30,
    )
    assert hook._load_template_row("nu14_p", rt) is not None

    rt_p_attr = SimpleNamespace(p_template_row={"W": torch.tensor([2.0])})
    hook2 = Stage23RuntimeTheoryHook(recipe="R10_full", channels=("nu14_p",))
    assert float(hook2._load_template_row("nu14_p", rt_p_attr)["W"].item()) == 2.0

    # Refresh broadband pool on nu14_p + score Born/Cone GN + backward_neural
    z_cur = np.array([0.1, -0.1, 0.05, -0.05], dtype=np.float64)
    active = hook.refresh_outer_pools(rt, z_cur, seed=555)
    assert active == ["nu14_p"]
    assert hook.adapter.pools["nu14_p"].born_geom.n_cells >= 1

    # Optional p_spline + rate_cfg.slice_p support
    class _StubPSpline:
        n_knots = 2

        @staticmethod
        def eval_basis(e_mid: np.ndarray) -> np.ndarray:
            le = np.log(np.maximum(e_mid, 0.1))
            return np.column_stack([np.ones_like(le), le - np.mean(le)])

    rate_cfg = SimpleNamespace(slice_ar40=slice(4, 4), slice_c12=slice(4, 4), k_p=2, slice_p=slice(4, 6))
    th_p = np.array([0.05, -0.03], dtype=np.float64)

    gn_p = hook.eval_xi_gn_terms(
        rt,
        z_cur,
        theta_rate_p=th_p,
        p_spline=_StubPSpline(),
        rate_cfg=rate_cfg,
        d_xi=6,
    )
    assert "nu14_p" in gn_p["diagnostics"]["channels"]
    assert gn_p["diagnostics"]["pairs"] == {}
    assert gn_p["g_th_xi"].shape == (6,)
    assert gn_p["H_th_xi"].shape == (6, 6)
    np.testing.assert_allclose(gn_p["H_th_xi"], gn_p["H_th_xi"].T, atol=1e-12)
    assert float(np.min(np.linalg.eigvalsh(gn_p["H_th_xi"]))) >= -1e-11

    pen_only = hook.eval_penalty_only(rt, z_cur, theta_rate_p=th_p, p_spline=_StubPSpline(), rate_cfg=rate_cfg)
    assert abs(pen_only["penalty_total"] - gn_p["penalty_total"]) < 1e-11

    all_params = list(rt.c.parameters()) + list(rt.k.parameters())
    for p in all_params:
        p.grad = None
    bw = hook.backward_neural(rt, all_params, z_cur, theta_rate_p=th_p, p_spline=_StubPSpline(), rate_cfg=rate_cfg)
    assert abs(bw["penalty_total"] - gn_p["penalty_total"]) < 1e-11
    for p in rt.c.rate_head.parameters():
        assert p.grad is None


def test_low1_allow_high_e_beyond_9_gev_guardrail_and_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    """[LOW-1] Default enforces ``<= 9.0 GeV`` strictly; ``allow_high_e_beyond_9_gev=True`` unlocks up to ``e_hi_support``."""
    import nutmeg.m2.kinematics as km

    # 1. Default strict <= 9.0 GeV guardrail remains intact everywhere
    ad_def = build_default_stage23_theory_adapter()
    assert ad_def is not None and ad_def.allow_high_e_beyond_9_gev is False

    hook_strict = Stage23RuntimeTheoryHook(e_lo=0.15, e_hi=25.0)
    assert hook_strict.allow_high_e_beyond_9_gev is False
    assert hook_strict.e_hi == 9.0
    assert hook_strict.config_summary()["e_hi_gev"] == 9.0
    assert hook_strict.config_summary()["allow_high_e_beyond_9_gev"] is False

    with pytest.raises(ValueError, match="9.0 GeV"):
        FluxSpec.flat(0.15, 25.0, name="too_high")
    assert make_broadband_flat_external_flux(e_lo=0.15, e_hi=25.0).e_max_support == 9.0

    # 2. Explicit opt-in clamps to min(e_hi, getattr(runtime, "e_hi_support", 50.0))
    hook_open_default_rt = Stage23RuntimeTheoryHook(e_lo=0.15, e_hi=80.0, allow_high_e_beyond_9_gev=True)
    assert hook_open_default_rt.e_hi == 50.0

    rt_35 = SimpleNamespace(e_hi_support=35.0)
    hook_open_35 = Stage23RuntimeTheoryHook(
        e_lo=0.15, e_hi=45.0, allow_high_e_beyond_9_gev=True, runtime=rt_35
    )
    assert hook_open_35.e_hi == 35.0

    args_ns = SimpleNamespace(
        theory_recipe="R10_full",
        theory_lam_scale=0.5,
        theory_flux_mode="broadband",
        theory_e_lo=0.15,
        theory_e_hi=28.0,
        theory_pool_events=1024,
        theory_max_dof_scale=1.0,
        theory_channels="nu14_C12",
    )
    hook_from_args_strict = Stage23RuntimeTheoryHook.from_args(args_ns, n_data_dof=40)
    assert hook_from_args_strict.e_hi == 9.0

    hook_from_args_high = Stage23RuntimeTheoryHook.from_args(
        args_ns, n_data_dof=40, allow_high_e_beyond_9_gev=True, runtime=rt_35
    )
    assert hook_from_args_high.e_hi == 28.0
    assert hook_from_args_high.config_summary()["allow_high_e_beyond_9_gev"] is True

    # 3. End-to-end broadband pool refresh & scoring beyond 9.0 GeV when allow_high_e_beyond_9_gev=True
    monkeypatch.setattr(km, "set_lepton_chart", lambda ucat, ch, dev: None)
    monkeypatch.setattr(
        km, "pack_k_encoded", lambda ctx, rows_d, zmap: torch.cat([rows_d["zp_free"][:, 0, :].float(), ctx], dim=-1)
    )
    flux_30 = FluxSpec.flat(0.15, 30.0, name="flat_30", allow_high_e=True)

    def _fake_sample_high_e(m_wrap, ch, tmpl, e_draws, z_cur, device, seed=0, chunk=1024, keep_scoring_rows=True):
        kin = _make_synthetic_kinematics(len(e_draws), channel=ch, flux=flux_30, seed=int(seed) + 19)
        r_sub, _, _ = _kin_to_mock_scoring_rows(kin, ch)
        return {
            "pdg": r_sub["pdg"].numpy(),
            "p4_lab": r_sub["p4"].numpy(),
            "slot_mask": r_sub["slot_mask"].numpy(),
            "initial_p4": r_sub["initial_p4"].numpy(),
            "scoring_rows": r_sub,
        }

    monkeypatch.setattr(adapt_theory, "sample_channel_events_for_theory", _fake_sample_high_e)

    rt_high = _make_mock_runtime(
        ("nu14_C12",),
        zdim=4,
        e_lo=0.15,
        e_hi=30.0,
        allow_high_e_beyond_9_gev=True,
    )
    rt_high.build_pool_geometry_chunks_channel = lambda ch, rows_dict, chunk=2048: [
        _kin_to_mock_scoring_rows(
            {
                "e_nu": rows_dict["initial_p4"][:, 0, 0].numpy(),
                "omega": (rows_dict["initial_p4"][:, 0, 0] - rows_dict["p4"][:, 0, 0]).numpy(),
                "q_mag": np.sqrt(
                    np.maximum(
                        (rows_dict["initial_p4"][:, 0, 3].numpy() - rows_dict["p4"][:, 0, 3].numpy()) ** 2
                        + rows_dict["p4"][:, 0, 1].numpy() ** 2,
                        1e-6,
                    )
                ),
            },
            ch,
        )
    ]

    hook_high = Stage23RuntimeTheoryHook(
        recipe="R10_full",
        lam_scale=0.5,
        e_lo=0.15,
        e_hi=30.0,
        pool_events=1200,
        channels=("nu14_C12",),
        min_cell_events=40,
        n_data_dof=40,
        allow_high_e_beyond_9_gev=True,
        runtime=rt_high,
    )
    z_cur = np.zeros(4, dtype=np.float64)
    active = hook_high.refresh_outer_pools(rt_high, z_cur, seed=99)
    assert active == ["nu14_C12"]
    pool = hook_high.adapter.pools["nu14_C12"]
    assert pool.flux.e_hi == 30.0
    assert float(np.max(pool.kin["e_nu"])) > 9.0
    assert pool.born_geom.n_cells >= 1

    gn = hook_high.eval_xi_gn_terms(rt_high, z_cur, d_xi=4)
    assert math.isfinite(gn["penalty_total"])
    assert np.all(np.isfinite(gn["g_th_xi"]))
    assert float(np.min(np.linalg.eigvalsh(gn["H_th_xi"]))) >= -1e-11


def test_r2_backward_neural_continuous_energy_adjoint_fd_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """``backward_neural`` differentiates ``RateHeadM2`` at exact continuous event energies (hoisted & non-hoisted)."""
    import nutmeg.m2.kinematics as km

    monkeypatch.setattr(km, "set_lepton_chart", lambda ucat, ch, dev: None)
    monkeypatch.setattr(
        km,
        "pack_k_encoded",
        lambda ctx, rows_d, zmap: torch.cat([rows_d["zp_free"][:, 0, :].float(), ctx], dim=-1),
    )

    channels = ("nu14_C12", "nu-14_C12")
    flux = FluxSpec.flat(0.20, 6.0, name="flat_adjoint")
    z_cur = np.array([0.25, -0.15, 0.12, -0.08], dtype=np.float64)
    # Fine broadband grid so _eval_all_channels forward weights match continuous-energy evaluation,
    # plus a separate 4-bin coarse check below proving hoisted == non-hoisted continuous-E to < 1e-12.
    edges_fine = np.linspace(0.20, 6.00, 291, dtype=np.float64)
    e_lo_b, e_hi_b = edges_fine[:-1], edges_fine[1:]

    def _continuous_penalty_at_fixed_pools(hook_obj: Stage23RuntimeTheoryHook, rt_obj: Any, z_vec: np.ndarray) -> float:
        assert hook_obj.adapter is not None
        z_t = torch.as_tensor(z_vec, dtype=torch.float32)
        lp_by_ch: Dict[str, np.ndarray] = {}
        ok_by_ch: Dict[str, np.ndarray] = {}
        sig_by_ch: Dict[str, float] = {}
        with torch.no_grad():
            for ch, st in hook_obj._round_state.items():
                r_info = hook_obj._channel_flat_rate_info_torch(rt_obj, ch, z_t, e_lo_b=st["e_lo_b"], e_hi_b=st["e_hi_b"])
                sig_by_ch[ch] = float(r_info["sigma_flat_1e38"].item())
                ls_flat = r_info["log_sigma_flat"]
                h1_l = rt_obj.c.prefix_h1(ch, z_t[None, :])
                lp_chunks = []
                ok_chunks = []
                for r_sub, phys, geo in st["geo"]:
                    bsz = int(r_sub["W"].shape[0])
                    rows_d = dict(r_sub, zp_free=z_t.view(1, 1, 4).expand(bsz, 1, 4))
                    _, k_out = rt_obj.k.nll(km.pack_k_encoded(rt_obj.context(ch, None, phys), rows_d, None), geo)
                    cnll, _ = rt_obj.c.fast_score_channel(ch, rows_d, include_s_loss=True)
                    e_ev = rows_d["initial_p4"][:, 0, 0].double()
                    delta_cont = rt_obj.c.rate_head.delta_log_sigma(h1_l, e_ev[None, :])[0].double()
                    lp_chunks.append((-(k_out["nll59"].double() + cnll.double()) + delta_cont - ls_flat).cpu().numpy())
                    ok_chunks.append(geo["row_ok"].cpu().numpy().astype(bool))
                lp_by_ch[ch] = np.concatenate(lp_chunks)
                ok_by_ch[ch] = np.concatenate(ok_chunks) & st["ok0"]
        return float(
            hook_obj.adapter.evaluate_penalty_and_event_weights(lp_by_ch, ok_by_ch, sig_by_ch, want_grad=False)[
                "penalty_total"
            ]
        )

    grads_by_hoist: Dict[bool, np.ndarray] = {}
    for can_hoist in (True, False):
        torch.manual_seed(20261215)
        rt = _make_mock_runtime(channels, zdim=4, rate_mode="s_head_residual")
        rt.c = rt.c.double()
        rt.k = rt.k.double()
        if not can_hoist:
            delattr(rt.c.rate_head, "n_shape")

        hook = Stage23RuntimeTheoryHook(
            recipe="R10_full",
            lam_scale=0.5,
            channels=channels,
            min_cell_events=40,
            n_data_dof=40,
        )
        assert hook.adapter is not None
        for idx, ch in enumerate(channels):
            n_ev = 400
            kin = _make_synthetic_kinematics(n_ev, channel=ch, flux=flux, seed=910 + idx, non_born_amp=0.3)
            c1 = [
                _kin_to_mock_scoring_rows({k: v[:200] for k, v in kin.items()}, ch),
                _kin_to_mock_scoring_rows({k: v[200:] for k, v in kin.items()}, ch),
            ]
            with torch.no_grad():
                z_t0 = torch.as_tensor(z_cur, dtype=torch.float32)
                r_info = hook._channel_flat_rate_info_torch(rt, ch, z_t0, e_lo_b=e_lo_b, e_hi_b=e_hi_b)
                h1_0 = rt.c.prefix_h1(ch, z_t0[None, :])
                lp0_parts = []
                for r_sub, phys, geo in c1:
                    bsz = int(r_sub["W"].shape[0])
                    rows_d = dict(r_sub, zp_free=z_t0.view(1, 1, 4).expand(bsz, 1, 4))
                    _, k_out = rt.k.nll(km.pack_k_encoded(rt.context(ch, None, phys), rows_d, None), geo)
                    cnll, _ = rt.c.fast_score_channel(ch, rows_d, include_s_loss=True)
                    e_ev = rows_d["initial_p4"][:, 0, 0].double()
                    delta_0 = rt.c.rate_head.delta_log_sigma(h1_0, e_ev[None, :])[0].double()
                    lp0_parts.append((-(k_out["nll59"].double() + cnll.double()) + delta_0 - r_info["log_sigma_flat"]).cpu().numpy())
                lp0 = np.concatenate(lp0_parts)
                ok0 = np.ones(n_ev, dtype=bool)
                sig0 = float(r_info["sigma_flat_1e38"].item())
            hook.adapter.register_outer_pool(ch, kin, flux, lp0, ok0, sig0, min_cell_events=40)
            hook._round_state[ch] = {
                "source": "broadband",
                "mode": "generic_rate_head",
                "geo": c1,
                "flux": flux,
                "e_lo_b": e_lo_b,
                "e_hi_b": e_hi_b,
                "logq": lp0,
                "ok0": ok0,
                "sigma_tot_anchor": sig0,
            }

        z_eval = z_cur + np.array([0.08, -0.06, 0.05, -0.04], dtype=np.float64)
        all_params = list(rt.c.parameters()) + list(rt.k.parameters())
        for p in all_params:
            p.grad = None
        bw = hook.backward_neural(rt, all_params, z_eval)
        assert bw["penalty_total"] > 0.0
        g_analytic = rt.c.prefix_proj.weight.grad.detach().clone().cpu().numpy()
        assert np.max(np.abs(g_analytic)) > 1e-4
        grads_by_hoist[can_hoist] = g_analytic

        eps = 1e-5
        w_orig = rt.c.prefix_proj.weight.detach().clone()
        g_fd = np.zeros_like(g_analytic)
        for r in range(g_analytic.shape[0]):
            for c_idx in range(g_analytic.shape[1]):
                with torch.no_grad():
                    rt.c.prefix_proj.weight.copy_(w_orig)
                    rt.c.prefix_proj.weight[r, c_idx] += eps
                p_plus = _continuous_penalty_at_fixed_pools(hook, rt, z_eval)
                with torch.no_grad():
                    rt.c.prefix_proj.weight.copy_(w_orig)
                    rt.c.prefix_proj.weight[r, c_idx] -= eps
                p_minus = _continuous_penalty_at_fixed_pools(hook, rt, z_eval)
                g_fd[r, c_idx] = (p_plus - p_minus) / (2.0 * eps)
        with torch.no_grad():
            rt.c.prefix_proj.weight.copy_(w_orig)

        rel_err = np.linalg.norm(g_analytic - g_fd) / max(np.linalg.norm(g_fd), 1e-12)
        assert rel_err < 3e-4, f"can_hoist={can_hoist}: continuous-energy backward_neural FD rel_err={rel_err:.3e}"

    np.testing.assert_allclose(grads_by_hoist[True], grads_by_hoist[False], rtol=1e-12, atol=1e-12)


def test_r2_eval_xi_gn_terms_strict_channel_nan_mask_and_born_deadzone() -> None:
    """[M-4, L-1, LOW-R2-1] Strict channel check, ``~ok`` NaN immunity in ``g_th``, and Born deadzone mask."""
    rng = np.random.default_rng(20261209)
    flux = FluxSpec.flat(0.20, 6.0, name="flat_dz")
    channels = ("nu14_C12", "nu-14_C12")
    n_ev = 600
    d_xi = 4

    ad = Stage23TheoryAdapter(
        get_recipe("R10_full").with_overrides(
            born_mode="rate_coupled",
            use_cone=False,
            use_lfu=False,
            use_charge_sym=False,
            loss_shape="deadzone_huber",
            born_deadzone_tau=100.0,  # Deadzone larger than every |z_born| -> exact 0 curvature!
        ),
        n_data_dof=40,
    )
    lp_by_ch: Dict[str, np.ndarray] = {}
    ok_by_ch: Dict[str, np.ndarray] = {}
    scores_by_ch: Dict[str, np.ndarray] = {}
    sig_by_ch: Dict[str, float] = {}
    dls_by_ch: Dict[str, np.ndarray] = {}
    for idx, ch in enumerate(channels):
        kin = _make_synthetic_kinematics(n_ev, channel=ch, flux=flux, seed=800 + idx, non_born_amp=0.2)
        ok0 = np.ones(n_ev, dtype=bool)
        logq = np.zeros(n_ev, dtype=np.float64)
        ad.register_outer_pool(ch, kin, flux, logq, ok0, 1.0, min_cell_events=40)
        lp_by_ch[ch] = rng.normal(0.0, 0.2, size=n_ev)
        ok_arr = np.ones(n_ev, dtype=bool)
        ok_arr[:25] = False
        ok_by_ch[ch] = ok_arr
        sc = rng.normal(0.0, 0.3, size=(n_ev, d_xi))
        scores_by_ch[ch] = sc
        sig_by_ch[ch] = 1.0
        dls_by_ch[ch] = rng.normal(0.0, 0.1, size=d_xi)

    # 1. Missing channel in scores_xi_by_ch must raise ValueError (M-4)
    scores_missing = {"nu14_C12": scores_by_ch["nu14_C12"]}
    with pytest.raises(ValueError, match="missing|absent"):
        ad.eval_xi_gn_terms(lp_by_ch, ok_by_ch, scores_missing, sig_by_ch, dls_by_ch)

    # 2. Born deadzone mask: |z_b| <= tau_dz -> exact 0 penalty, 0 gradient, and 0 Born Hessian (LOW-R2-1)
    gn_dz = ad.eval_xi_gn_terms(lp_by_ch, ok_by_ch, scores_by_ch, sig_by_ch, dls_by_ch)
    assert gn_dz["penalty_total"] == 0.0
    np.testing.assert_allclose(gn_dz["g_th_xi"], 0.0, atol=1e-14)
    np.testing.assert_allclose(gn_dz["H_th_xi"], 0.0, atol=1e-14)

    # 3. ~ok NaN immunity in g_th (L-1): NaN on ~ok rows must not poison g_th or H_th
    ad_act = Stage23TheoryAdapter(
        get_recipe("R10_full").with_overrides(
            born_mode="rate_coupled",
            use_cone=False,
            use_lfu=False,
            use_charge_sym=False,
            loss_shape="deadzone_huber",
            born_deadzone_tau=0.01,
        ),
        n_data_dof=40,
    )
    for ch in channels:
        ad_act.register_outer_pool(
            ch, ad.pools[ch].kin, flux, np.zeros(n_ev), np.ones(n_ev, dtype=bool), 1.0, min_cell_events=40
        )
    scores_clean = {ch: np.where(ok_by_ch[ch][:, None], scores_by_ch[ch], 0.0) for ch in channels}
    scores_nan = {ch: np.where(ok_by_ch[ch][:, None], scores_by_ch[ch], np.nan) for ch in channels}
    gn_clean = ad_act.eval_xi_gn_terms(lp_by_ch, ok_by_ch, scores_clean, sig_by_ch, dls_by_ch)
    gn_nan = ad_act.eval_xi_gn_terms(lp_by_ch, ok_by_ch, scores_nan, sig_by_ch, dls_by_ch)
    assert np.all(np.isfinite(gn_nan["g_th_xi"]))
    assert np.all(np.isfinite(gn_nan["H_th_xi"]))
    np.testing.assert_allclose(gn_nan["g_th_xi"], gn_clean["g_th_xi"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(gn_nan["H_th_xi"], gn_clean["H_th_xi"], rtol=1e-12, atol=1e-12)
    assert float(np.trace(gn_clean["H_th_xi"])) > 1e-4


def test_r2_hybrid_high_e_grid_and_stratified_sampling(monkeypatch: pytest.MonkeyPatch) -> None:
    """[MEDIUM-R2-1] ``make_broadband_flat_external_flux`` kwarg parity & hybrid ``[0.15, 50.0]`` grid + 50/50 strata."""
    import nutmeg.m2.kinematics as km

    fl_kw1 = make_broadband_flat_external_flux(e_lo=0.15, e_hi=50.0, allow_high_e=True)
    fl_kw2 = make_broadband_flat_external_flux(e_lo=0.15, e_hi=50.0, allow_high_e_beyond_9_gev=True)
    assert fl_kw1.e_max_support == 50.0
    assert fl_kw2.e_max_support == 50.0

    monkeypatch.setattr(km, "set_lepton_chart", lambda ucat, ch, dev: None)
    monkeypatch.setattr(
        km, "pack_k_encoded", lambda ctx, rows_d, zmap: torch.cat([rows_d["zp_free"][:, 0, :].float(), ctx], dim=-1)
    )
    captured_draws: List[np.ndarray] = []

    def _fake_sample_strat(m_wrap, ch, tmpl, e_draws, z_cur, device, seed=0, chunk=1024, keep_scoring_rows=True):
        captured_draws.append(np.asarray(e_draws, dtype=np.float64).copy())
        flux_50 = FluxSpec.flat(0.15, 50.0, name="flat_50", allow_high_e=True)
        kin = _make_synthetic_kinematics(len(e_draws), channel=ch, flux=flux_50, seed=int(seed) + 33)
        kin["e_nu"] = np.asarray(e_draws, dtype=np.float64).copy()
        r_sub, _, _ = _kin_to_mock_scoring_rows(kin, ch)
        return {
            "pdg": r_sub["pdg"].numpy(),
            "p4_lab": r_sub["p4"].numpy(),
            "slot_mask": r_sub["slot_mask"].numpy(),
            "initial_p4": r_sub["initial_p4"].numpy(),
            "scoring_rows": r_sub,
        }

    monkeypatch.setattr(adapt_theory, "sample_channel_events_for_theory", _fake_sample_strat)
    rt_50 = _make_mock_runtime(("nu14_C12",), zdim=4, e_lo=0.15, e_hi=50.0, allow_high_e_beyond_9_gev=True)
    rt_50.build_pool_geometry_chunks_channel = lambda ch, rows_dict, chunk=2048: [
        _kin_to_mock_scoring_rows(
            {
                "e_nu": rows_dict["initial_p4"][:, 0, 0].numpy(),
                "omega": (rows_dict["initial_p4"][:, 0, 0] - rows_dict["p4"][:, 0, 0]).numpy(),
                "q_mag": np.sqrt(
                    np.maximum(
                        (rows_dict["initial_p4"][:, 0, 3].numpy() - rows_dict["p4"][:, 0, 3].numpy()) ** 2
                        + rows_dict["p4"][:, 0, 1].numpy() ** 2,
                        1e-6,
                    )
                ),
            },
            ch,
        )
    ]

    hook_50 = Stage23RuntimeTheoryHook(
        recipe="R10_full",
        lam_scale=0.5,
        e_lo=0.15,
        e_hi=50.0,
        pool_events=2048,
        channels=("nu14_C12",),
        min_cell_events=40,
        n_data_dof=40,
        allow_high_e_beyond_9_gev=True,
        runtime=rt_50,
    )
    active = hook_50.refresh_outer_pools(rt_50, np.zeros(4, dtype=np.float64), seed=42)
    assert active == ["nu14_C12"]
    st = hook_50._round_state["nu14_C12"]
    e_lo_b = st["e_lo_b"]
    e_hi_b = st["e_hi_b"]
    n_lo_bins = int(np.sum(e_hi_b <= 6.0 + 1e-12))
    n_hi_bins = int(np.sum(e_lo_b >= 6.0 - 1e-12))
    assert n_lo_bins >= 70
    assert n_hi_bins >= 30
    assert float(e_hi_b[-1]) == pytest.approx(50.0)
    assert len(captured_draws) == 1
    frac_le_6 = float(np.mean(captured_draws[0] <= 6.0))
    assert 0.45 <= frac_le_6 <= 0.55


def test_stratified_outer_pool_aligns_kept_indices_on_dropped_event(monkeypatch: pytest.MonkeyPatch) -> None:
    """Dropped events in ``sample_channel_events`` must slice ``w0_strat``/``log_p_over_q`` via ``kept_indices``."""
    import nutmeg.m2.kinematics as km

    monkeypatch.setattr(km, "set_lepton_chart", lambda ucat, ch, dev: None)
    monkeypatch.setattr(
        km, "pack_k_encoded", lambda ctx, rows_d, zmap: torch.cat([rows_d["zp_free"][:, 0, :].float(), ctx], dim=-1)
    )

    drop_mode = {"with_kept": True, "dropped_idx": 17}

    def _fake_sample_drop(m_wrap, ch, tmpl, e_draws, z_cur, device, seed=0, chunk=1024, keep_scoring_rows=True):
        n_tot = len(e_draws)
        keep_idx = np.delete(np.arange(n_tot, dtype=np.int64), int(drop_mode["dropped_idx"]))
        e_kept = np.asarray(e_draws, dtype=np.float64)[keep_idx]
        flux_50 = FluxSpec.flat(0.15, 50.0, name="flat_50", allow_high_e=True)
        kin = _make_synthetic_kinematics(len(keep_idx), channel=ch, flux=flux_50, seed=int(seed) + 41)
        kin["e_nu"] = e_kept.copy()
        r_sub, _, _ = _kin_to_mock_scoring_rows(kin, ch)
        out = {
            "pdg": r_sub["pdg"].numpy(),
            "p4_lab": r_sub["p4"].numpy(),
            "slot_mask": r_sub["slot_mask"].numpy(),
            "initial_p4": r_sub["initial_p4"].numpy(),
            "scoring_rows": r_sub,
        }
        if drop_mode["with_kept"]:
            out["kept_indices"] = keep_idx
        return out

    monkeypatch.setattr(adapt_theory, "sample_channel_events_for_theory", _fake_sample_drop)
    rt_50 = _make_mock_runtime(("nu14_C12",), zdim=4, e_lo=0.15, e_hi=50.0, allow_high_e_beyond_9_gev=True)
    rt_50.build_pool_geometry_chunks_channel = lambda ch, rows_dict, chunk=2048: [
        _kin_to_mock_scoring_rows(
            {
                "e_nu": rows_dict["initial_p4"][:, 0, 0].numpy(),
                "omega": (rows_dict["initial_p4"][:, 0, 0] - rows_dict["p4"][:, 0, 0]).numpy(),
                "q_mag": np.sqrt(
                    np.maximum(
                        (rows_dict["initial_p4"][:, 0, 3].numpy() - rows_dict["p4"][:, 0, 3].numpy()) ** 2
                        + rows_dict["p4"][:, 0, 1].numpy() ** 2,
                        1e-6,
                    )
                ),
            },
            ch,
        )
    ]

    hook_50 = Stage23RuntimeTheoryHook(
        recipe="R10_full",
        lam_scale=0.5,
        e_lo=0.15,
        e_hi=50.0,
        pool_events=1024,
        channels=("nu14_C12",),
        min_cell_events=20,
        n_data_dof=40,
        allow_high_e_beyond_9_gev=True,
        runtime=rt_50,
    )
    active = hook_50.refresh_outer_pools(rt_50, np.zeros(4, dtype=np.float64), seed=77)
    assert active == ["nu14_C12"]
    assert hook_50.adapter is not None
    pool = hook_50.adapter.pools["nu14_C12"]
    expected_n = int(hook_50.pool_events) - 1
    assert expected_n == 1023
    assert len(pool.logq) == expected_n
    assert len(pool.ok0) == expected_n
    assert len(pool.ce_ids) == expected_n
    assert np.all(np.isfinite(pool.logq))

    drop_mode["with_kept"] = False
    with pytest.raises(ValueError, match="without smp\\['kept_indices'\\]"):
        hook_50.refresh_outer_pools(rt_50, np.zeros(4, dtype=np.float64), seed=77)
