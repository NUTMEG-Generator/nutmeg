"""T1 differentiable rate-head structural prior delegating math to ``nutmeg.theory.rate_priors``."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from nutmeg.theory.rate_priors import (
    build_t1_rate_grid,
    t1_curvature_prior_loss,
    t1_lfu_rate_prior_loss,
    t1_nubar_rate_prior_loss,
    t1_single_curvature_loss,
    t1_single_lfu_loss,
    t1_single_nubar_loss,
)

from ..composition import RateHeadM2, resolve_world_rate_spec
from .config import (
    CHARGE_SYMMETRY_PAIRS,
    LFU_CHANNEL_PAIRS,
    TheoryRegularizerConfig,
    _call_log_sigma_without_rate_head,
    collect_born_eligible_worlds,
    resolve_channel_has_abs_rate,
    sample_theory_z_probes,
)


class RateHeadTheoryRegularizer:
    """T1: Differentiable structural prior on ``C.predict_log_sigma_tot`` (curvature, LFU, nu/nubar)."""

    def __init__(
        self,
        cfg: TheoryRegularizerConfig,
        registry: Mapping[str, Any],
        active_channels: Sequence[str],
        c_model: nn.Module | None = None,
        device: torch.device | str = "cpu",
    ):
        self.cfg = cfg
        self.dev = torch.device(device)
        self.active_channels = list(active_channels)
        self.ch_has_abs_rate = resolve_channel_has_abs_rate(registry, self.active_channels, c_model=c_model)
        self.vertex_worlds = collect_born_eligible_worlds(
            registry, has_abs_rate=any(self.ch_has_abs_rate.values())
        )

        grid = build_t1_rate_grid(
            e_lo=float(cfg.e_lo),
            e_hi=float(cfg.e_hi),
            n_e_grid=int(cfg.t1_n_e_grid),
            allow_high_e_beyond_9_gev=bool(cfg.allow_high_e_beyond_9_gev),
            device=self.dev,
        )
        self._grid_spec = grid
        self.e_grid = grid.e_grid
        self.du = grid.du
        self.kappa_lo = grid.kappa_lo
        self.kappa_hi = grid.kappa_hi
        self.kappa_max = self.kappa_hi
        self.high_e_mask = grid.high_e_mask
        self.lfu_e_mask = grid.lfu_e_mask
        self.lfu_thr_mask = grid.lfu_thr_mask
        self.lfu_align_mask = grid.lfu_align_mask
        self.lfu_slack = grid.lfu_slack
        self._log_e_grid = grid.log_e_grid
        self._dis_slope_mask = grid.dis_slope_mask
        self._mid_slope_mask = grid.mid_slope_mask
        self._has_d3 = grid.has_d3
        self._d3_cap = grid.d3_cap
        self._d3_mask = grid.d3_mask
        self._dis_mask = grid.dis_mask
        self._has_lfu_thr = grid.has_lfu_thr
        self._has_lfu_align = grid.has_lfu_align
        self._n_high_e = grid.n_high_e
        self._n_dis = grid.n_dis
        self._n_lfu_e = grid.n_lfu_e

        ch_set = set(self.active_channels)
        self.lfu_pairs = [p for p in LFU_CHANNEL_PAIRS if p[0] in ch_set and p[1] in ch_set]
        self.nubar_pairs = [
            p
            for p in CHARGE_SYMMETRY_PAIRS
            if p[0] in ch_set
            and p[1] in ch_set
            and (p[2] in ("C12", "O16") or bool(cfg.t1_include_ar40_nubar))
        ]

        # Precompute per-(channel, vertex) calibrated upper energy ceiling E_cal_max for t1_vertex_mode="unsupervised_only".
        cal_emax_by_gen: dict[tuple[str, str, str, str], float] = {}
        reg_worlds = list(registry.get("worlds", []))
        for w in reg_worlds:
            sp = resolve_world_rate_spec(w)
            if not sp.get("has_abs_rate", False):
                continue
            ch_w = str(w.get("channel") or "").strip()
            nm = str(w.get("name") or "").strip()
            rl = str(w.get("release") or "").strip()
            tn = str(w.get("tune") or "").strip()
            if not (ch_w and nm and tn):
                continue
            e_max_w = 0.0
            if sp.get("e_grid_gev") is not None and len(sp["e_grid_gev"]) > 0:
                e_max_w = float(np.max(sp["e_grid_gev"]))
            elif isinstance(sp.get("flux_rate_bins"), Mapping) and sp["flux_rate_bins"].get("edges"):
                e_max_w = float(max(sp["flux_rate_bins"]["edges"]))
            else:
                st_w = w.get("s_term") or {}
                sup_w = st_w.get("support") or (st_w.get("flux") or {}).get("support") or []
                e_max_w = max([float(x) for x in sup_w], default=float(w.get("e_hi_w", 0.0) or 0.0))
            gkey = (ch_w, nm, rl, tn)
            cal_emax_by_gen[gkey] = max(cal_emax_by_gen.get(gkey, 0.0), e_max_w)

        self._vertex_cal_e_max: dict[str, torch.Tensor] = {}
        self._vertex_unsup_mask: dict[str, torch.Tensor] = {}
        for ch in self.active_channels:
            vals = []
            for wi in self.vertex_worlds:
                if 0 <= int(wi) < len(reg_worlds):
                    w = reg_worlds[int(wi)]
                    gkey = (
                        ch,
                        str(w.get("name") or "").strip(),
                        str(w.get("release") or "").strip(),
                        str(w.get("tune") or "").strip(),
                    )
                    vals.append(float(cal_emax_by_gen.get(gkey, 0.0)))
                else:
                    vals.append(0.0)
            emax_t = torch.tensor(vals, dtype=torch.float64, device=self.dev)
            self._vertex_cal_e_max[ch] = emax_t
            self._vertex_unsup_mask[ch] = self.e_grid[None, :] > (emax_t[:, None] * 0.98)

        self._b_perp_cache: dict[tuple[Any, ...], torch.Tensor] = {}
        self._dev_static_cache: dict[str, dict[str, torch.Tensor]] = {}
        self._eval_plan_cache: dict[tuple[Any, ...], dict[str, Any]] = {}

    def _get_dev_static(self, device: torch.device) -> dict[str, torch.Tensor]:
        """Return device-resident static energy grids & masks with zero redundant H2D transfers."""
        key = str(device)
        hit = self._dev_static_cache.get(key)
        if hit is not None:
            return hit
        e_g = self.e_grid.to(device=device)
        lfu_e = self.lfu_e_mask.to(device=device)
        lfu_sl = self.lfu_slack.to(device=device)
        hit = dict(
            e_grid=e_g,
            log_e_grid=self._log_e_grid.to(device=device),
            kappa_lo=self.kappa_lo.to(device=device),
            kappa_hi=self.kappa_hi.to(device=device),
            dis_slope_mask=self._dis_slope_mask.to(device=device),
            mid_slope_mask=self._mid_slope_mask.to(device=device),
            d3_cap=self._d3_cap.to(device=device),
            d3_mask=self._d3_mask.to(device=device),
            high_e_mask=self.high_e_mask.to(device=device),
            lfu_e_mask=lfu_e,
            lfu_thr_mask=self.lfu_thr_mask.to(device=device),
            lfu_align_mask=self.lfu_align_mask.to(device=device),
            dis_mask=self._dis_mask.to(device=device),
            lfu_slack=lfu_sl,
            lfu_slack_on_lfu=lfu_sl[lfu_e],
        )
        self._dev_static_cache[key] = hit
        return hit

    def _get_cached_b_perp(self, rate_head: RateHeadM2, device: torch.device) -> torch.Tensor:
        """Cache static ``B_perp(log E_grid)`` ``[1, N_E, K-1]`` keyed by spline contract & device."""
        key = (
            int(rate_head.rate_knots),
            round(float(rate_head.log_e_lo), 12),
            round(float(rate_head.log_e_span), 12),
            str(device),
        )
        hit = self._b_perp_cache.get(key)
        if hit is None:
            with torch.no_grad():
                e_2d = self._get_dev_static(device)["e_grid"][None, :]
                hit = rate_head.eval_b_perp(e_2d).detach()
            self._b_perp_cache[key] = hit
        return hit

    def _get_eval_plan(self, c_model: nn.Module, eval_ch: list[str], device: torch.device) -> dict[str, Any]:
        """Cache static channel indices, pair index tensors, and ``s_head`` geometry for ``eval_ch``."""
        use_native = bool(getattr(c_model, "_m2_native_rate_ops", False))
        rh = getattr(c_model, "rate_head", None)
        is_direct = isinstance(rh, RateHeadM2) and getattr(rh, "rate_mode", "s_head_residual") == "direct_log_sigma_over_e"
        need_s_geom = use_native and ((not is_direct) or any(not bool(self.ch_has_abs_rate.get(ch, False)) for ch in eval_ch))
        n_cls = int(c_model.cls.num_embeddings) if (use_native and hasattr(c_model, "cls")) else 0
        key = (
            tuple(eval_ch),
            use_native,
            need_s_geom,
            round(float(getattr(c_model, "e_lo", 0.0)), 9) if need_s_geom else 0.0,
            round(float(getattr(c_model, "e_hi", 0.0)), 9) if need_s_geom else 0.0,
            n_cls,
            str(device),
        )
        hit = self._eval_plan_cache.get(key)
        if hit is not None:
            return hit

        ch_to_idx = {ch: i for i, ch in enumerate(eval_ch)}
        abs_idx = [i for i, ch in enumerate(eval_ch) if bool(self.ch_has_abs_rate.get(ch, False))]
        norm_idx = [i for i, ch in enumerate(eval_ch) if not bool(self.ch_has_abs_rate.get(ch, False))]

        lfu_abs_mu, lfu_abs_e = [], []
        lfu_norm_mu, lfu_norm_e = [], []
        for ch_mu, ch_e, _ in self.lfu_pairs:
            if ch_mu in ch_to_idx and ch_e in ch_to_idx:
                both_abs = bool(self.ch_has_abs_rate.get(ch_mu, False) and self.ch_has_abs_rate.get(ch_e, False))
                if both_abs:
                    lfu_abs_mu.append(ch_to_idx[ch_mu])
                    lfu_abs_e.append(ch_to_idx[ch_e])
                else:
                    lfu_norm_mu.append(ch_to_idx[ch_mu])
                    lfu_norm_e.append(ch_to_idx[ch_e])

        nb_nu, nb_nb, nb_abs, nb_iso = [], [], [], []
        for ch_nu, ch_nb, _, iso_asym in self.nubar_pairs:
            if ch_nu in ch_to_idx and ch_nb in ch_to_idx:
                nb_nu.append(ch_to_idx[ch_nu])
                nb_nb.append(ch_to_idx[ch_nb])
                nb_abs.append(bool(self.ch_has_abs_rate.get(ch_nu, False) and self.ch_has_abs_rate.get(ch_nb, False)))
                nb_iso.append(float(iso_asym))

        v_unsup_ch = None
        if self.cfg.t1_vertex_mode == "unsupervised_only" and eval_ch and all(ch in self._vertex_unsup_mask for ch in eval_ch):
            v_unsup_ch = torch.stack([self._vertex_unsup_mask[ch] for ch in eval_ch], dim=0).to(device=device)

        cls_ch = None
        y_s_ch = None
        const_jac_ch = None
        if use_native and eval_ch:
            cls_ch = torch.stack([c_model.reactions[ch].initial_classes for ch in eval_ch], dim=0).to(
                device=device, dtype=torch.long
            )
            if need_s_geom:
                e_g = self._get_dev_static(device)["e_grid"]
                ys_l, cj_l = [], []
                for ch in eval_ch:
                    ys_i, cj_i = c_model._precompute_s_head_geom(ch, e_g)
                    ys_l.append(ys_i)
                    cj_l.append(cj_i)
                y_s_ch = torch.stack(ys_l, dim=0)
                const_jac_ch = torch.stack(cj_l, dim=0)

        plan = dict(
            eval_ch=list(eval_ch),
            ch_to_idx=ch_to_idx,
            abs_idx=abs_idx,
            norm_idx=norm_idx,
            abs_idx_t=torch.tensor(abs_idx, dtype=torch.long, device=device) if abs_idx else None,
            norm_idx_t=torch.tensor(norm_idx, dtype=torch.long, device=device) if norm_idx else None,
            lfu_abs_mu=torch.tensor(lfu_abs_mu, dtype=torch.long, device=device) if lfu_abs_mu else None,
            lfu_abs_e=torch.tensor(lfu_abs_e, dtype=torch.long, device=device) if lfu_abs_e else None,
            lfu_norm_mu=torch.tensor(lfu_norm_mu, dtype=torch.long, device=device) if lfu_norm_mu else None,
            lfu_norm_e=torch.tensor(lfu_norm_e, dtype=torch.long, device=device) if lfu_norm_e else None,
            n_lfu_total=len(lfu_abs_mu) + len(lfu_norm_mu),
            nb_nu=torch.tensor(nb_nu, dtype=torch.long, device=device) if nb_nu else None,
            nb_nb=torch.tensor(nb_nb, dtype=torch.long, device=device) if nb_nb else None,
            nb_abs_mask=torch.tensor(nb_abs, dtype=torch.bool, device=device) if nb_nu else None,
            nb_any_abs=any(nb_abs),
            nb_iso_t=torch.tensor(nb_iso, dtype=torch.float64, device=device) if nb_nu else None,
            v_unsup_ch=v_unsup_ch,
            cls_ch=cls_ch,
            y_s_ch=y_s_ch,
            const_jac_ch=const_jac_ch,
        )
        if len(self._eval_plan_cache) >= 16:
            self._eval_plan_cache.clear()
        self._eval_plan_cache[key] = plan
        return plan

    def _channel_unsupervised_mask(
        self,
        channel: str,
        n_total: int,
        v_slice: slice,
        device: torch.device,
    ) -> torch.Tensor | None:
        """Return ``[N_z, N_E]`` bool mask of unsupervised entries (None when ``t1_vertex_mode == 'all'``)."""
        if self.cfg.t1_vertex_mode != "unsupervised_only":
            return None
        n_e = int(self.e_grid.numel())
        mask = torch.ones((n_total, n_e), dtype=torch.bool, device=device)
        n_v = max(0, v_slice.stop - v_slice.start)
        if n_v > 0 and channel in self._vertex_cal_e_max:
            emax_all = self._vertex_cal_e_max[channel]
            m = min(n_v, int(emax_all.numel()))
            if m > 0:
                emax_v = emax_all[:m].to(device=device)
                # Active strictly above calibrated support E_cal_max (with tiny 2% overlap seam margin)
                mask[v_slice.start : v_slice.start + m] = (
                    self._get_dev_static(device)["e_grid"][None, :] > (emax_v[:, None] * 0.98)
                )
        return mask

    def _build_batched_unsupervised_mask(
        self,
        plan: dict[str, Any],
        n_total: int,
        v_slice: slice,
        device: torch.device,
    ) -> torch.Tensor | None:
        """Return ``[N_ch, N_z, N_E]`` bool mask for ``unsupervised_only`` (or None when ``t1_vertex_mode == 'all'``)."""
        if self.cfg.t1_vertex_mode != "unsupervised_only":
            return None
        eval_ch = plan["eval_ch"]
        n_ch = len(eval_ch)
        n_e = int(self.e_grid.numel())
        v_unsup = plan.get("v_unsup_ch")
        n_v = max(0, v_slice.stop - v_slice.start)
        if v_unsup is not None and v_slice.start == 0 and n_v == int(v_unsup.shape[1]):
            if n_total == n_v:
                return v_unsup
            tail = torch.ones((n_ch, n_total - n_v, n_e), dtype=torch.bool, device=device)
            return torch.cat((v_unsup, tail), dim=1)
        return torch.stack(
            [self._channel_unsupervised_mask(ch, n_total, v_slice, device) for ch in eval_ch],  # type: ignore[misc]
            dim=0,
        )

    def _eval_channel_log_sigma(
        self,
        c_model: nn.Module,
        channel: str,
        z_batch: torch.Tensor,
        *,
        use_rate_head: bool,
    ) -> torch.Tensor:
        """Evaluate ``log sigma_tot(E_grid | channel, z_batch)`` ``[N_z, N_E]`` in float64."""
        e_2d = self._get_dev_static(z_batch.device)["e_grid"][None, :]
        if use_rate_head or getattr(c_model, "rate_head", None) is None:
            log_sig, _ = c_model.predict_log_sigma_tot(channel, e_2d, z_batch)
            return log_sig.double()
        h1 = c_model.prefix_h1(channel, z_batch)
        log_sig, _ = _call_log_sigma_without_rate_head(c_model, channel, h1, e_2d)
        return log_sig.double()

    def _eval_channels_log_sigma_batched(
        self,
        c_model: nn.Module,
        plan: dict[str, Any],
        z_all: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        """Evaluate ``log sigma_tot(E_grid | ch, z_all)`` across ALL ``eval_ch`` -> ``[N_ch, N_z, N_E]`` in ONE batched pass."""
        eval_ch: list[str] = plan["eval_ch"]
        n_ch = len(eval_ch)
        n_z = int(z_all.shape[0])
        st = self._get_dev_static(device)
        e_grid = st["e_grid"]
        e_2d = e_grid[None, :]
        n_e = int(e_grid.numel())
        rh = getattr(c_model, "rate_head", None)
        has_rh_m2 = isinstance(rh, RateHeadM2)
        abs_idx: list[int] = plan["abs_idx"]
        norm_idx: list[int] = plan["norm_idx"]

        # Tier A: Real SharedC76Multi -> 1 zp_inj + 1 6-layer transformer + 1 rate_head MLP + cached B_perp!
        if bool(getattr(c_model, "_m2_native_rate_ops", False)):
            h1_3d = c_model.prefix_h1_channels_shared_z(plan["cls_ch"], z_all)  # [N_ch, N_z, d]
            d_emb = int(h1_3d.shape[-1])
            is_direct = has_rh_m2 and getattr(rh, "rate_mode", "s_head_residual") == "direct_log_sigma_over_e"

            if is_direct:
                assert isinstance(rh, RateHeadM2)
                b_perp = self._get_cached_b_perp(rh, device)
                if len(abs_idx) == n_ch:
                    h1_flat = h1_3d.reshape(n_ch * n_z, d_emb)
                    delta_all, theta_all = rh(h1_flat)
                    d_lsig = rh.delta_log_sigma(
                        h1_flat, e_2d, b_perp=b_perp, precomputed_head=(delta_all, theta_all)
                    ).view(n_ch, n_z, n_e)
                    return st["log_e_grid"][None, None, :] + d_lsig
                if len(abs_idx) == 0:
                    return c_model._s_head_log_2mt_ps_3d(h1_3d, plan["y_s_ch"], plan["const_jac_ch"])
                # Mixed abs + normalized channels: keep normalized channels strictly disconnected from rate_head!
                abs_idx_t = plan["abs_idx_t"]
                norm_idx_t = plan["norm_idx_t"]
                h1_abs = h1_3d[abs_idx_t].reshape(len(abs_idx) * n_z, d_emb)
                delta_a, theta_a = rh(h1_abs)
                lsig_abs = st["log_e_grid"][None, None, :] + rh.delta_log_sigma(
                    h1_abs, e_2d, b_perp=b_perp, precomputed_head=(delta_a, theta_a)
                ).view(len(abs_idx), n_z, n_e)
                lsig_norm = c_model._s_head_log_2mt_ps_3d(
                    h1_3d[norm_idx_t], plan["y_s_ch"][norm_idx_t], plan["const_jac_ch"][norm_idx_t]
                )
                abs_pos = {ci: k for k, ci in enumerate(abs_idx)}
                norm_pos = {ci: k for k, ci in enumerate(norm_idx)}
                return torch.stack(
                    [lsig_abs[abs_pos[i]] if i in abs_pos else lsig_norm[norm_pos[i]] for i in range(n_ch)],
                    dim=0,
                )

            # s_head_residual or no rate_head
            log_2mt = c_model._s_head_log_2mt_ps_3d(h1_3d, plan["y_s_ch"], plan["const_jac_ch"])
            if (not has_rh_m2) or (len(abs_idx) == 0):
                return log_2mt
            assert isinstance(rh, RateHeadM2)
            b_perp = self._get_cached_b_perp(rh, device)
            if len(abs_idx) == n_ch:
                h1_flat = h1_3d.reshape(n_ch * n_z, d_emb)
                delta_all, theta_all = rh(h1_flat)
                d_lsig = rh.delta_log_sigma(
                    h1_flat, e_2d, b_perp=b_perp, precomputed_head=(delta_all, theta_all)
                ).view(n_ch, n_z, n_e)
                return log_2mt + d_lsig
            abs_idx_t = plan["abs_idx_t"]
            h1_abs = h1_3d[abs_idx_t].reshape(len(abs_idx) * n_z, d_emb)
            delta_a, theta_a = rh(h1_abs)
            d_abs = rh.delta_log_sigma(
                h1_abs, e_2d, b_perp=b_perp, precomputed_head=(delta_a, theta_a)
            ).view(len(abs_idx), n_z, n_e)
            abs_pos = {ci: k for k, ci in enumerate(abs_idx)}
            return torch.stack(
                [log_2mt[i] + d_abs[abs_pos[i]] if i in abs_pos else log_2mt[i] for i in range(n_ch)],
                dim=0,
            )

        # Tier B: Structured mock/stub with RateHeadM2 + prefix_h1 + _log_sigma_from_h1 -> batch rate_head & cache B_perp!
        if has_rh_m2 and hasattr(c_model, "prefix_h1") and hasattr(c_model, "_log_sigma_from_h1"):
            assert isinstance(rh, RateHeadM2)
            h1_list = [c_model.prefix_h1(ch, z_all) for ch in eval_ch]
            b_perp = self._get_cached_b_perp(rh, device)
            d_head_by_i: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            if abs_idx:
                h1_abs_cat = torch.cat([h1_list[i] for i in abs_idx], dim=0)
                delta_a, theta_a = rh(h1_abs_cat)
                for k_pos, ci in enumerate(abs_idx):
                    sl = slice(k_pos * n_z, (k_pos + 1) * n_z)
                    d_head_by_i[ci] = (delta_a[sl], theta_a[sl])
            out_parts: list[torch.Tensor] = []
            for i, ch in enumerate(eval_ch):
                if i in d_head_by_i:
                    ls, _ = c_model._log_sigma_from_h1(
                        ch, h1_list[i], e_2d, b_perp=b_perp, precomputed_head=d_head_by_i[i]
                    )
                    out_parts.append(ls.double())
                else:
                    ls, _ = _call_log_sigma_without_rate_head(c_model, ch, h1_list[i], e_2d)
                    out_parts.append(ls.double())
            return torch.stack(out_parts, dim=0)

        # Tier C: Minimal stub implementing only predict_log_sigma_tot
        return torch.stack(
            [
                self._eval_channel_log_sigma(
                    c_model, ch, z_all, use_rate_head=bool(self.ch_has_abs_rate.get(ch, False))
                )
                for ch in eval_ch
            ],
            dim=0,
        )

    @staticmethod
    def _masked_mean(val: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        """Sync-free masked mean returning exact ``0.0`` (with zero gradient) when mask sum is 0."""
        if mask is None:
            return val.mean()
        mf = mask.to(dtype=val.dtype, device=val.device)
        denom = mf.sum()
        has_any = denom > 0.0
        safe_denom = torch.where(has_any, denom, torch.ones_like(denom))
        return torch.where(has_any, (val * mf).sum() / safe_denom, torch.zeros_like(denom))

    @staticmethod
    def _masked_mean_per_item(val: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        """Sync-free per-channel/per-pair masked mean over dims ``(-2, -1)`` -> ``[C]``."""
        if mask is None:
            return val.mean(dim=(-2, -1))
        mf = mask.to(dtype=val.dtype, device=val.device)
        denom = mf.sum(dim=(-2, -1))
        has_any = denom > 0.0
        safe_denom = torch.where(has_any, denom, torch.ones_like(denom))
        return torch.where(has_any, (val * mf).sum(dim=(-2, -1)) / safe_denom, torch.zeros_like(denom))

    def _curvature_loss_batched(
        self, log_sig: torch.Tensor, *, e_mask: torch.Tensor | None = None, want_stats: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        return t1_curvature_prior_loss(
            log_sig, self._get_dev_static(log_sig.device),
            du=float(self.du), has_d3=bool(self._has_d3),
            huber_delta=float(self.cfg.t1_huber_delta), e_mask=e_mask, want_stats=want_stats,
        )

    def _lfu_loss_batched(
        self, log_sig_all: torch.Tensor, plan: dict[str, Any], *,
        e_mask_all: torch.Tensor | None = None, want_stats: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        return t1_lfu_rate_prior_loss(
            log_sig_all, plan, self._get_dev_static(log_sig_all.device),
            has_lfu_thr=bool(self._has_lfu_thr), has_lfu_align=bool(self._has_lfu_align),
            n_lfu_e=int(self._n_lfu_e), huber_delta=float(self.cfg.t1_huber_delta),
            e_mask_all=e_mask_all, want_stats=want_stats,
        )

    def _nubar_loss_batched(
        self, log_sig_all: torch.Tensor, plan: dict[str, Any], *,
        e_mask_all: torch.Tensor | None = None, want_stats: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        return t1_nubar_rate_prior_loss(
            log_sig_all, plan, self._get_dev_static(log_sig_all.device),
            du=float(self.du), n_high_e=int(self._n_high_e), n_dis=int(self._n_dis),
            huber_delta=float(self.cfg.t1_huber_delta), e_mask_all=e_mask_all, want_stats=want_stats,
        )

    def _curvature_loss(
        self, log_sig: torch.Tensor, *, e_mask: torch.Tensor | None = None, want_stats: bool = True
    ) -> tuple[torch.Tensor, dict[str, float]]:
        return t1_single_curvature_loss(
            log_sig, self._get_dev_static(log_sig.device),
            du=float(self.du), has_d3=bool(self._has_d3),
            huber_delta=float(self.cfg.t1_huber_delta), e_mask=e_mask, want_stats=want_stats,
        )

    def _lfu_loss(
        self, log_sig_mu: torch.Tensor, log_sig_e: torch.Tensor, *,
        has_abs: bool = True, e_mask: torch.Tensor | None = None, want_stats: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        return t1_single_lfu_loss(
            log_sig_mu, log_sig_e, self._get_dev_static(log_sig_mu.device),
            has_abs=bool(has_abs), has_lfu_thr=bool(self._has_lfu_thr),
            has_lfu_align=bool(self._has_lfu_align), n_lfu_e=int(self._n_lfu_e),
            huber_delta=float(self.cfg.t1_huber_delta), e_mask=e_mask, want_stats=want_stats,
        )

    def _nubar_loss(
        self, log_sig_nu: torch.Tensor, log_sig_nubar: torch.Tensor, *,
        isospin_asym: float = 0.0, has_abs: bool = True, e_mask: torch.Tensor | None = None, want_stats: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        return t1_single_nubar_loss(
            log_sig_nu, log_sig_nubar, self._get_dev_static(log_sig_nu.device),
            isospin_asym=float(isospin_asym), has_abs=bool(has_abs),
            du=float(self.du), n_high_e=int(self._n_high_e), n_dis=int(self._n_dis),
            huber_delta=float(self.cfg.t1_huber_delta), e_mask=e_mask, want_stats=want_stats,
        )

    def compute_loss(
        self,
        c_model: nn.Module,
        zmap: nn.Module,
        *,
        step: int,
        channels_subset: Sequence[str] | None = None,
        return_by_region: bool = False,
        want_stats: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Evaluate differentiable T1 structural loss across vertices, interior, and extrapolated z'.

        Vectorizes all active channels into ONE batched ``prefix_h1`` + ``rate_head`` forward pass with
        cached ``B_perp`` and emits ZERO ``.item()`` GPU-CPU syncs when ``want_stats=False``.
        """
        dev = next(c_model.parameters()).device
        probes = sample_theory_z_probes(
            zmap,
            self.vertex_worlds,
            n_interior=self.cfg.t1_n_z_interior,
            n_extrap=self.cfg.t1_n_z_extrap,
            extrap_scale=self.cfg.t1_extrap_scale,
            detach_anchors=self.cfg.t1_detach_z,
            step=step,
            seed=self.cfg.seed + 101,
            device=dev,
        )
        z_all = probes["z_all"]
        if int(z_all.shape[0]) == 0:
            zero = torch.zeros((), dtype=torch.float64, device=dev)
            return zero, (dict(t1_total=0.0, t1_curv=0.0, t1_lfu=0.0, t1_nubar=0.0) if want_stats else {})

        use_ch = list(self.active_channels if channels_subset is None else channels_subset)
        needed = set(use_ch)
        for ch_a, ch_b, _ in self.lfu_pairs:
            if ch_a in needed or ch_b in needed:
                needed.add(ch_a)
                needed.add(ch_b)
        for ch_a, ch_b, _, _ in self.nubar_pairs:
            if ch_a in needed or ch_b in needed:
                needed.add(ch_a)
                needed.add(ch_b)
        eval_ch = [ch for ch in self.active_channels if ch in needed]
        if not eval_ch:
            zero = torch.zeros((), dtype=torch.float64, device=dev)
            return zero, (dict(t1_total=0.0, t1_curv=0.0, t1_lfu=0.0, t1_nubar=0.0) if want_stats else {})

        plan = self._get_eval_plan(c_model, eval_ch, dev)
        log_sig_all = self._eval_channels_log_sigma_batched(c_model, plan, z_all, dev)  # [N_ch, N_z, N_E]

        n_z_tot = int(z_all.shape[0])
        v_slice = probes["slices"].get("vertex", slice(0, 0))
        unsup_all = self._build_batched_unsupervised_mask(plan, n_z_tot, v_slice, dev)

        want_s = bool(want_stats) or bool(return_by_region)
        zero_t = torch.zeros((), dtype=torch.float64, device=dev)

        # 1. Curvature / monotonicity ONLY on has_abs_rate=True channels
        abs_idx_t = plan["abs_idx_t"]
        if abs_idx_t is not None:
            ls_abs = log_sig_all if len(plan["abs_idx"]) == len(eval_ch) else log_sig_all[abs_idx_t]
            em_abs = (
                None
                if unsup_all is None
                else (unsup_all if len(plan["abs_idx"]) == len(eval_ch) else unsup_all[abs_idx_t])
            )
            loss_curv, max_neg_slope_t, max_abs_d2_t = self._curvature_loss_batched(
                ls_abs, e_mask=em_abs, want_stats=want_s
            )
        else:
            loss_curv = zero_t
            max_neg_slope_t = zero_t if want_s else None
            max_abs_d2_t = zero_t if want_s else None

        # 2. Vectorized LFU across all active pairs
        loss_lfu, lfu_max_exc_t = self._lfu_loss_batched(
            log_sig_all, plan, e_mask_all=unsup_all, want_stats=want_s
        )

        # 3. Vectorized nu <-> nubar helicity & smoothness across all active pairs
        loss_nubar, nubar_max_exc_t = self._nubar_loss_batched(
            log_sig_all, plan, e_mask_all=unsup_all, want_stats=want_s
        )

        total = (
            float(self.cfg.t1_curv_weight) * loss_curv
            + float(self.cfg.t1_lfu_weight) * loss_lfu
            + float(self.cfg.t1_nubar_weight) * loss_nubar
        )
        if not want_s:
            return total, {}

        assert max_neg_slope_t is not None and max_abs_d2_t is not None
        assert lfu_max_exc_t is not None and nubar_max_exc_t is not None
        vals = torch.stack(
            (
                total.detach(),
                loss_curv.detach(),
                loss_lfu.detach(),
                loss_nubar.detach(),
                max_neg_slope_t,
                max_abs_d2_t,
                lfu_max_exc_t,
                nubar_max_exc_t,
            )
        ).tolist()
        metrics: dict[str, float] = dict(
            t1_total=float(vals[0]),
            t1_curv=float(vals[1]),
            t1_lfu=float(vals[2]),
            t1_nubar=float(vals[3]),
            t1_max_neg_slope=float(vals[4]),
            t1_max_abs_d2=float(vals[5]),
            t1_lfu_max_exc=float(vals[6]),
            t1_nubar_max_exc=float(vals[7]),
        )

        if return_by_region:
            with torch.no_grad():
                reg_keys: list[str] = []
                reg_vals: list[torch.Tensor] = []
                for rname, rsl in probes["slices"].items():
                    if rsl.stop <= rsl.start:
                        continue
                    ls_reg = log_sig_all[:, rsl, :]
                    if abs_idx_t is not None:
                        ls_reg_abs = ls_reg if len(plan["abs_idx"]) == len(eval_ch) else ls_reg[abs_idx_t]
                        rc, _, _ = self._curvature_loss_batched(ls_reg_abs, e_mask=None, want_stats=False)
                    else:
                        rc = zero_t
                    rl, _ = self._lfu_loss_batched(ls_reg, plan, e_mask_all=None, want_stats=False)
                    rn, _ = self._nubar_loss_batched(ls_reg, plan, e_mask_all=None, want_stats=False)
                    reg_keys.extend((f"t1_curv_{rname}", f"t1_lfu_{rname}", f"t1_nubar_{rname}"))
                    reg_vals.extend((rc, rl, rn))
                if reg_vals:
                    for rk, rv in zip(reg_keys, torch.stack(reg_vals).tolist()):
                        metrics[rk] = float(rv)

        return total, metrics


# ---------------------------------------------------------------------------
# Kinematics & Exact Finite-m_l PSD Cone Helpers (delegating to theory_constraints)
# ---------------------------------------------------------------------------
