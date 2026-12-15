"""Multi-channel absolute cross-section rate supervision manager (ChannelRateManager)."""
from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn

from ..channels import MAX_ALLOWED_E_HI, resolve_energy_support, resolve_world_energy_support
from .rate_head import RateHeadM2, _eval_flux_spec_np, resolve_world_rate_spec


def _huber_mse(residual: torch.Tensor, delta: float) -> torch.Tensor:
    r = residual.double()
    if delta <= 0.0:
        return r * r
    abs_r = r.abs()
    d = float(delta)
    return torch.where(abs_r <= d, r * r, d * (2.0 * abs_r - d))


def _world_gen_rate_key(world: Mapping[str, Any]) -> tuple[str, str, str, str] | None:
    ch = str(world.get("channel") or "").strip()
    nm = str(world.get("name") or "").strip()
    rl = str(world.get("release") or "").strip()
    tn = str(world.get("tune") or "").strip()
    if not (ch and nm and tn):
        return None
    return (ch, nm, rl, tn)


class ChannelRateManager:
    """Supervises ``C.rate_head`` strictly on ``has_abs_rate=True`` non-mixed worlds/rows."""

    def __init__(
        self,
        registry: Mapping[str, Any],
        device: str | torch.device = "cpu",
        *,
        huber_delta: float = 1.0,
        smooth_weight: float = 1e-3,
        integral_shape_l2: float = 1.0,
        world_balance: str = "row",
        n_quad: int = 64,
        e_lo: float | None = None,
        e_hi: float | None = None,
    ):
        if str(world_balance) not in ("row", "equal"):
            raise ValueError(f"Unsupported world_balance={world_balance!r}; expected 'row' or 'equal'")
        self.dev = torch.device(device)
        self.huber_delta = float(huber_delta)
        self.smooth_weight = float(smooth_weight)
        self.integral_shape_l2 = float(integral_shape_l2)
        self.world_balance = str(world_balance)
        reg_e_lo, reg_e_hi = resolve_energy_support(registry)
        allow_hi = reg_e_hi > MAX_ALLOWED_E_HI + 1e-12
        self.e_lo, self.e_hi = resolve_energy_support(
            None,
            default_e_lo=reg_e_lo if e_lo is None else float(e_lo),
            default_e_hi=reg_e_hi if e_hi is None else float(e_hi),
            allow_high_e_beyond_9_gev=allow_hi,
        )
        gx, gw = np.polynomial.legendre.leggauss(int(n_quad))
        e_q = 0.5 * (self.e_hi - self.e_lo) * gx + 0.5 * (self.e_hi + self.e_lo)
        w_q = 0.5 * (self.e_hi - self.e_lo) * gw
        self.e_quad = torch.as_tensor(e_q, dtype=torch.float64, device=self.dev)
        self.log_w_quad = torch.as_tensor(np.log(w_q), dtype=torch.float64, device=self.dev)
        self._quad_cache: dict[tuple[float, float], tuple[torch.Tensor, torch.Tensor]] = {
            (round(self.e_lo, 9), round(self.e_hi, 9)): (self.e_quad, self.log_w_quad)
        }
        self._b_perp_cache: dict[tuple[Any, ...], torch.Tensor] = {}
        self._all_worlds_plan_cache: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
        worlds = list(registry.get("worlds", []))
        self.n_worlds = len(worlds)
        self.specs: dict[int, dict[str, Any]] = {}
        self.worlds_by_channel: dict[str, list[int]] = {}
        self.cc_worlds_by_channel: dict[str, list[int]] = {}
        has_abs, is_grid_cc, is_cal_flux, is_cal_sigma_cc = [], [], [], []
        gx_bin, gw_bin = np.polynomial.legendre.leggauss(4)
        self._flux_bin_cache: dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor, int]] = {}
        gen_rate_counts: dict[tuple[str, str, str, str], int] = {}
        gen_has_shape_rate: set[tuple[str, str, str, str]] = set()
        resolved_specs = [resolve_world_rate_spec(w) for w in worlds]
        for w, sp in zip(worlds, resolved_specs):
            if not sp["has_abs_rate"]:
                continue
            gkey = _world_gen_rate_key(w)
            if gkey is None:
                continue
            gen_rate_counts[gkey] = gen_rate_counts.get(gkey, 0) + 1
            if sp["kind"] in ("grid", "grid_cc", "flux_calibrated_bins", "cal_sigma_bins", "cal_sigma_cc_bins"):
                gen_has_shape_rate.add(gkey)
        for wi, (w, sp) in enumerate(zip(worlds, resolved_specs)):
            has_abs.append(bool(sp["has_abs_rate"]))
            is_cc_k = sp["kind"] in ("grid_cc", "cal_sigma_cc_bins")
            is_grid_cc.append(is_cc_k)
            is_cal_flux.append(sp["kind"] in ("flux_calibrated_bins", "cal_sigma_bins"))
            is_cal_sigma_cc.append(sp["kind"] == "cal_sigma_cc_bins")
            if not sp["has_abs_rate"]:
                continue
            ch_w = str(w.get("channel", ""))
            entry: dict[str, Any] = dict(kind=sp["kind"], mode=sp["mode"], channel=ch_w, is_cc=is_cc_k)
            if sp["kind"] in ("grid", "grid_cc", "cal_sigma_bins", "cal_sigma_cc_bins"):
                e_g = torch.as_tensor(sp["e_grid_gev"], dtype=torch.float64, device=self.dev)
                del_g = torch.as_tensor(sp["delta_grid_gev"], dtype=torch.float64, device=self.dev)
                lsig_g = torch.as_tensor(sp["log_sigma_grid_1e38"], dtype=torch.float64, device=self.dev)
                entry["e_grid"] = e_g
                entry["grid_key"] = ("grid", tuple(round(float(x), 9) for x in sp["e_grid_gev"].tolist()))
                entry["weights"] = del_g / del_g.sum().clamp_min(1e-300)
                entry["log_sigma_grid"] = lsig_g
            elif sp["kind"] == "flux_calibrated_bins":
                frb = sp["flux_rate_bins"]
                edges = np.asarray(frb["edges"], dtype=np.float64)
                l_int_b = np.asarray(frb["log_int_target_1e38"], dtype=np.float64)
                n_bins = int(len(l_int_b))
                f_key = (
                    "flux_bins",
                    tuple(round(float(x), 9) for x in edges.tolist()),
                    str(frb.get("flux_kind", "")),
                    round(float(frb.get("flux_power", 0.0)), 9),
                    round(float(frb.get("flux_reference_gev", 1.0)), 9),
                    round(float(frb.get("flux_value", 1.0)), 9),
                )
                if f_key not in self._flux_bin_cache:
                    a_b, b_b = edges[:-1, None], edges[1:, None]
                    e_bq = 0.5 * (b_b - a_b) * gx_bin[None, :] + 0.5 * (b_b + a_b)
                    w_bq = 0.5 * (b_b - a_b) * gw_bin[None, :]
                    phi_bq = _eval_flux_spec_np(e_bq, frb)
                    lw_phi_bq = np.log(np.maximum(w_bq * phi_bq, 1e-300))
                    self._flux_bin_cache[f_key] = (
                        torch.as_tensor(e_bq.reshape(-1), dtype=torch.float64, device=self.dev),
                        torch.as_tensor(lw_phi_bq, dtype=torch.float64, device=self.dev),
                        n_bins,
                    )
                entry["f_key"] = f_key
                entry["log_int_bins"] = torch.as_tensor(l_int_b, dtype=torch.float64, device=self.dev)
                entry["log_rate_total"] = torch.tensor(float(sp["log_rate_total_1e38"]), dtype=torch.float64, device=self.dev)
            else:
                e_lo_w, e_hi_w = resolve_world_energy_support(
                    w, default_e_lo=self.e_lo, default_e_hi=self.e_hi, allow_high_e_beyond_9_gev=allow_hi
                )
                q_key = (round(e_lo_w, 9), round(e_hi_w, 9))
                if q_key not in self._quad_cache:
                    e_qw = 0.5 * (e_hi_w - e_lo_w) * gx + 0.5 * (e_hi_w + e_lo_w)
                    w_qw = 0.5 * (e_hi_w - e_lo_w) * gw
                    self._quad_cache[q_key] = (
                        torch.as_tensor(e_qw, dtype=torch.float64, device=self.dev),
                        torch.as_tensor(np.log(w_qw), dtype=torch.float64, device=self.dev),
                    )
                e_qw_t, lw_qw_t = self._quad_cache[q_key]
                gkey = _world_gen_rate_key(w)
                overdet = (gkey is not None) and ((gkey in gen_has_shape_rate) or (gen_rate_counts.get(gkey, 0) > 1))
                entry.update(
                    e_lo_w=e_lo_w,
                    e_hi_w=e_hi_w,
                    q_key=q_key,
                    e_quad=e_qw_t,
                    log_w_quad=lw_qw_t,
                    use_shape_l2=not overdet,
                    log_rate_total=torch.tensor(float(sp["log_rate_total_1e38"]), dtype=torch.float64, device=self.dev),
                )
            self.specs[wi] = entry
            if ch_w:
                self.worlds_by_channel.setdefault(ch_w, []).append(wi)
                if is_cc_k:
                    self.cc_worlds_by_channel.setdefault(ch_w, []).append(wi)
        self.has_abs_rate_tbl = torch.tensor(has_abs, dtype=torch.bool, device=self.dev)
        self.is_grid_cc_tbl = torch.tensor(is_grid_cc, dtype=torch.bool, device=self.dev)
        self.is_calibrated_flux_tbl = torch.tensor(is_cal_flux, dtype=torch.bool, device=self.dev)
        self.is_cal_sigma_cc_tbl = torch.tensor(is_cal_sigma_cc, dtype=torch.bool, device=self.dev)
        self._has_any_grid_cc = any(is_grid_cc)

    def _get_cached_b_perp(self, rate_head: RateHeadM2, grid_key: Any, e_1d: torch.Tensor) -> torch.Tensor:
        cache_key = (
            grid_key,
            int(rate_head.rate_knots),
            round(float(rate_head.log_e_lo), 12),
            round(float(rate_head.log_e_span), 12),
            str(e_1d.device),
        )
        hit = self._b_perp_cache.get(cache_key)
        if hit is None:
            with torch.no_grad():
                hit = rate_head.eval_b_perp(e_1d[None, :]).detach()
            self._b_perp_cache[cache_key] = hit
        return hit

    def loss_and_stats(
        self,
        c_model: nn.Module,
        channel: str,
        rows: Mapping[str, Any],
        *,
        mix_mask: torch.Tensor | None = None,
        ok_c: torch.Tensor | None = None,
        lpc_map: Mapping[int, torch.Tensor | None] | None = None,
        step: int = 1,
        pcc_warmup: int = 0,
        global_batch: int | float | None = None,
        want_stats: bool = True,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        rate_head: RateHeadM2 | None = getattr(c_model, "rate_head", None)
        dev = self.dev
        if rate_head is None or self.n_worlds == 0 or not self.specs or "zp_world" not in rows:
            return torch.zeros((), dtype=torch.float64, device=dev), dict(loss_sum=0.0, n_rows=0, mean_loss=float("nan"))
        zw = rows["zp_world"].to(device=dev, dtype=torch.long)
        b_size = int(zw.numel())
        if b_size == 0:
            return torch.zeros((), dtype=torch.float64, device=dev), dict(loss_sum=0.0, n_rows=0, mean_loss=float("nan"))
        valid_w = (zw >= 0) & (zw < self.n_worlds)
        zw_safe = zw.clamp(0, max(self.n_worlds - 1, 0))
        elig = valid_w & self.has_abs_rate_tbl[zw_safe]
        if mix_mask is not None:
            elig = elig & ~mix_mask.to(device=dev, dtype=torch.bool)
        if ok_c is not None:
            elig = elig & ok_c.to(device=dev, dtype=torch.bool)
        if "zp_smode" in rows and rows["zp_smode"] is not None:
            smode = rows["zp_smode"].to(device=dev, dtype=torch.long)
            elig = elig & ((smode != 0) | self.is_cal_sigma_cc_tbl[zw_safe]) & (
                (smode != 3) | self.is_calibrated_flux_tbl[zw_safe]
            )
        if "zp_dial" in rows and rows["zp_dial"] is not None:
            dial0 = ~(rows["zp_dial"].to(device=dev).reshape(b_size, -1) != 0).any(dim=1)
            elig = elig & dial0
        if self._has_any_grid_cc:
            if int(step) <= int(pcc_warmup) or lpc_map is None:
                elig = elig & ~self.is_grid_cc_tbl[zw_safe]
            else:
                for wi, sp in self.specs.items():
                    if sp.get("is_cc", False) and lpc_map.get(wi) is None:
                        elig = elig & (zw != wi)
        w_row = (
            rows["zp_w"].to(device=dev, dtype=torch.float64)
            if ("zp_w" in rows and rows["zp_w"] is not None)
            else torch.ones(b_size, dtype=torch.float64, device=dev)
        )
        counts_t = torch.zeros(self.n_worlds, dtype=torch.long, device=dev)
        counts_t.scatter_add_(0, zw_safe, elig.long())
        w_sums_t = torch.zeros(self.n_worlds, dtype=torch.float64, device=dev)
        w_sums_t.scatter_add_(0, zw_safe, torch.where(elig, w_row, torch.zeros_like(w_row)))
        counts_list = counts_t.tolist()
        u_list = [wi for wi, n_w in enumerate(counts_list) if n_w > 0 and wi in self.specs]
        if not u_list:
            return torch.zeros((), dtype=torch.float64, device=dev), dict(loss_sum=0.0, n_rows=0, mean_loss=float("nan"))
        loss_total, raw_loss_sum, n_elig_total = self._eval_world_subset(
            c_model,
            channel,
            u_list,
            lpc_map=lpc_map,
            counts_list=counts_list,
            w_sums_t=w_sums_t,
            denom=float(global_batch) if (global_batch is not None and float(global_batch) > 0.0) else float(b_size),
            equal_world_weights=(self.world_balance == "equal"),
            want_stats=want_stats,
        )
        if not want_stats:
            return loss_total, dict(loss_sum=0.0, n_rows=n_elig_total, mean_loss=float("nan"))
        return loss_total, dict(loss_sum=raw_loss_sum, n_rows=n_elig_total, mean_loss=raw_loss_sum / max(n_elig_total, 1))

    def _eval_world_subset(
        self,
        c_model: nn.Module,
        channel: str,
        u_list: list[int],
        *,
        lpc_map: Mapping[int, torch.Tensor | None] | None = None,
        counts_list: list[int] | None = None,
        w_sums_t: torch.Tensor | None = None,
        denom: float = 1.0,
        equal_world_weights: bool = False,
        want_stats: bool = True,
    ) -> tuple[torch.Tensor, float, int]:
        rate_head: RateHeadM2 = c_model.rate_head
        dev = self.dev
        u_tensor = torch.tensor(u_list, dtype=torch.long, device=dev)
        h1_all = c_model.prefix_h1(channel, u_tensor)
        delta_all, theta_all = rate_head(h1_all)
        smooth_all = self.smooth_weight * rate_head.smoothness_penalty(theta_all)
        grid_groups: dict[Any, list[tuple[int, int]]] = {}
        flux_bin_groups: dict[Any, list[tuple[int, int]]] = {}
        int_groups: dict[tuple[float, float], list[tuple[int, int]]] = {}
        for idx_u, wi in enumerate(u_list):
            sp = self.specs[wi]
            if sp["kind"] in ("grid", "grid_cc", "cal_sigma_bins", "cal_sigma_cc_bins"):
                grid_groups.setdefault(sp["grid_key"], []).append((idx_u, wi))
            elif sp["kind"] == "flux_calibrated_bins":
                flux_bin_groups.setdefault(sp["f_key"], []).append((idx_u, wi))
            else:
                int_groups.setdefault(sp["q_key"], []).append((idx_u, wi))
        n_u = float(max(len(u_list), 1))
        loss_terms: list[torch.Tensor] = []
        raw_stat_terms: list[torch.Tensor] = []
        n_elig_total = 0

        def _acc(wi_l: list[int], ell_grp: torch.Tensor) -> None:
            nonlocal n_elig_total
            if equal_world_weights or w_sums_t is None:
                loss_terms.append(ell_grp.sum() / n_u)
            else:
                wi_t = torch.tensor(wi_l, dtype=torch.long, device=dev)
                loss_terms.append((w_sums_t[wi_t] * ell_grp).sum() / denom)
            n_grp = [int(counts_list[wi]) for wi in wi_l] if counts_list is not None else [1 for _ in wi_l]
            n_elig_total += sum(n_grp)
            if want_stats:
                raw_stat_terms.append((ell_grp.detach() * torch.tensor(n_grp, dtype=torch.float64, device=dev)).sum())
        for g_key, members in grid_groups.items():
            idx_t = torch.tensor([m[0] for m in members], dtype=torch.long, device=dev)
            wi_l = [m[1] for m in members]
            e_g = self.specs[wi_l[0]]["e_grid"]
            b_perp_g = self._get_cached_b_perp(rate_head, g_key, e_g)
            log_sig_pred, _ = c_model._log_sigma_from_h1(
                channel, h1_all[idx_t], e_g[None, :], detach_s_head=False, b_perp=b_perp_g,
                precomputed_head=(delta_all[idx_t], theta_all[idx_t]),
            )
            if any(self.specs[wi].get("is_cc", False) for wi in wi_l):
                lpc_rows = [
                    lpc_map[wi].to(device=dev, dtype=torch.float64)  # type: ignore[index]
                    if self.specs[wi].get("is_cc", False) else torch.zeros_like(e_g)
                    for wi in wi_l
                ]
                log_sig_pred = log_sig_pred + torch.stack(lpc_rows, dim=0)
            log_sig_tgt = torch.stack([self.specs[wi]["log_sigma_grid"] for wi in wi_l], dim=0)
            w_grid = torch.stack([self.specs[wi]["weights"] for wi in wi_l], dim=0)
            _acc(wi_l, (w_grid * _huber_mse(log_sig_pred - log_sig_tgt, self.huber_delta)).sum(dim=-1) + smooth_all[idx_t])
        for f_key, members in flux_bin_groups.items():
            idx_t = torch.tensor([m[0] for m in members], dtype=torch.long, device=dev)
            wi_l = [m[1] for m in members]
            e_flat, lw_phi_bq, n_bins = self._flux_bin_cache[f_key]
            b_perp_f = self._get_cached_b_perp(rate_head, f_key, e_flat)
            log_sig_f, _ = c_model._log_sigma_from_h1(
                channel, h1_all[idx_t], e_flat[None, :], detach_s_head=True, b_perp=b_perp_f,
                precomputed_head=(delta_all[idx_t], theta_all[idx_t]),
            )
            log_sig_bq = log_sig_f.view(len(wi_l), n_bins, 4)
            log_int_pred_b = torch.logsumexp(log_sig_bq + lw_phi_bq[None, :, :], dim=-1)
            log_int_tgt_b = torch.stack([self.specs[wi]["log_int_bins"] for wi in wi_l], dim=0)
            log_tot_pred = torch.logsumexp(log_int_pred_b, dim=-1)
            log_tot_tgt = torch.stack([self.specs[wi]["log_rate_total"] for wi in wi_l], dim=0)
            ell_grp = (
                _huber_mse(log_int_pred_b - log_int_tgt_b, self.huber_delta).mean(dim=-1)
                + 0.5 * _huber_mse(log_tot_pred - log_tot_tgt, self.huber_delta)
                + smooth_all[idx_t]
            )
            _acc(wi_l, ell_grp)
        for q_key, members in int_groups.items():
            idx_t = torch.tensor([m[0] for m in members], dtype=torch.long, device=dev)
            wi_l = [m[1] for m in members]
            e_q_w, lw_q_w = self._quad_cache[q_key]
            b_perp_q = self._get_cached_b_perp(rate_head, ("quad", q_key), e_q_w)
            theta_grp = theta_all[idx_t]
            log_sig_q, _ = c_model._log_sigma_from_h1(
                channel, h1_all[idx_t], e_q_w[None, :], detach_s_head=True, b_perp=b_perp_q,
                precomputed_head=(delta_all[idx_t], theta_grp),
            )
            log_int_pred = torch.logsumexp(log_sig_q + lw_q_w[None, :], dim=-1)
            log_rt_tgt = torch.stack([self.specs[wi]["log_rate_total"] for wi in wi_l], dim=0)
            if rate_head.n_shape > 0:
                l2_mask = torch.tensor(
                    [1.0 if self.specs[wi].get("use_shape_l2", True) else 0.0 for wi in wi_l],
                    dtype=torch.float64,
                    device=dev,
                )
                shape_l2 = self.integral_shape_l2 * l2_mask * theta_grp.pow(2).sum(dim=-1)
            else:
                shape_l2 = 0.0
            _acc(wi_l, _huber_mse(log_int_pred - log_rt_tgt, self.huber_delta) + smooth_all[idx_t] + shape_l2)
        loss_total = torch.stack(loss_terms).sum()
        raw_loss_sum = float(torch.stack(raw_stat_terms).sum().item()) if want_stats and raw_stat_terms else 0.0
        return loss_total, raw_loss_sum, n_elig_total

    def _get_or_build_all_worlds_plan(
        self, c_model: nn.Module, rate_head: RateHeadM2, local_pairs: list[tuple[str, int]], *, use_native_fast: bool
    ) -> dict[str, Any]:
        dev = self.dev
        rate_mode = str(getattr(rate_head, "rate_mode", "s_head_residual"))
        use_s_head = rate_mode != "direct_log_sigma_over_e"
        n_cls = int(c_model.cls.num_embeddings) if (use_native_fast and hasattr(c_model, "cls")) else 0
        plan_key = (
            tuple(local_pairs), bool(use_native_fast), rate_mode, int(rate_head.rate_knots),
            round(float(rate_head.log_e_lo), 12), round(float(rate_head.log_e_span), 12),
            round(float(getattr(c_model, "e_lo", 0.0)), 9) if (use_native_fast and use_s_head) else 0.0,
            round(float(getattr(c_model, "e_hi", 0.0)), 9) if (use_native_fast and use_s_head) else 0.0,
            n_cls, str(dev),
        )
        hit = self._all_worlds_plan_cache.get(plan_key)
        if hit is not None:
            self._all_worlds_plan_cache.move_to_end(plan_key)
            return hit
        u_tensor = torch.tensor([wi for _, wi in local_pairs], dtype=torch.long, device=dev)
        plan: dict[str, Any] = dict(
            use_native_fast=bool(use_native_fast), use_s_head=bool(use_s_head), n_local=len(local_pairs), u_tensor=u_tensor
        )
        if use_native_fast:
            plan["cls_i"] = (
                torch.stack([c_model.reactions[ch].initial_classes for ch, _ in local_pairs], dim=0)
                .to(device=dev, dtype=torch.long).contiguous()
            )
            grid_items, flux_items = [], []
            int_items_by_q: dict[int, list[tuple[int, str, int]]] = {}
            for pos, (ch, wi) in enumerate(local_pairs):
                sp = self.specs[wi]
                kind = sp["kind"]
                if kind in ("grid", "grid_cc", "cal_sigma_bins", "cal_sigma_cc_bins"):
                    grid_items.append((pos, ch, wi))
                elif kind == "flux_calibrated_bins":
                    flux_items.append((pos, ch, wi))
                else:
                    int_items_by_q.setdefault(int(sp["e_quad"].numel()), []).append((pos, ch, wi))
            if grid_items:
                g_idx, g_log_e, g_bp, g_tgt, g_w, g_p2w, g_ys, g_cj, g_cc = [], [], [], [], [], [], [], [], []
                g_has_cc = False
                for g_pos, (pos, ch, wi) in enumerate(grid_items):
                    sp = self.specs[wi]
                    e_g = sp["e_grid"].to(device=dev, dtype=torch.float64)
                    q_len = int(e_g.numel())
                    g_idx.append(pos)
                    g_log_e.append(torch.log(e_g.clamp_min(1e-12)))
                    g_bp.append(self._get_cached_b_perp(rate_head, sp["grid_key"], e_g)[0])
                    g_tgt.append(sp["log_sigma_grid"].to(device=dev, dtype=torch.float64))
                    g_w.append(sp["weights"].to(device=dev, dtype=torch.float64))
                    g_p2w.append(torch.full((q_len,), g_pos, dtype=torch.long, device=dev))
                    is_cc = bool(sp.get("is_cc", False))
                    g_has_cc = g_has_cc or is_cc
                    g_cc.append((wi, is_cc, None if is_cc else torch.zeros(q_len, dtype=torch.float64, device=dev)))
                    if use_s_head:
                        ys_j, cj_j = c_model._precompute_s_head_geom(ch, e_g)
                        g_ys.append(ys_j)
                        g_cj.append(cj_j)
                plan["grid"] = dict(
                    idx_t=torch.tensor(g_idx, dtype=torch.long, device=dev), pt_to_w=torch.cat(g_p2w, dim=0),
                    log_e=torch.cat(g_log_e, dim=0), b_perp=torch.cat(g_bp, dim=0).contiguous(),
                    tgt=torch.cat(g_tgt, dim=0), w=torch.cat(g_w, dim=0), has_cc=g_has_cc, cc_entries=g_cc,
                    y_s=torch.cat(g_ys, dim=0) if use_s_head else None,
                    const_jac=torch.cat(g_cj, dim=0) if use_s_head else None,
                )
            else:
                plan["grid"] = None
            if flux_items:
                f_idx, f_log_e, f_bp, f_lw, f_int_tgt, f_tot_tgt, f_b2w, f_bin_inv, f_ys, f_cj = ([] for _ in range(10))
                for f_pos, (pos, ch, wi) in enumerate(flux_items):
                    sp = self.specs[wi]
                    e_flat, lw_phi_bq, n_bins = self._flux_bin_cache[sp["f_key"]]
                    e_flat_d = e_flat.to(device=dev, dtype=torch.float64)
                    f_idx.append(pos)
                    f_log_e.append(torch.log(e_flat_d.clamp_min(1e-12)).view(n_bins, 4))
                    f_bp.append(self._get_cached_b_perp(rate_head, sp["f_key"], e_flat_d)[0].view(n_bins, 4, int(rate_head.n_shape)))
                    f_lw.append(lw_phi_bq.to(device=dev, dtype=torch.float64))
                    f_int_tgt.append(sp["log_int_bins"].to(device=dev, dtype=torch.float64))
                    f_tot_tgt.append(sp["log_rate_total"].to(device=dev, dtype=torch.float64))
                    f_b2w.append(torch.full((n_bins,), f_pos, dtype=torch.long, device=dev))
                    f_bin_inv.append(torch.full((n_bins,), 1.0 / float(n_bins), dtype=torch.float64, device=dev))
                    if use_s_head:
                        ys_j, cj_j = c_model._precompute_s_head_geom(ch, e_flat_d)
                        f_ys.append(ys_j)
                        f_cj.append(cj_j)
                bin_to_w = torch.cat(f_b2w, dim=0)
                plan["flux"] = dict(
                    m_f=len(flux_items), n_bins_tot=int(bin_to_w.numel()),
                    idx_t=torch.tensor(f_idx, dtype=torch.long, device=dev), bin_to_w=bin_to_w,
                    bin_inv_n=torch.cat(f_bin_inv, dim=0), log_e_bq=torch.cat(f_log_e, dim=0).contiguous(),
                    b_perp_bq=torch.cat(f_bp, dim=0).contiguous(), lw_phi_bq=torch.cat(f_lw, dim=0).contiguous(),
                    int_tgt=torch.cat(f_int_tgt, dim=0), tot_tgt=torch.stack(f_tot_tgt, dim=0),
                    y_s=torch.cat(f_ys, dim=0) if use_s_head else None,
                    const_jac=torch.cat(f_cj, dim=0) if use_s_head else None,
                    pt_to_w=bin_to_w.repeat_interleave(4) if use_s_head else None,
                )
            else:
                plan["flux"] = None
            int_plans = []
            for items in int_items_by_q.values():
                i_idx, i_log_e, i_bp, i_lw, i_tgt, i_l2, i_ys, i_cj = ([] for _ in range(8))
                for pos, ch, wi in items:
                    sp = self.specs[wi]
                    e_qw, lw_qw = self._quad_cache[sp["q_key"]]
                    e_qw_d = e_qw.to(device=dev, dtype=torch.float64)
                    i_idx.append(pos)
                    i_log_e.append(torch.log(e_qw_d.clamp_min(1e-12)))
                    i_bp.append(self._get_cached_b_perp(rate_head, ("quad", sp["q_key"]), e_qw_d)[0])
                    i_lw.append(lw_qw.to(device=dev, dtype=torch.float64))
                    i_tgt.append(sp["log_rate_total"].to(device=dev, dtype=torch.float64))
                    i_l2.append(1.0 if sp.get("use_shape_l2", True) else 0.0)
                    if use_s_head:
                        ys_j, cj_j = c_model._precompute_s_head_geom(ch, e_qw_d)
                        i_ys.append(ys_j)
                        i_cj.append(cj_j)
                int_plans.append(
                    dict(
                        idx_t=torch.tensor(i_idx, dtype=torch.long, device=dev),
                        log_e_q=torch.stack(i_log_e, dim=0).contiguous(),
                        b_perp_q=torch.stack(i_bp, dim=0).contiguous(),
                        lw_q=torch.stack(i_lw, dim=0).contiguous(),
                        tot_tgt=torch.stack(i_tgt, dim=0),
                        l2_mask=torch.tensor(i_l2, dtype=torch.float64, device=dev),
                        y_s_q=torch.stack(i_ys, dim=0).contiguous() if use_s_head else None,
                        const_jac_q=torch.stack(i_cj, dim=0).contiguous() if use_s_head else None,
                    )
                )
            plan["integral"] = int_plans
        else:
            ch_order: list[str] = []
            ch_to_wis: dict[str, list[int]] = {}
            for ch, wi in local_pairs:
                if ch not in ch_to_wis:
                    ch_order.append(ch)
                    ch_to_wis[ch] = []
                ch_to_wis[ch].append(wi)
            ch_entries = [(ch, torch.tensor(ch_to_wis[ch], dtype=torch.long, device=dev)) for ch in ch_order]
            flat_pairs = [(ch, wi) for ch in ch_order for wi in ch_to_wis[ch]]
            plan["ch_entries"] = ch_entries
            grid_g: dict[tuple[str, Any], list[tuple[int, int]]] = {}
            flux_g: dict[tuple[str, Any], list[tuple[int, int]]] = {}
            int_g: dict[tuple[str, tuple[float, float]], list[tuple[int, int]]] = {}
            for pos, (ch, wi) in enumerate(flat_pairs):
                sp = self.specs[wi]
                if sp["kind"] in ("grid", "grid_cc", "cal_sigma_bins", "cal_sigma_cc_bins"):
                    grid_g.setdefault((ch, sp["grid_key"]), []).append((pos, wi))
                elif sp["kind"] == "flux_calibrated_bins":
                    flux_g.setdefault((ch, sp["f_key"]), []).append((pos, wi))
                else:
                    int_g.setdefault((ch, sp["q_key"]), []).append((pos, wi))
            plan["fb_grid"] = [
                dict(
                    ch=ch, idx_t=torch.tensor([m[0] for m in mem], dtype=torch.long, device=dev),
                    wi_l=[m[1] for m in mem],
                    e_g=self.specs[mem[0][1]]["e_grid"].to(device=dev, dtype=torch.float64),
                    b_perp=self._get_cached_b_perp(rate_head, g_key, self.specs[mem[0][1]]["e_grid"].to(device=dev, dtype=torch.float64)),
                    has_cc=any(self.specs[m[1]].get("is_cc", False) for m in mem),
                    tgt=torch.stack([self.specs[m[1]]["log_sigma_grid"].to(device=dev, dtype=torch.float64) for m in mem], dim=0),
                    w=torch.stack([self.specs[m[1]]["weights"].to(device=dev, dtype=torch.float64) for m in mem], dim=0),
                )
                for (ch, g_key), mem in grid_g.items()
            ]
            plan["fb_flux"] = [
                dict(
                    ch=ch, idx_t=torch.tensor([m[0] for m in mem], dtype=torch.long, device=dev),
                    m_f=len(mem), n_bins=self._flux_bin_cache[f_key][2],
                    e_flat=self._flux_bin_cache[f_key][0].to(device=dev, dtype=torch.float64),
                    lw_phi_bq=self._flux_bin_cache[f_key][1].to(device=dev, dtype=torch.float64),
                    b_perp=self._get_cached_b_perp(rate_head, f_key, self._flux_bin_cache[f_key][0].to(device=dev, dtype=torch.float64)),
                    int_tgt=torch.stack([self.specs[m[1]]["log_int_bins"].to(device=dev, dtype=torch.float64) for m in mem], dim=0),
                    tot_tgt=torch.stack([self.specs[m[1]]["log_rate_total"].to(device=dev, dtype=torch.float64) for m in mem], dim=0),
                )
                for (ch, f_key), mem in flux_g.items()
            ]
            plan["fb_int"] = [
                dict(
                    ch=ch, idx_t=torch.tensor([m[0] for m in mem], dtype=torch.long, device=dev),
                    e_q=self._quad_cache[q_key][0].to(device=dev, dtype=torch.float64),
                    lw_q=self._quad_cache[q_key][1].to(device=dev, dtype=torch.float64),
                    b_perp=self._get_cached_b_perp(rate_head, ("quad", q_key), self._quad_cache[q_key][0].to(device=dev, dtype=torch.float64)),
                    tot_tgt=torch.stack([self.specs[m[1]]["log_rate_total"].to(device=dev, dtype=torch.float64) for m in mem], dim=0),
                    l2_mask=torch.tensor([1.0 if self.specs[m[1]].get("use_shape_l2", True) else 0.0 for m in mem], dtype=torch.float64, device=dev),
                )
                for (ch, q_key), mem in int_g.items()
            ]

        self._all_worlds_plan_cache[plan_key] = plan
        while len(self._all_worlds_plan_cache) > 16:
            self._all_worlds_plan_cache.popitem(last=False)
        return plan

    def _eval_all_worlds_shard(
        self, c_model: nn.Module, local_pairs: list[tuple[str, int]], *, lpc_map: Mapping[int, torch.Tensor | None] | None = None
    ) -> torch.Tensor:
        rate_head: RateHeadM2 = c_model.rate_head
        dev = self.dev
        use_native_fast = bool(getattr(c_model, "_m2_native_rate_ops", False)) and isinstance(rate_head, RateHeadM2)
        plan = self._get_or_build_all_worlds_plan(c_model, rate_head, local_pairs, use_native_fast=use_native_fast)

        if plan["use_native_fast"]:
            h1_all = c_model.prefix_h1_multi(plan["cls_i"], plan["u_tensor"])
            delta_all, theta_all = rate_head(h1_all)
            smooth_all = self.smooth_weight * rate_head.smoothness_penalty(theta_all)
            log_i_ref = rate_head.log_i_ref.to(device=dev, dtype=torch.float64)
            use_s_head, has_shape = bool(plan["use_s_head"]), rate_head.n_shape > 0
            ell_parts: list[torch.Tensor] = []

            gp = plan["grid"]
            if gp is not None:
                idx_t, pt_to_w = gp["idx_t"], gp["pt_to_w"]
                base_g = (
                    c_model._s_head_log_2mt_ps_flat(h1_all[idx_t], gp["y_s"], gp["const_jac"], pt_to_w, detach_s_head=False)
                    if use_s_head else gp["log_e"]
                )
                log_sig_pred = base_g + (log_i_ref + delta_all[idx_t])[pt_to_w]
                if has_shape:
                    log_sig_pred = log_sig_pred + (gp["b_perp"] * theta_all[idx_t][pt_to_w]).sum(dim=-1)
                if gp["has_cc"]:
                    lpc_parts = [
                        lpc_map[wi].to(device=dev, dtype=torch.float64) if is_cc else zero_v  # type: ignore[index]
                        for wi, is_cc, zero_v in gp["cc_entries"]
                    ]
                    log_sig_pred = log_sig_pred + torch.cat(lpc_parts, dim=0)
                ell_parts.append((gp["w"] * _huber_mse(log_sig_pred - gp["tgt"], self.huber_delta)).sum() + smooth_all[idx_t].sum())

            fp = plan["flux"]
            if fp is not None:
                idx_t, bin_to_w = fp["idx_t"], fp["bin_to_w"]
                base_f = (
                    c_model._s_head_log_2mt_ps_flat(h1_all[idx_t], fp["y_s"], fp["const_jac"], fp["pt_to_w"], detach_s_head=True).view(fp["n_bins_tot"], 4)
                    if use_s_head else fp["log_e_bq"]
                )
                log_sig_bq = base_f + (log_i_ref + delta_all[idx_t])[bin_to_w, None]
                if has_shape:
                    log_sig_bq = log_sig_bq + (fp["b_perp_bq"] * theta_all[idx_t][bin_to_w][:, None, :]).sum(dim=-1)
                log_int_pred_b = torch.logsumexp(log_sig_bq + fp["lw_phi_bq"], dim=-1)
                ell_bins_sum = (_huber_mse(log_int_pred_b - fp["int_tgt"], self.huber_delta) * fp["bin_inv_n"]).sum()
                m_f = int(fp["m_f"])
                mx = torch.full((m_f,), -math.inf, dtype=torch.float64, device=dev).scatter_reduce(0, bin_to_w, log_int_pred_b.detach(), "amax")
                s_exp = torch.zeros(m_f, dtype=torch.float64, device=dev).index_add(0, bin_to_w, torch.exp(log_int_pred_b - mx[bin_to_w]))
                log_tot_pred = torch.log(s_exp) + mx
                ell_parts.append(ell_bins_sum + (0.5 * _huber_mse(log_tot_pred - fp["tot_tgt"], self.huber_delta)).sum() + smooth_all[idx_t].sum())

            for ip in plan["integral"]:
                idx_t = ip["idx_t"]
                base_i = (
                    c_model._s_head_log_2mt_ps_2d(h1_all[idx_t], ip["y_s_q"], ip["const_jac_q"], detach_s_head=True)
                    if use_s_head else ip["log_e_q"]
                )
                log_sig_q = base_i + (log_i_ref + delta_all[idx_t])[:, None]
                if has_shape:
                    theta_i = theta_all[idx_t]
                    log_sig_q = log_sig_q + (ip["b_perp_q"] * theta_i[:, None, :]).sum(dim=-1)
                    shape_l2_sum = (self.integral_shape_l2 * ip["l2_mask"] * theta_i.pow(2).sum(dim=-1)).sum()
                else:
                    shape_l2_sum = 0.0
                log_int_pred = torch.logsumexp(log_sig_q + ip["lw_q"], dim=-1)
                ell_parts.append(_huber_mse(log_int_pred - ip["tot_tgt"], self.huber_delta).sum() + smooth_all[idx_t].sum() + shape_l2_sum)
            return torch.stack(ell_parts).sum()

        h1_all = torch.cat([c_model.prefix_h1(ch, wi_t) for ch, wi_t in plan["ch_entries"]], dim=0)
        delta_all, theta_all = rate_head(h1_all)
        smooth_all = self.smooth_weight * rate_head.smoothness_penalty(theta_all)
        ell_parts = []
        for g in plan["fb_grid"]:
            idx_t = g["idx_t"]
            log_sig_pred, _ = c_model._log_sigma_from_h1(
                g["ch"], h1_all[idx_t], g["e_g"][None, :], detach_s_head=False, b_perp=g["b_perp"],
                precomputed_head=(delta_all[idx_t], theta_all[idx_t]),
            )
            if g["has_cc"]:
                lpc_rows = [
                    lpc_map[wi].to(device=dev, dtype=torch.float64) if self.specs[wi].get("is_cc", False) else torch.zeros_like(g["e_g"])  # type: ignore[index]
                    for wi in g["wi_l"]
                ]
                log_sig_pred = log_sig_pred + torch.stack(lpc_rows, dim=0)
            ell_parts.append(((g["w"] * _huber_mse(log_sig_pred - g["tgt"], self.huber_delta)).sum(dim=-1) + smooth_all[idx_t]).sum())
        for f in plan["fb_flux"]:
            idx_t = f["idx_t"]
            log_sig_f, _ = c_model._log_sigma_from_h1(
                f["ch"], h1_all[idx_t], f["e_flat"][None, :], detach_s_head=True, b_perp=f["b_perp"],
                precomputed_head=(delta_all[idx_t], theta_all[idx_t]),
            )
            log_int_pred_b = torch.logsumexp(log_sig_f.view(f["m_f"], f["n_bins"], 4) + f["lw_phi_bq"][None, :, :], dim=-1)
            log_tot_pred = torch.logsumexp(log_int_pred_b, dim=-1)
            ell_parts.append((_huber_mse(log_int_pred_b - f["int_tgt"], self.huber_delta).mean(dim=-1) + 0.5 * _huber_mse(log_tot_pred - f["tot_tgt"], self.huber_delta) + smooth_all[idx_t]).sum())
        for qg in plan["fb_int"]:
            idx_t = qg["idx_t"]
            theta_grp = theta_all[idx_t]
            log_sig_q, _ = c_model._log_sigma_from_h1(
                qg["ch"], h1_all[idx_t], qg["e_q"][None, :], detach_s_head=True, b_perp=qg["b_perp"],
                precomputed_head=(delta_all[idx_t], theta_grp),
            )
            log_int_pred = torch.logsumexp(log_sig_q + qg["lw_q"][None, :], dim=-1)
            shape_l2 = self.integral_shape_l2 * qg["l2_mask"] * theta_grp.pow(2).sum(dim=-1) if rate_head.n_shape > 0 else 0.0
            ell_parts.append((_huber_mse(log_int_pred - qg["tot_tgt"], self.huber_delta) + smooth_all[idx_t] + shape_l2).sum())
        return torch.stack(ell_parts).sum()

    def all_worlds_loss(
        self,
        c_model: nn.Module,
        *,
        lpc_map: Mapping[int, torch.Tensor | None] | None = None,
        step: int = 1,
        pcc_warmup: int = 0,
        want_stats: bool = True,
        rank: int = 0,
        world_size: int = 1,
        ddp: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        ws, rk = int(world_size), int(rank)
        if ws < 1 or not (0 <= rk < ws):
            raise ValueError(f"Invalid DDP shard arguments: rank={rank!r}, world_size={world_size!r}")
        rate_head: RateHeadM2 | None = getattr(c_model, "rate_head", None)
        dev = self.dev
        if rate_head is None or not self.worlds_by_channel:
            return torch.zeros((), dtype=torch.float64, device=dev), dict(loss_sum=0.0, n_worlds=0, n_local_worlds=0, mean_loss=float("nan"))

        allow_cc = (int(step) > int(pcc_warmup)) and (lpc_map is not None)
        reactions = getattr(c_model, "reactions", {})
        active_pairs = [
            (ch, wi)
            for ch, w_indices in self.worlds_by_channel.items()
            if ch in reactions
            for wi in w_indices
            if (not self.specs[wi].get("is_cc", False)) or (allow_cc and lpc_map is not None and lpc_map.get(wi) is not None)
        ]
        n_total = len(active_pairs)
        if n_total == 0:
            return torch.zeros((), dtype=torch.float64, device=dev), dict(loss_sum=0.0, n_worlds=0, n_local_worlds=0, mean_loss=float("nan"))

        if ws == 1:
            local_pairs = active_pairs
        else:
            q_cnt, rem = divmod(n_total, ws)
            start = rk * q_cnt + min(rk, rem)
            local_pairs = active_pairs[start : start + q_cnt + (1 if rk < rem else 0)]
        n_local = len(local_pairs)
        if n_local == 0:
            loss_local = torch.zeros((), dtype=torch.float64, device=dev)
            local_loss_sum_t = torch.zeros((), dtype=torch.float64, device=dev)
        else:
            ell_sum = self._eval_all_worlds_shard(c_model, local_pairs, lpc_map=lpc_map)
            loss_local = ell_sum * (float(ws) / float(n_total))
            local_loss_sum_t = ell_sum.detach()
        if not want_stats:
            return loss_local, dict(loss_sum=0.0, n_worlds=n_total, n_local_worlds=n_local, mean_loss=float("nan"))
        if ddp and ws > 1 and dist.is_available() and dist.is_initialized():
            stat_buf = torch.stack((local_loss_sum_t.to(device=dev, dtype=torch.float64), torch.tensor(float(n_local), dtype=torch.float64, device=dev)))
            dist.all_reduce(stat_buf, op=dist.ReduceOp.SUM)
            g_sum, g_cnt_f = stat_buf.tolist()
            g_cnt = int(round(g_cnt_f))
            return loss_local, dict(loss_sum=float(g_sum), n_worlds=g_cnt, n_local_worlds=n_local, mean_loss=(float(g_sum) / float(g_cnt)) if g_cnt > 0 else float("nan"))
        local_sum_val = float(local_loss_sum_t.item()) if n_local > 0 else 0.0
        return loss_local, dict(loss_sum=local_sum_val, n_worlds=n_total, n_local_worlds=n_local, mean_loss=(local_sum_val / float(n_local)) if n_local > 0 else float("nan"))
__all__ = ["ChannelRateManager"]
