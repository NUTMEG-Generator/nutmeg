"""Unified M2TheoryRegularizerManager coordinating T1-T4 soft theory penalties."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from .cba_matching import _CBAMatchingMixin
from .config import (
    CHARGE_SYMMETRY_PAIRS,
    LFU_CHANNEL_PAIRS,
    TheoryRegularizerConfig,
    ZProbeRecipe,
)
from .t1_rates import RateHeadTheoryRegularizer
from .t2_pool import TheoryPoolCache
from .t2_positivity import (
    _clip_event_leverage,
    _eval_log_sigma_respecting_abs_rate,
    evaluate_az_n3_on_weights,
    evaluate_born_and_cone_on_weights,
    route_event_score_gradients,
)
from .t3_born import TwinStencilRegularizer


class M2TheoryRegularizerManager(_CBAMatchingMixin):
    """Coordinates T1-T4 soft theory penalties cleanly inside ``m2_multichan/trainer.py``."""

    def __init__(
        self,
        cfg: TheoryRegularizerConfig,
        registry: Mapping[str, Any],
        active_channels: Sequence[str],
        c_model: nn.Module | None = None,
        device: torch.device | str = "cpu",
    ):
        self.cfg = cfg
        self.registry = registry
        self.active_channels = list(active_channels)
        self.dev = torch.device(device)

        self.t1 = (
            RateHeadTheoryRegularizer(cfg, registry, active_channels, c_model=c_model, device=device)
            if cfg.has_mode("rate_head_theory")
            else None
        )
        self.pool_cache = (
            TheoryPoolCache(cfg, registry, active_channels, c_model=c_model)
            if (cfg.has_mode("interior_born_cone") or cfg.has_mode("az_n3"))
            else None
        )
        self.t3 = (
            TwinStencilRegularizer(cfg, registry, active_channels=active_channels, c_model=c_model)
            if cfg.has_mode("twin_stencil")
            else None
        )

    @property
    def enabled(self) -> bool:
        return self.cfg.enabled

    def is_t1_step(self, step: int) -> bool:
        return (self.t1 is not None) and (int(step) % int(self.cfg.t1_every) == 0)

    def is_t3_step(self, step: int) -> bool:
        t3_ev = int(self.cfg.t3_every) if self.cfg.t3_every is not None else int(self.cfg.every)
        return (self.t3 is not None) and (int(step) % t3_ev == 0)

    def is_periodic_step(self, step: int) -> bool:
        t24 = (self.pool_cache is not None) and (int(step) % int(self.cfg.every) == 0)
        return t24 or self.is_t3_step(step)

    def needs_k_grad_on_step(self, step: int) -> bool:
        """True iff any active penalty on ``step`` backpropagates into ``K`` / ``context`` weights."""
        if not self.is_periodic_step(step):
            return False
        if self.cfg.has_mode("interior_born_cone") and self.cfg.t2_grad_scope == "joint_zck":
            return True
        if self.cfg.has_mode("az_n3") and self.cfg.t4_grad_scope in ("joint_zck", "k_only"):
            return True
        if self.cfg.has_mode("twin_stencil") and self.cfg.t3_grad_scope in ("joint_zck", "k_only"):
            return True
        return False

    def needs_c_grad_on_step(self, step: int) -> bool:
        """True iff any active penalty on ``step`` backpropagates into ``C`` / ``C.rate_head`` weights."""
        if self.is_t1_step(step):
            return True
        if not self.is_periodic_step(step):
            return False
        if self.cfg.has_mode("interior_born_cone"):
            return True
        if self.cfg.has_mode("twin_stencil") and self.cfg.t3_grad_scope in ("joint_zck", "c_z_rate"):
            return True
        return False

    @staticmethod
    def _eval_entry_log_sigma(
        c_model: nn.Module,
        channel: str,
        e_t: torch.Tensor,
        z_p: torch.Tensor,
        *,
        use_rate_head: bool,
    ) -> torch.Tensor:
        lsig, _ = _eval_log_sigma_respecting_abs_rate(c_model, channel, e_t, z_p, use_rate_head=use_rate_head)
        return lsig

    def _run_t2_t4(
        self,
        step: int,
        *,
        network: nn.ModuleDict,
        ema,
        k_trainer,
        ucat: dict[str, Any],
        device: torch.device,
        backward_scale: float = 0.0,
        rank: int = 0,
    ) -> tuple[float, dict[str, float]]:
        """Two-pass chunked T2/T4 evaluation (+ optional memory-safe surrogate backward).

        Pass 1: ``no_grad`` forward over chunks -> leaf-tensor autograd over pool weights -> exact
                per-event multipliers ``(g_lp [N], g_lsig [N])`` with selectable gradient routing!
        Pass 2 (only if ``backward_scale > 0``): chunk-by-chunk backward holding only 1 chunk of
                K/C activations in VRAM at a time!
        """
        assert self.pool_cache is not None
        if self.pool_cache.needs_refresh(step) and backward_scale > 0.0:
            self.pool_cache.refresh(
                step, network=network, ema=ema, k_trainer=k_trainer, ucat=ucat, device=device, rank=rank
            )
        if not self.pool_cache.entries:
            return 0.0, {}

        c_model = network["composition"]
        k_model = network["kinematics"]
        context = network["context"]
        zmap = network["zmap"]

        do_t2 = self.cfg.has_mode("interior_born_cone")
        do_t4 = self.cfg.has_mode("az_n3")
        t2_inc_k = do_t2 and (self.cfg.t2_grad_scope == "joint_zck")
        t4_inc_k = do_t4 and (self.cfg.t4_grad_scope in ("joint_zck", "k_only"))
        t2_detach_z = self.cfg.t2_grad_scope == "c_rate_only"
        t4_detach_z = self.cfg.t4_grad_scope != "joint_zck"

        # Pass 1: Collect detached pool values & create leaf tensors for exact weight differentiation
        lp_leaves: list[torch.Tensor] = []
        lsig_leaves: list[torch.Tensor] = []
        ok_list: list[torch.Tensor] = []
        z_detached_list: list[torch.Tensor] = []

        for entry in self.pool_cache.entries:
            ch = entry["channel"]
            rec: ZProbeRecipe = entry["recipe"]
            z_det = rec.eval_z(zmap, device, detach=True)
            z_detached_list.append(z_det)

            lp_val, ok_val = self.pool_cache.eval_pool_conditional_logp_nograd(
                ch,
                entry["geo_chunks"],
                z_det,
                c_model=c_model,
                k_model=k_model,
                context=context,
                zmap=zmap,
                ucat=ucat,
                device=device,
            )
            e_t = entry["e_nu"].to(device)
            use_rh = bool(self.pool_cache.ch_has_abs_rate.get(ch, False))
            with torch.no_grad():
                lsig_val = self._eval_entry_log_sigma(c_model, ch, e_t, z_det, use_rate_head=use_rh)

            ok_both = ok_val & entry["ok0"].to(device)
            ok_list.append(ok_both)
            lp_leaves.append(lp_val.detach().clone().requires_grad_(backward_scale > 0.0))
            lsig_leaves.append(lsig_val.detach().clone().requires_grad_(backward_scale > 0.0))

        # Build scalar loss L(lp_leaves, lsig_leaves) with torch.enable_grad()
        t2_losses: list[torch.Tensor] = []
        t4_losses: list[torch.Tensor] = []
        born_chi2_vals, cone_vals, cone_vf_vals, n_cells_vals, az_chi2_vals = [], [], [], [], []
        int_born_vals, ext_born_vals, ext_cone_vf_vals = [], [], []
        probe_ch_cba: dict[tuple[int, str], dict[str, Any]] = {}

        with torch.enable_grad() if backward_scale > 0.0 else torch.no_grad():
            for ei, entry in enumerate(self.pool_cache.entries):
                ch = entry["channel"]
                ok_both = ok_list[ei]
                lp0 = entry["logp0_cond"].to(device)
                log_r = torch.where(ok_both, (lp_leaves[ei] - lp0).clamp(-4.0, 4.0), torch.zeros_like(lp_leaves[ei]))
                sig_scale = float(entry.get("sig_scale", 1.0))
                # Exact Case C rate-coupled event weight: w_i = sig_scale * sigma_tot(E_i; theta) * r_i^{cond}(theta)
                w_ev = torch.where(
                    ok_both,
                    sig_scale * torch.exp((lsig_leaves[ei] + log_r).clamp(-60.0, 40.0)),
                    torch.zeros_like(log_r),
                )

                if do_t2:
                    lt2, st2, cba_b = evaluate_born_and_cone_on_weights(
                        w_ev,
                        entry["born_obj"],
                        born_weight=float(self.cfg.t2_born_weight),
                        cone_weight=float(self.cfg.t2_cone_weight),
                        cone_margin=float(self.cfg.t2_cone_margin),
                        huber_delta=float(self.cfg.t2_huber_delta),
                    )
                    nc_e = int(st2.get("n_cells", 0))
                    n_cells_vals.append(nc_e)
                    if nc_e > 0:
                        t2_losses.append(lt2)
                        born_chi2_vals.append(st2["born_chi2_dof"])
                        cone_vals.append(st2["cone_loss"])
                        cone_vf_vals.append(st2["cone_viol_frac"])
                        if bool(entry.get("is_extrap", False)):
                            ext_born_vals.append(st2["born_chi2_dof"])
                            ext_cone_vf_vals.append(st2["cone_viol_frac"])
                        else:
                            int_born_vals.append(st2["born_chi2_dof"])
                        cba_b["has_abs"] = bool(self.pool_cache.ch_has_abs_rate.get(ch, False))
                        probe_ch_cba[(int(entry["probe_idx"]), ch)] = cba_b

                if do_t4:
                    w0_az = entry.get("sig0_anchor")
                    lt4, st4 = evaluate_az_n3_on_weights(
                        w_ev,
                        entry["kin"],
                        anchor_weights=(w0_az.to(device) if torch.is_tensor(w0_az) else None),
                        harmonics=self.cfg.t4_harmonics,
                        huber_delta=float(self.cfg.t2_huber_delta),
                    )
                    t4_losses.append(lt4)
                    az_chi2_vals.append(st4["az_chi2_dof"])

            lfu_diff_terms: list[torch.Tensor] = []
            csym_diff_terms: list[torch.Tensor] = []
            if do_t2 and (float(self.cfg.t2_lfu_weight) > 0.0 or float(self.cfg.t2_csym_weight) > 0.0):
                probe_ids = sorted({k[0] for k in probe_ch_cba})
                for pid in probe_ids:
                    if float(self.cfg.t2_lfu_weight) > 0.0:
                        for ch_mu, ch_e, _ in LFU_CHANNEL_PAIRS:
                            a = probe_ch_cba.get((pid, ch_mu))
                            b = probe_ch_cba.get((pid, ch_e))
                            if a is not None and b is not None:
                                both_abs = bool(a["has_abs"] and b["has_abs"])
                                lfu_diff_terms.append(self._matched_lfu_cba_loss(a, b, has_abs=both_abs))
                    if float(self.cfg.t2_csym_weight) > 0.0:
                        for ch_nu, ch_nb, _, iso_asym in CHARGE_SYMMETRY_PAIRS:
                            a = probe_ch_cba.get((pid, ch_nu))
                            b = probe_ch_cba.get((pid, ch_nb))
                            if a is not None and b is not None:
                                both_abs = bool(a["has_abs"] and b["has_abs"])
                                csym_diff_terms.append(
                                    self._matched_csym_cba_loss(a, b, isospin_asym=iso_asym, has_abs=both_abs)
                                )

            loss_t2_base = (
                torch.stack(t2_losses).mean() if t2_losses else torch.zeros((), dtype=torch.float64, device=device)
            )
            loss_t2_lfu = (
                torch.stack(lfu_diff_terms).mean()
                if lfu_diff_terms
                else torch.zeros((), dtype=torch.float64, device=device)
            )
            loss_t2_csym = (
                torch.stack(csym_diff_terms).mean()
                if csym_diff_terms
                else torch.zeros((), dtype=torch.float64, device=device)
            )
            loss_t2 = (
                loss_t2_base
                + float(self.cfg.t2_lfu_weight) * loss_t2_lfu
                + float(self.cfg.t2_csym_weight) * loss_t2_csym
            )
            loss_t4 = torch.stack(t4_losses).mean() if t4_losses else torch.zeros((), dtype=torch.float64, device=device)
            total_loss = (float(self.cfg.t2_weight) * loss_t2 if do_t2 else 0.0) + (
                float(self.cfg.t4_weight) * loss_t4 if do_t4 else 0.0
            )
            if not torch.is_tensor(total_loss):
                total_loss = torch.zeros((), dtype=torch.float64, device=device)

            # Pass 2: Chunk-by-chunk surrogate backward with STRICT T2/T4 stream separation!
            # Differentiating T2 and T4 separately guarantees:
            #   (a) T4 azimuthal cos(n phi)/sin(n phi) gradients are NEVER averaged out by T2's within_cell_centered,
            #   (b) T2's grad_scope (e.g. c_z_rate) NEVER leaks T2 gradients into K even when T4 is active,
            #   (c) T4 NEVER leaks gradients into C / C.rate_head.
            if backward_scale > 0.0:
                n_ent = len(self.pool_cache.entries)
                run_t2_bwd = (
                    do_t2
                    and float(self.cfg.t2_weight) > 0.0
                    and torch.isfinite(loss_t2)
                    and loss_t2.requires_grad
                )
                run_t4_bwd = (
                    do_t4
                    and t4_inc_k
                    and float(self.cfg.t4_weight) > 0.0
                    and torch.isfinite(loss_t4)
                    and loss_t4.requires_grad
                )

                if run_t2_bwd:
                    grads_t2 = torch.autograd.grad(
                        float(backward_scale) * float(self.cfg.t2_weight) * loss_t2,
                        (*lp_leaves, *lsig_leaves),
                        retain_graph=run_t4_bwd,
                        allow_unused=True,
                    )
                    g_lp_t2_list = grads_t2[:n_ent]
                    g_lsig_t2_list = grads_t2[n_ent:]

                    for ei, entry in enumerate(self.pool_cache.entries):
                        ch = entry["channel"]
                        rec = entry["recipe"]
                        use_rh = bool(self.pool_cache.ch_has_abs_rate.get(ch, False))

                        # 2a (T2). Rate-head / s_head / prefix gradient (tiny 2-token prefix!)
                        g_lsig = g_lsig_t2_list[ei]
                        if g_lsig is not None and bool((g_lsig != 0).any()):
                            z_live = rec.eval_z(zmap, device, detach=t2_detach_z)
                            e_t = entry["e_nu"].to(device)
                            lsig_live = self._eval_entry_log_sigma(c_model, ch, e_t, z_live, use_rate_head=use_rh)
                            surr_sig = (g_lsig.detach() * lsig_live).sum()
                            if surr_sig.requires_grad and torch.isfinite(surr_sig):
                                surr_sig.backward()

                        # 2b (T2). Chunked event conditional log-p gradient (C, and K iff t2_grad_scope == joint_zck)
                        g_lp_raw = g_lp_t2_list[ei]
                        if g_lp_raw is not None and bool((g_lp_raw != 0).any()):
                            g_lp = route_event_score_gradients(
                                g_lp_raw.detach(),
                                entry["born_obj"],
                                routing=self.cfg.t2_grad_routing,
                                leverage_clip=float(self.cfg.t2_leverage_clip),
                            )
                            if bool((g_lp != 0).any()):
                                for sl_c, (r_sub, phys, geo) in zip(entry["chunk_slices"], entry["geo_chunks"]):
                                    g_c = g_lp[sl_c]
                                    if not bool((g_c != 0).any()):
                                        continue
                                    z_live = rec.eval_z(zmap, device, detach=t2_detach_z)
                                    lp_live, _ = self.pool_cache.eval_single_chunk_conditional_logp(
                                        ch,
                                        r_sub,
                                        phys,
                                        geo,
                                        z_live,
                                        c_model=c_model,
                                        k_model=k_model,
                                        context=context,
                                        zmap=zmap,
                                        ucat=ucat,
                                        device=device,
                                        include_k_grad=t2_inc_k,
                                        include_c_grad=True,
                                    )
                                    surr_lp = (g_c.detach() * lp_live).sum()
                                    if surr_lp.requires_grad and torch.isfinite(surr_lp):
                                        surr_lp.backward()

                if run_t4_bwd:
                    g_lp_t4_list = torch.autograd.grad(
                        float(backward_scale) * float(self.cfg.t4_weight) * loss_t4,
                        lp_leaves,
                        allow_unused=True,
                    )
                    for ei, entry in enumerate(self.pool_cache.entries):
                        ch = entry["channel"]
                        rec = entry["recipe"]
                        g_lp_raw = g_lp_t4_list[ei]
                        if g_lp_raw is None or not bool((g_lp_raw != 0).any()):
                            continue
                        # Preserve within-cell azimuthal cos(n phi)/sin(n phi) signal (NO cell averaging!)
                        g_lp_t4 = _clip_event_leverage(
                            g_lp_raw.detach(), leverage_clip=float(self.cfg.t2_leverage_clip)
                        )
                        if not bool((g_lp_t4 != 0).any()):
                            continue
                        for sl_c, (r_sub, phys, geo) in zip(entry["chunk_slices"], entry["geo_chunks"]):
                            g_c = g_lp_t4[sl_c]
                            if not bool((g_c != 0).any()):
                                continue
                            z_live = rec.eval_z(zmap, device, detach=t4_detach_z)
                            lp_live, _ = self.pool_cache.eval_single_chunk_conditional_logp(
                                ch,
                                r_sub,
                                phys,
                                geo,
                                z_live,
                                c_model=c_model,
                                k_model=k_model,
                                context=context,
                                zmap=zmap,
                                ucat=ucat,
                                device=device,
                                include_k_grad=t4_inc_k,
                                include_c_grad=False,
                            )
                            surr_lp = (g_c.detach() * lp_live).sum()
                            if surr_lp.requires_grad and torch.isfinite(surr_lp):
                                surr_lp.backward()

        metrics: dict[str, float] = {}
        if do_t2:
            metrics.update(
                t2_total=float(loss_t2.detach().item()),
                t2_n_cells=float(np.mean(n_cells_vals)) if n_cells_vals else 0.0,
                t2_born_chi2_dof=float(np.mean(born_chi2_vals)) if born_chi2_vals else 0.0,
                t2_cone_loss=float(np.mean(cone_vals)) if cone_vals else 0.0,
                t2_cone_viol_frac=float(np.mean(cone_vf_vals)) if cone_vf_vals else 0.0,
                t2_lfu_diff=float(loss_t2_lfu.detach().item()),
                t2_csym_diff=float(loss_t2_csym.detach().item()),
            )
            if ext_born_vals:
                metrics["t2_extrap_born_chi2_dof"] = float(np.mean(ext_born_vals))
                metrics["t2_extrap_cone_viol_frac"] = float(np.mean(ext_cone_vf_vals))
            if int_born_vals:
                metrics["t2_interior_born_chi2_dof"] = float(np.mean(int_born_vals))
        if do_t4:
            metrics.update(
                t4_az_loss=float(loss_t4.detach().item()),
                t4_az_chi2_dof=float(np.mean(az_chi2_vals)) if az_chi2_vals else 0.0,
            )
        return float(total_loss.detach().item()), metrics

    @staticmethod
    def _apply_grad_ratio_cap_and_audit(
        buf_slice: torch.Tensor,
        pre_slice: torch.Tensor,
        *,
        cap_grad: bool,
        max_ratio: float,
        want_audit: bool,
    ) -> torch.Tensor | None:
        """GPU-resident sync-free gradient-ratio cap + NaN/Inf revert; returns scalar tensor iff ``want_audit``."""
        delta = buf_slice - pre_slice
        g_nll_t = torch.linalg.vector_norm(pre_slice)
        g_th_t = torch.linalg.vector_norm(delta)
        if cap_grad:
            limit = float(max_ratio) * g_nll_t
            nonfin_th = ~torch.isfinite(g_th_t)
            need_cap = (g_nll_t > 1e-8) & (g_th_t > limit) & (~nonfin_th)
            scale_t = torch.where(need_cap, limit / g_th_t.clamp_min(1e-12), torch.ones_like(g_th_t))
            capped = pre_slice + scale_t * delta
            buf_slice.copy_(torch.where(nonfin_th, pre_slice, torch.where(need_cap, capped, buf_slice)))
            eff_g_th_t = torch.where(
                nonfin_th,
                torch.zeros_like(g_th_t),
                torch.where(need_cap, g_th_t * scale_t, g_th_t),
            )
        else:
            eff_g_th_t = g_th_t
        if want_audit:
            return eff_g_th_t / g_nll_t.clamp_min(1e-12)
        return None

    def step_backward(
        self,
        step: int,
        *,
        network: nn.ModuleDict,
        ema,
        k_trainer,
        ucat: dict[str, Any],
        device: torch.device,
        world_size: int = 1,
        rank: int = 0,
        last_batch: tuple[str, dict[str, torch.Tensor], dict[str, torch.Tensor]] | None = None,
        k_flat=None,
        c_flat=None,
        want_stats: bool = True,
    ) -> dict[str, float]:
        """Execute active theory penalty backwards on ``step`` and return scalar telemetry dict.

        When ``want_stats=False`` on a T1-only step, executes with ZERO ``.item()`` GPU-CPU syncs
        (keeping protective gradient-norm capping and NaN/Inf revert fully active on-device).
        """
        if not self.enabled:
            return {}
        w_scale = self.cfg.warmup_scale(step)
        if w_scale <= 0.0:
            return {}

        do_t1 = self.is_t1_step(step)
        do_t24 = (self.pool_cache is not None) and (int(step) % int(self.cfg.every) == 0)
        do_t3 = self.is_t3_step(step)
        do_periodic = do_t24 or do_t3
        audit_grad = (
            (step % 100 == 0)
            or (step in (1, 10, 50))
            or (do_t1 and self.cfg.t1_every > 1 and (step == self.cfg.t1_every or (step % 100) < self.cfg.t1_every))
        )
        want_audit = bool(want_stats) and audit_grad
        if (not do_t1) and (not do_periodic) and (not want_audit):
            return {}

        c_model = network["composition"]
        k_model = network["kinematics"]
        context = network["context"]
        zmap = network["zmap"]

        metrics: dict[str, float] = {}
        total_loss_val = 0.0

        cap_grad = float(self.cfg.t2_max_grad_ratio) > 0.0

        # Guard every flat gradient buffer slice against in-flight async NCCL all_reduce!
        # FastFlatGrad places K+context in k_flat.flat[:k_only_end] (reduced by start_async_k_only)
        # and ZMap in k_flat.flat[k_only_end:] (never reduced until k_flat() wait).
        k_async_work = getattr(k_flat, "_async_work", None) if k_flat is not None else None
        k_async_mode = getattr(k_flat, "_async_mode", None) if k_flat is not None else None
        k_only_end = int(getattr(k_flat, "k_only_end", k_flat.flat.numel())) if k_flat is not None else 0
        c_async_work = getattr(c_flat, "_async_work", None) if c_flat is not None else None

        k_only_safe = (k_flat is not None) and (k_async_work is None) and (k_only_end > 0)
        z_only_safe = (
            (k_flat is not None)
            and (k_only_end < int(k_flat.flat.numel()))
            and ((k_async_work is None) or (k_async_mode != "full"))
        )
        c_safe = (c_flat is not None) and (c_async_work is None) and (int(c_flat.flat.numel()) > 0)

        active_k = self.needs_k_grad_on_step(step)
        active_c = self.needs_c_grad_on_step(step)
        active_z = (do_t1 and (not bool(self.cfg.t1_detach_z))) or (
            do_periodic
            and (
                (self.cfg.has_mode("interior_born_cone") and self.cfg.t2_grad_scope != "c_rate_only")
                or (self.cfg.has_mode("az_n3") and self.cfg.t4_grad_scope == "joint_zck")
                or (self.cfg.has_mode("twin_stencil") and self.cfg.t3_grad_scope != "k_only")
            )
        )

        # Only clone slices that are either audited on this step OR can actually receive theory gradients!
        snap_k = k_only_safe and (want_audit or (cap_grad and active_k))
        snap_z = z_only_safe and (want_audit or (cap_grad and active_z))
        snap_c = c_safe and (want_audit or (cap_grad and active_c))

        pre_k_only = k_flat.flat[:k_only_end].detach().clone() if snap_k else None
        pre_z_only = k_flat.flat[k_only_end:].detach().clone() if snap_z else None
        pre_c = c_flat.flat.detach().clone() if snap_c else None

        # 1. T1: Zero-sampling differentiable rate-head structural prior (rank-diverse probes under DDP!)
        want_t1_stats = bool(want_stats)
        if do_t1:
            assert self.t1 is not None
            ht_t1 = float(self.cfg.t1_every)
            loss_t1, m_t1 = self.t1.compute_loss(
                c_model, zmap, step=step + int(rank) * 7919, want_stats=want_t1_stats
            )
            if loss_t1.requires_grad:
                c_guarded = (pre_c is not None) and cap_grad
                z_guarded = (not active_z) or ((pre_z_only is not None) and cap_grad)
                if want_t1_stats:
                    t1_fin = math.isfinite(float(m_t1.get("t1_total", float("nan"))))
                elif c_guarded and z_guarded:
                    t1_fin = True
                else:
                    t1_fin = bool(torch.isfinite(loss_t1).item())
                if t1_fin:
                    scaled_t1 = (w_scale * float(self.cfg.t1_weight) * ht_t1 / float(max(world_size, 1))) * loss_t1
                    scaled_t1.backward()
            if want_t1_stats:
                total_loss_val += float(self.cfg.t1_weight) * float(m_t1.get("t1_total", 0.0))
                metrics.update(m_t1)

        # 2. Periodic T2 / T4 (chunked auxiliary EMA continuous-z' pool) & T3 (4-point twin stencil)
        if do_periodic:
            ht_per = float(self.cfg.every)
            if do_t24 and self.pool_cache is not None:
                val_t24, m_t24 = self._run_t2_t4(
                    step,
                    network=network,
                    ema=ema,
                    k_trainer=k_trainer,
                    ucat=ucat,
                    device=device,
                    backward_scale=w_scale * ht_per / float(max(world_size, 1)),
                    rank=rank,
                )
                total_loss_val += val_t24
                metrics.update(m_t24)

            if do_t3 and self.t3 is not None and last_batch is not None:
                ch_b, rows_cpu_b, phys_cpu_b = last_batch
                loss_t3, m_t3 = self.t3.compute_loss_on_batch(
                    ch_b,
                    rows_cpu_b,
                    phys_cpu_b,
                    c_model=c_model,
                    k_model=k_model,
                    context=context,
                    zmap=zmap,
                    k_trainer=k_trainer,
                    ucat=ucat,
                    device=device,
                    step=step + rank * 7919,
                )
                if torch.isfinite(loss_t3) and loss_t3.requires_grad:
                    scaled_t3 = (w_scale * float(self.cfg.t3_weight) * ht_per / float(max(world_size, 1))) * loss_t3
                    scaled_t3.backward()
                total_loss_val += float(self.cfg.t3_weight) * float(m_t3.get("t3_loss", 0.0))
                metrics.update(m_t3)

        # Optional protective gradient-norm cap (keeps ||grad_theory|| <= max_ratio * ||grad_nll||!)
        # Strictly touches ONLY slices not owned by an in-flight async NCCL all_reduce, with ZERO host syncs
        # when want_audit=False!
        with torch.no_grad():
            audit_keys: list[str] = []
            audit_vals: list[torch.Tensor] = []
            max_r = float(self.cfg.t2_max_grad_ratio)
            if pre_k_only is not None and k_flat is not None:
                rk_t = self._apply_grad_ratio_cap_and_audit(
                    k_flat.flat[:k_only_end], pre_k_only, cap_grad=cap_grad, max_ratio=max_r, want_audit=want_audit
                )
                if rk_t is not None:
                    audit_keys.append("grad_ratio_k")
                    audit_vals.append(rk_t)

            if pre_z_only is not None and k_flat is not None:
                rz_t = self._apply_grad_ratio_cap_and_audit(
                    k_flat.flat[k_only_end:], pre_z_only, cap_grad=cap_grad, max_ratio=max_r, want_audit=want_audit
                )
                if rz_t is not None:
                    audit_keys.append("grad_ratio_z")
                    audit_vals.append(rz_t)

            if pre_c is not None and c_flat is not None:
                rc_t = self._apply_grad_ratio_cap_and_audit(
                    c_flat.flat, pre_c, cap_grad=cap_grad, max_ratio=max_r, want_audit=want_audit
                )
                if rc_t is not None:
                    audit_keys.append("grad_ratio_c")
                    audit_vals.append(rc_t)

            if audit_vals:
                for ak, av in zip(audit_keys, torch.stack(audit_vals).tolist()):
                    metrics[ak] = float(av)

        # Emit 'total' only when active theory penalties reported complete stats (avoids 0.0 dilution when t1_every > 1)
        if (do_t1 or do_periodic) and (not do_t1 or want_t1_stats):
            metrics["total"] = total_loss_val
        return metrics

    @torch.no_grad()
    def evaluate_validation_diagnostics(
        self,
        *,
        network: nn.ModuleDict,
        k_trainer,
        ucat: dict[str, Any],
        device: torch.device,
        step: int,
    ) -> dict[str, float]:
        """Compute EMA validation theory diagnostics (vertex / interior / extrap) for ``val_ema/theory_*``."""
        c_model = network["composition"]
        zmap = network["zmap"]
        out: dict[str, float] = {}

        t1_eval = self.t1 or RateHeadTheoryRegularizer(
            self.cfg, self.registry, self.active_channels, c_model=c_model, device=device
        )
        _, m_t1 = t1_eval.compute_loss(c_model, zmap, step=step + 7777, return_by_region=True)
        out.update(m_t1)

        if self.pool_cache is not None and self.pool_cache.entries:
            _, m_t24 = self._run_t2_t4(
                step,
                network=network,
                ema=None,
                k_trainer=k_trainer,
                ucat=ucat,
                device=device,
                backward_scale=0.0,
            )
            out.update(m_t24)

        return out
