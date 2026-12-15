"""T3 binning-free 4-point Full-Born Twin Stencil regularizer."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from nutmeg.theory import twin_stencil as _twin_stencil

from ..brc import brc_kmag, scalar_context
from ..channels import CHANNELS, cc_lepton_pdg
from ..models.composition_c76 import rows_with_s
from .config import (
    TheoryRegularizerConfig,
    _huber_sq,
    _to_device,
    channel_lepton_mass,
    collect_born_eligible_worlds,
    is_world_born_eligible,
    resolve_channel_has_abs_rate,
    world_born_energy_support,
)
from .t2_positivity import (
    _eval_log_sigma_respecting_abs_rate,
    apply_slot_perm,
    canonical_rule_perm,
    compute_exact_energy_floor_np,
    four_point_born_annihilator_weights,
)


def _boost_z_torch(p: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    g = 1.0 / torch.sqrt((1.0 - beta * beta).clamp_min(1e-12))
    out = p.clone()
    out[..., 0] = g[:, None] * (p[..., 0] - beta[:, None] * p[..., 3])
    out[..., 3] = g[:, None] * (p[..., 3] - beta[:, None] * p[..., 0])
    return out


def _rodrigues_np(axis: np.ndarray, ang: np.ndarray) -> np.ndarray:
    a = axis / np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-15)
    k_mat = np.zeros((len(a), 3, 3), dtype=np.float64)
    k_mat[:, 0, 1], k_mat[:, 0, 2] = -a[:, 2], a[:, 1]
    k_mat[:, 1, 0], k_mat[:, 1, 2] = a[:, 2], -a[:, 0]
    k_mat[:, 2, 0], k_mat[:, 2, 1] = -a[:, 1], a[:, 0]
    s = np.sin(ang)[:, None, None]
    c = np.cos(ang)[:, None, None]
    return np.eye(3, dtype=np.float64)[None] + s * k_mat + (1.0 - c) * (k_mat @ k_mat)


def _make_lab_twin_np(
    e_old: np.ndarray,
    lep: np.ndarray,
    had: np.ndarray,
    e_new: np.ndarray,
    *,
    apply_pi_mirror: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact lab-frame twin rotation (+ optional pi-mirror about q_hat) preserving |q|, omega, Q2, W."""
    l2, h2, v = _twin_stencil.rotate_event_to_energy(e_old, lep, had, e_new)
    if apply_pi_mirror:
        h2 = _twin_stencil.mirror_event_about_q(e_new, l2, h2)
    return np.asarray(l2, dtype=np.float64), np.asarray(h2, dtype=np.float64), np.asarray(v, dtype=bool)

    e_old = np.asarray(e_old, dtype=np.float64)
    e_new = np.asarray(e_new, dtype=np.float64)
    n = len(e_old)
    k_old = np.zeros((n, 4), dtype=np.float64)
    k_old[:, 0] = e_old
    k_old[:, 3] = e_old
    q = k_old - lep
    qm = np.linalg.norm(q[:, 1:], axis=1)
    w = q[:, 0]
    q2 = qm * qm - w * w
    m2 = np.maximum(lep[:, 0] ** 2 - np.sum(lep[:, 1:] ** 2, axis=1), 0.0)

    cos_new = np.divide(w + 0.5 * (q2 + m2) / np.maximum(e_new, 1e-12), qm, out=np.full(n, 2.0), where=qm > 1e-9)
    qh = np.divide(q[:, 1:], qm[:, None], out=np.tile([0.0, 0.0, 1.0], (n, 1)), where=(qm > 1e-9)[:, None])
    cos_old = np.clip(qh[:, 2], -1.0, 1.0)
    axis = np.cross(np.tile([0.0, 0.0, 1.0], (n, 1)), qh)
    an = np.linalg.norm(axis, axis=1)
    valid = (cos_new <= 1.0 - 1e-12) & (cos_new >= -1.0 + 1e-12) & (an > 1e-10) & (e_new > w) & (qm > 1e-9)
    ang = np.arccos(np.clip(cos_new, -1.0, 1.0)) - np.arccos(cos_old)
    axis_safe = np.where(an[:, None] > 1e-10, axis, np.tile([1.0, 0.0, 0.0], (n, 1)))
    rot = _rodrigues_np(axis_safe, np.where(valid, ang, 0.0))

    had_rot = had.copy()
    had_rot[..., 1:] = np.einsum("nij,nmj->nmi", rot, had[..., 1:])
    q2_vec = np.einsum("nij,nj->ni", rot, q[:, 1:])

    if apply_pi_mirror:
        rot_pi = _rodrigues_np(q2_vec, np.full(n, math.pi, dtype=np.float64))
        had_rot[..., 1:] = np.einsum("nij,nmj->nmi", rot_pi, had_rot[..., 1:])

    lep2 = np.empty_like(lep)
    lep2[:, 0] = e_new - w
    lep2[:, 1:] = -q2_vec
    lep2[:, 3] += e_new
    lep2 = np.where(valid[:, None], lep2, lep)
    had_rot = np.where(valid[:, None, None], had_rot, had)
    return lep2, had_rot, valid


def compute_twin_stencil_loss_from_log_sigma(
    log_sigma_plus: torch.Tensor,
    log_sigma_minus: torch.Tensor | None,
    energies: torch.Tensor,
    *,
    density_measure: str = "d_q_omega",
    huber_delta: float = 0.5,
    tail_quantile: float = 0.85,
    extrap_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Scale-invariant normalized 4-point Full-Born Twin Stencil loss with Huber + quantile tail-gating.

    When ``density_measure == "lips"``, subtracts ``log(E_m)`` internally to apply the exact
    ``d^3 p_l / E_l = (|q|/E) d|q| d omega d phi`` Jacobian. When ``density_measure == "d_q_omega"``,
    assumes ``log_sigma_plus`` (and optional ``log_sigma_minus``) already include ``-log(E_m)``.
    Exact Full-Born cross sections ``0.5 * (sigma_+ + sigma_-) in span{1, 1/E, 1/E^2}`` yield
    identically ``0.0`` loss to machine precision.

    When ``extrap_mask`` (bool ``[N]``) is supplied, quantile tail-gating is applied independently
    on the vertex (``~extrap_mask``) and extrapolated (``extrap_mask``) subgroups so large out-of-hull
    residuals are never dropped by smaller in-hull vertex residuals, and separate
    ``t3_vertex_rms_res`` / ``t3_extrap_rms_res`` metrics are logged. When ``extrap_mask is None``,
    execution is bitwise identical to vertex-only T3.
    """
    dev = log_sigma_plus.device
    e_t = energies.to(dev).double()

    def _eval_single_group(
        lp_g: torch.Tensor, lm_g: torch.Tensor | None, e_g: torch.Tensor
    ) -> tuple[torch.Tensor, float, int, int]:
        n_g = int(lp_g.shape[0])
        if n_g == 0:
            return torch.zeros((), dtype=torch.float64, device=dev), 0.0, 0, 0
        w_ann = _twin_stencil.four_point_born_weights(e_g)
        loss_g, st = _twin_stencil.twin_stencil_penalty(
            lp_g.double(),
            w_ann,
            mirror_sigma_stencil=(lm_g.double() if lm_g is not None else None),
            E_stencil=e_g,
            density_measure=density_measure,
            is_log=True,
            huber_delta=float(huber_delta),
            trim_quantile=float(tail_quantile),
        )
        rms_g = float(st.get("rms_rel_resid", st.get("rms_residual", 0.0)))
        kept_g = int(st.get("n_kept", n_g))
        return loss_g.double(), rms_g, kept_g, n_g

        lp = lp_g.double()
        lm = lm_g.double() if lm_g is not None else None
        if density_measure == "lips":
            log_e = torch.log(e_g.clamp_min(1e-9))
            lp = lp - log_e
            if lm is not None:
                lm = lm - log_e
        elif density_measure != "d_q_omega":
            raise ValueError(f"Unsupported density_measure={density_measure!r}")

        log_bar = (torch.logaddexp(lp, lm) - math.log(2.0)) if lm is not None else lp

        w_ann = four_point_born_annihilator_weights(e_g)
        l_max = log_bar.amax(dim=-1, keepdim=True).detach()
        s_rel = torch.exp((log_bar - l_max).clamp(-60.0, 20.0))
        s_mean = s_rel.mean(dim=-1).clamp_min(1e-12)
        residual = (w_ann * s_rel).sum(dim=-1) / s_mean

        per_row_loss = _huber_sq(residual, float(huber_delta))
        q = float(tail_quantile)
        if q < 1.0 and n_g >= 4:
            thr = torch.quantile(residual.detach().abs(), q)
            keep = residual.detach().abs() <= thr + 1e-12
            if not bool(keep.any()):
                keep = torch.ones_like(keep)
        else:
            keep = torch.ones(n_g, dtype=torch.bool, device=dev)

        loss_g = per_row_loss[keep].mean()
        rms_g = float(residual[keep].detach().square().mean().sqrt().item())
        return loss_g, rms_g, int(keep.sum().item()), n_g

    if extrap_mask is None:
        loss, rms_res, n_kept, n_tot = _eval_single_group(log_sigma_plus, log_sigma_minus, e_t)
        return loss, dict(
            t3_loss=float(loss.detach().item()),
            t3_rms_res=rms_res,
            t3_vertex_rms_res=rms_res,
            t3_n_kept=n_kept,
            t3_n_total=n_tot,
        )

    em = extrap_mask.to(device=dev, dtype=torch.bool)
    v_idx = (~em).nonzero().flatten()
    e_idx = em.nonzero().flatten()
    n_tot = int(log_sigma_plus.shape[0])

    parts_loss: list[torch.Tensor] = []
    parts_w: list[int] = []
    parts_rms2: list[float] = []
    out_m: dict[str, float] = dict(t3_n_total=n_tot)

    if int(v_idx.numel()) > 0:
        lv, rv, kv, _ = _eval_single_group(
            log_sigma_plus[v_idx],
            (log_sigma_minus[v_idx] if log_sigma_minus is not None else None),
            e_t[v_idx],
        )
        if kv > 0:
            parts_loss.append(lv * float(kv))
            parts_w.append(kv)
            parts_rms2.append(float(kv) * rv * rv)
            out_m["t3_vertex_rms_res"] = rv

    n_ext_kept = 0
    if int(e_idx.numel()) > 0:
        le, re, ke, _ = _eval_single_group(
            log_sigma_plus[e_idx],
            (log_sigma_minus[e_idx] if log_sigma_minus is not None else None),
            e_t[e_idx],
        )
        n_ext_kept = ke
        if ke > 0:
            parts_loss.append(le * float(ke))
            parts_w.append(ke)
            parts_rms2.append(float(ke) * re * re)
            out_m["t3_extrap_rms_res"] = re

    tot_kept = int(sum(parts_w))
    if tot_kept == 0:
        zero = torch.zeros((), dtype=torch.float64, device=dev)
        out_m.update(t3_loss=0.0, t3_rms_res=0.0, t3_n_kept=0, t3_n_extrap_kept=0)
        return zero, out_m

    loss = torch.stack(parts_loss).sum() / float(tot_kept)
    rms_all = math.sqrt(sum(parts_rms2) / float(tot_kept))
    out_m.update(
        t3_loss=float(loss.detach().item()),
        t3_rms_res=rms_all,
        t3_n_kept=tot_kept,
        t3_n_extrap_kept=n_ext_kept,
    )
    return loss, out_m


class TwinStencilRegularizer:
    """T3: Binning-free 4-point Full-Born Twin Stencil operating directly on live training mini-batches."""

    def __init__(
        self,
        cfg: TheoryRegularizerConfig,
        registry: Mapping[str, Any],
        active_channels: Sequence[str] | None = None,
        c_model: nn.Module | None = None,
    ):
        self.cfg = cfg
        self.registry = registry
        chs = list(active_channels) if active_channels is not None else list(CHANNELS.keys())
        self.ch_has_abs_rate = resolve_channel_has_abs_rate(registry, chs, c_model=c_model)
        worlds = list(registry.get("worlds", []))
        ok_list, lo_list, hi_list = [], [], []
        ch_by_gen: dict[str, dict[tuple[str, str, str], tuple[int, int]]] = {}
        ch_order: dict[str, list[tuple[str, str, str]]] = {}
        for wi, w in enumerate(worlds):
            w_ch = str(w.get("channel", ""))
            ch_abs = bool(self.ch_has_abs_rate.get(w_ch, any(self.ch_has_abs_rate.values())))
            elig = is_world_born_eligible(w, has_abs_rate=ch_abs)
            ok_list.append(elig)
            lo_w, hi_w = world_born_energy_support(
                w, default_e_lo=cfg.e_lo, default_e_hi=cfg.e_hi, has_abs_rate=ch_abs
            )
            lo_list.append(lo_w)
            hi_list.append(hi_w)
            if elig and w_ch:
                st = w.get("s_term") or {}
                mode = str(st.get("mode", w.get("s_mode", "off")))
                prio = 0 if mode in ("stock", "weighted") else 1
                gkey = (str(w.get("name", "")), str(w.get("release", "")), str(w.get("tune", "")))
                d_ch = ch_by_gen.setdefault(w_ch, {})
                o_ch = ch_order.setdefault(w_ch, [])
                if gkey not in d_ch:
                    d_ch[gkey] = (prio, int(wi))
                    o_ch.append(gkey)
                elif prio < d_ch[gkey][0]:
                    d_ch[gkey] = (prio, int(wi))
        self.world_born_ok = torch.tensor(ok_list, dtype=torch.bool)
        self.world_e_lo = np.asarray(lo_list, dtype=np.float64)
        self.world_e_hi = np.asarray(hi_list, dtype=np.float64)
        self.channel_born_worlds: dict[str, list[int]] = {
            w_ch: [ch_by_gen[w_ch][gk][1] for gk in ch_order[w_ch]] for w_ch in ch_order
        }
        self.global_born_worlds: list[int] = collect_born_eligible_worlds(
            registry, has_abs_rate=any(self.ch_has_abs_rate.values())
        )

    def compute_loss_on_batch(
        self,
        channel: str,
        rows_cpu: Mapping[str, torch.Tensor],
        phys_cpu: Mapping[str, torch.Tensor],
        *,
        c_model,
        k_model,
        context,
        zmap,
        k_trainer,
        ucat: dict[str, Any],
        device: torch.device,
        step: int,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        # rows_with_s, brc_kmag, scalar_context imported cleanly at module level

        from ..kinematics import (
            k_compile_policy,
            k_geometry_multichan,
            pack_k_encoded,
            set_lepton_chart,
        )

        zero = torch.zeros((), dtype=torch.float64, device=device)
        empty_metrics = dict(t3_loss=0.0, t3_rms_res=0.0, t3_n_kept=0, t3_n_total=0)

        # Prefer unstripped consistent-slot raw shard rows_cpu (sent via trainer t3_raw IPC when T3 is enabled).
        src_rows = rows_cpu if ("p" in rows_cpu and "slot_mask" in rows_cpu) else phys_cpu
        if "p" not in src_rows or "slot_mask" not in src_rows or "initial_p4" not in rows_cpu:
            return zero, empty_metrics

        proj, _ = CHANNELS[channel]
        cc_pdg = cc_lepton_pdg(proj)
        if cc_pdg is None:
            return zero, empty_metrics

        pdg_tbl = ucat["pdg"].long().cpu()
        cls_all = src_rows["classes"].long().cpu()
        sm_all = src_rows["slot_mask"].bool().cpu()
        pdg_all = pdg_tbl[cls_all.clamp(0, len(pdg_tbl) - 1)]
        is_cc_lep = (pdg_all == int(cc_pdg)) & sm_all
        has_cc = is_cc_lep.any(dim=1)
        g61_is_128 = False
        if "g61_top" in phys_cpu:
            g61 = phys_cpu["g61_top"]
            g61_is_128 = g61.ndim == 3 and int(g61.shape[-1]) == 2
            ungrouped = (g61 == 0).reshape(int(g61.shape[0]), -1).all(dim=1)
        elif "g61_top" in rows_cpu:
            g61 = rows_cpu["g61_top"]
            g61_is_128 = g61.ndim == 3 and int(g61.shape[-1]) == 2
            ungrouped = (g61 == 0).reshape(int(g61.shape[0]), -1).all(dim=1)
        else:
            ungrouped = torch.ones_like(has_cc)
        if "zp_world" in rows_cpu and int(self.world_born_ok.numel()) > 0:
            zw_all = rows_cpu["zp_world"].long().cpu()
            in_rng = (zw_all >= 0) & (zw_all < int(self.world_born_ok.numel()))
            born_ok = torch.where(
                in_rng,
                self.world_born_ok[zw_all.clamp(0, int(self.world_born_ok.numel()) - 1)],
                torch.zeros_like(in_rng),
            )
        else:
            born_ok = torch.ones_like(has_cc)
        cand = (has_cc & ungrouped & born_ok).nonzero().flatten()
        if len(cand) == 0:
            return zero, empty_metrics

        rng = np.random.default_rng(int(self.cfg.seed) + 31337 * int(step))
        n_pick = min(int(self.cfg.t3_n_rows), int(len(cand)))
        sel_idx = cand[torch.as_tensor(rng.choice(int(len(cand)), size=n_pick, replace=False), dtype=torch.long)]

        b_full = int(rows_cpu["W"].shape[0])
        par_rows = {
            kk: vv[sel_idx].clone()
            for kk, vv in rows_cpu.items()
            if (not kk.startswith("c65_")) and torch.is_tensor(vv) and vv.ndim and int(vv.shape[0]) == b_full
        }
        if src_rows is not rows_cpu:
            for kk, vv in phys_cpu.items():
                if kk not in par_rows and torch.is_tensor(vv) and vv.ndim and int(vv.shape[0]) == b_full:
                    par_rows[kk] = vv[sel_idx].clone()

        p_cm = par_rows["p"].double()
        ip4 = par_rows["initial_p4"].double()
        e_par = ip4[:, 0, 0]
        m_tgt = ip4[:, 1, 0]
        if "P" in par_rows and "basis" in par_rows:
            try:
                from ..brc import to_lab

                lab = to_lab(p_cm, par_rows["P"].double(), par_rows["basis"].double())
            except Exception:
                lab = _boost_z_torch(p_cm, -e_par / (e_par + m_tgt))
        else:
            lab = _boost_z_torch(p_cm, -e_par / (e_par + m_tgt))
        mask = par_rows["slot_mask"].bool()
        lep_mask = (pdg_tbl[par_rows["classes"].long().clamp(0, len(pdg_tbl) - 1)] == int(cc_pdg)) & mask
        lep_slot = lep_mask.long().argmax(dim=1)
        par_rows["lep_slot"] = lep_slot
        ar = torch.arange(n_pick)
        lep_lab = lab[ar, lep_slot].numpy()
        had_mask = mask.clone()
        had_mask[ar, lep_slot] = False
        had_lab = torch.where(had_mask[..., None], lab, torch.zeros_like(lab)).numpy()

        k_old = np.zeros((n_pick, 4), dtype=np.float64)
        k_old[:, 0] = e_par.numpy()
        k_old[:, 3] = e_par.numpy()
        q4 = k_old - lep_lab
        qm = np.linalg.norm(q4[:, 1:], axis=1)
        w_tr = q4[:, 0]
        e_floor = compute_exact_energy_floor_np(qm, w_tr, channel_lepton_mass(channel), self.cfg.e_lo)
        if "zp_world" in par_rows and len(self.world_e_lo) > 0:
            zw_sel = par_rows["zp_world"].long().cpu().numpy().clip(0, len(self.world_e_lo) - 1)
            row_e_lo = self.world_e_lo[zw_sel]
            row_e_hi = self.world_e_hi[zw_sel]
        else:
            row_e_lo = np.full(n_pick, float(self.cfg.e_lo), dtype=np.float64)
            row_e_hi = np.full(n_pick, float(self.cfg.e_hi), dtype=np.float64)
        e_min_row = np.maximum(row_e_lo + 1e-3, 1.06 * e_floor)
        e_max_row = row_e_hi - 1e-3
        z_beam_ok = (ip4[:, 0, 1:3].abs().amax(dim=1) <= 1e-6).numpy()
        span_ok = np.isfinite(e_min_row) & (e_max_row > e_min_row * 1.35) & z_beam_ok
        keep_np = np.flatnonzero(span_ok)
        if keep_np.size < 4:
            return zero, empty_metrics

        keep_t = torch.as_tensor(keep_np, dtype=torch.long)
        par_rows = {kk: vv[keep_t] for kk, vv in par_rows.items() if torch.is_tensor(vv)}
        e_par_k = e_par[keep_t].numpy()
        m_tgt_k = m_tgt[keep_t]
        lep_k = lep_lab[keep_np]
        had_k = had_lab[keep_np]
        mask_k = par_rows["slot_mask"].bool()
        lep_slot_k = par_rows["lep_slot"].long()
        n_k = int(keep_np.size)

        lo_log = np.log(e_min_row[keep_np])
        hi_log = np.log(e_max_row[keep_np])

        # Optional zero-cost out-of-hull T3-Extrap: substitute detached extrapolated z'
        # between same-channel Born-eligible vertices on t3_extrap_frac of rows!
        # Strictly bypassed when t3_extrap_frac == 0.0 -> bitwise identical to stock T3.
        extrap_mask_k: torch.Tensor | None = None
        if float(self.cfg.t3_extrap_frac) > 0.0:
            ch_pool = self.channel_born_worlds.get(channel, [])
            z_pool = ch_pool if len(ch_pool) >= 2 else self.global_born_worlds
            if len(z_pool) >= 2:
                rng_ext = np.random.default_rng(int(self.cfg.seed) + 91813 * int(step))
                frac = float(self.cfg.t3_extrap_frac)
                if frac >= 1.0:
                    n_ext = n_k
                elif n_k >= 2:
                    n_ext = min(n_k - 1, max(1, int(round(frac * n_k))))
                else:
                    n_ext = 1
                ext_rows_np = np.sort(rng_ext.choice(n_k, size=n_ext, replace=False))
                pool_set = set(z_pool)
                zw_orig = (
                    par_rows["zp_world"].long().cpu().numpy()
                    if "zp_world" in par_rows
                    else np.full(n_k, z_pool[0], dtype=np.int64)
                )
                wa_list, wb_list, al_list = [], [], []
                for ri in ext_rows_np:
                    own_w = int(zw_orig[ri])
                    wa = own_w if own_w in pool_set else int(z_pool[int(rng_ext.integers(0, len(z_pool)))])
                    others = [w_j for w_j in z_pool if w_j != wa]
                    wb = int(others[int(rng_ext.integers(0, len(others)))])
                    if float(rng_ext.random()) < 0.5:
                        wa, wb = wb, wa
                    alpha = float(rng_ext.uniform(float(self.cfg.t3_extrap_lo), float(self.cfg.t3_extrap_hi)))
                    wa_list.append(wa)
                    wb_list.append(wb)
                    al_list.append(alpha)
                    # Tighten energy bounds to intersection of parent worlds' Born support if valid
                    if len(self.world_e_lo) > max(wa, wb):
                        lo_pair = math.log(
                            max(float(self.world_e_lo[wa]), float(self.world_e_lo[wb]), float(self.cfg.e_lo)) + 1e-3
                        )
                        hi_pair = math.log(
                            min(float(self.world_e_hi[wa]), float(self.world_e_hi[wb]), float(self.cfg.e_hi)) - 1e-3
                        )
                        lo_cand = max(float(lo_log[ri]), lo_pair)
                        hi_cand = min(float(hi_log[ri]), hi_pair)
                        if hi_cand > lo_cand + math.log(1.35):
                            lo_log[ri] = lo_cand
                            hi_log[ri] = hi_cand

                with torch.no_grad():
                    wa_t = torch.as_tensor(wa_list, dtype=torch.long, device=device)
                    wb_t = torch.as_tensor(wb_list, dtype=torch.long, device=device)
                    za = zmap.label_z(wa_t).detach()
                    zb = zmap.label_z(wb_t).detach()
                    al_t = torch.as_tensor(al_list, dtype=za.dtype, device=device)[:, None]
                    z_ext = ((1.0 - al_t) * za + al_t * zb).detach().cpu()

                ext_t = torch.as_tensor(ext_rows_np, dtype=torch.long)
                zw_new = (
                    par_rows["zp_world"].clone()
                    if "zp_world" in par_rows
                    else torch.full((n_k,), z_pool[0], dtype=torch.long)
                )
                zw_new[ext_t] = -1
                par_rows["zp_world"] = zw_new

                ndial = int(getattr(zmap, "ndial", 0))
                if "zp_dial" in par_rows and par_rows["zp_dial"] is not None:
                    zd_new = par_rows["zp_dial"].clone()
                    zd_new[ext_t] = 0.0
                    par_rows["zp_dial"] = zd_new
                else:
                    par_rows["zp_dial"] = torch.zeros((n_k, 1, ndial), dtype=torch.float32)

                zdim = int(z_ext.shape[-1])
                if "zp_free" in par_rows and par_rows["zp_free"] is not None:
                    zf_new = par_rows["zp_free"].clone().to(dtype=z_ext.dtype)
                else:
                    zf_new = torch.zeros((n_k, 1, zdim), dtype=z_ext.dtype)
                zf_new[ext_t, 0, :] = z_ext
                par_rows["zp_free"] = zf_new

                extrap_mask_k = torch.zeros(n_k, dtype=torch.bool, device=device)
                extrap_mask_k[ext_t.to(device)] = True

        c_log = np.clip(np.log(e_par_k), lo_log + 0.15, hi_log - 0.15)
        half_w = np.minimum(float(self.cfg.t3_log_e_span), 0.5 * (hi_log - lo_log))
        c_log = np.clip(c_log, lo_log + half_w, hi_log - half_w)
        offsets = np.linspace(-1.0, 1.0, 4, dtype=np.float64)[None, :]
        e_grid_np = np.exp(c_log[:, None] + half_w[:, None] * offsets).astype(np.float32).astype(np.float64)

        include_k_grad = self.cfg.t3_grad_scope in ("joint_zck", "k_only")
        include_c_grad = self.cfg.t3_grad_scope in ("joint_zck", "c_z_rate")
        use_rh = bool(self.ch_has_abs_rate.get(channel, False))
        tbl = c_model.reactions[channel]

        def _score_twins_for_branch(apply_mirror: bool) -> tuple[torch.Tensor, torch.Tensor]:
            log_sigs_m: list[torch.Tensor] = []
            ok_m: list[torch.Tensor] = []
            for m_i in range(4):
                en_np = e_grid_np[:, m_i]
                l2, h2, v_kin = _make_lab_twin_np(e_par_k, lep_k, had_k, en_np, apply_pi_mirror=apply_mirror)
                lab2 = torch.from_numpy(h2)
                lab2[torch.arange(n_k), lep_slot_k] = torch.from_numpy(l2)
                lab2 = torch.where(mask_k[..., None], lab2, torch.zeros_like(lab2))
                en_t = torch.from_numpy(en_np)
                p2_cm = _boost_z_torch(lab2, en_t / (en_t + m_tgt_k))
                p2_cm = torch.where(mask_k[..., None], p2_cm, torch.zeros_like(p2_cm))

                r_tw = dict(par_rows)
                r_tw["p"] = p2_cm.to(par_rows["p"].dtype)
                if "basis" in r_tw:
                    r_tw["basis"] = (
                        torch.eye(3, dtype=par_rows["basis"].dtype).unsqueeze(0).expand(n_k, 3, 3).clone()
                    )
                s_new = m_tgt_k * m_tgt_k + 2.0 * m_tgt_k * en_t
                r_tw = rows_with_s(r_tw, s_new, brc_kmag, scalar_context)
                perm = canonical_rule_perm(r_tw)
                r_tw = apply_slot_perm(r_tw, perm)
                r_tw["zp_sfac"] = torch.zeros(n_k, dtype=torch.float64)

                # Selected T3 events are strictly ungrouped (g61_top == 0), so pass explicit zero-group
                # parsed_proxy to bypass c65_* sidecar lookups after slot permutation.
                proxy_cpu = ucat["proxy_class"].long().cpu()
                parsed_proxy = {kk: vv for kk, vv in r_tw.items() if not kk.startswith("c65_")}
                parsed_proxy["classes"] = proxy_cpu[r_tw["classes"].long()].to(r_tw["classes"].dtype)
                if g61_is_128:
                    parsed_proxy["g61_top"] = torch.zeros((n_k, 1, 2), dtype=torch.int64)
                    parsed_proxy["g61_sub"] = torch.zeros((n_k, 1, 1, 2), dtype=torch.int64)
                else:
                    parsed_proxy["g61_top"] = torch.zeros_like(r_tw["classes"], dtype=torch.int64)
                    parsed_proxy["g61_sub"] = torch.zeros_like(r_tw["classes"], dtype=torch.int64)
                phys_tw, geo_tw = k_geometry_multichan(
                    k_trainer, ucat, channel, r_tw, 0, parsed_proxy=parsed_proxy
                )
                rows_d = _to_device(r_tw, device)
                phys_d = _to_device(phys_tw, device)
                geo_d = _to_device(geo_tw, device)
                set_lepton_chart(ucat, channel, device)

                with k_compile_policy(k_model, eager=True):
                    if include_k_grad:
                        enc = pack_k_encoded(context(channel, tbl, phys_d), rows_d, zmap)
                        _, k_out = k_model.nll(enc, geo_d, aux=0.0)
                        knll = (k_out["nll59"] if "nll59" in k_out else -k_out["lp_split"].sum(1)).double()
                    else:
                        with torch.no_grad():
                            enc = pack_k_encoded(context(channel, tbl, phys_d), rows_d, zmap)
                            _, k_out = k_model.nll(enc, geo_d, aux=0.0)
                            knll = (k_out["nll59"] if "nll59" in k_out else -k_out["lp_split"].sum(1)).double()

                def _call_fast_score(ch_name, r_in):
                    try:
                        return c_model.fast_score_channel(ch_name, r_in, node_worlds=None, want_mds_cache=False, eager=True)
                    except TypeError:
                        return c_model.fast_score_channel(ch_name, r_in, node_worlds=None, want_mds_cache=False)

                if include_c_grad:
                    cnll, c_info = _call_fast_score(channel, rows_d)
                    lsig_tot, _ = _eval_log_sigma_respecting_abs_rate(
                        c_model, channel, en_t.to(device), rows_d, use_rate_head=use_rh
                    )
                else:
                    with torch.no_grad():
                        cnll, c_info = _call_fast_score(channel, rows_d)
                        lsig_tot, _ = _eval_log_sigma_respecting_abs_rate(
                            c_model, channel, en_t.to(device), rows_d, use_rate_head=use_rh
                        )

                # EXACT LIPS -> (|q|, omega, phi) Jacobian: -log(E_m)!
                log_sig = lsig_tot.double() - cnll.double() - knll - torch.log(en_t.to(device).double())
                ok_step = (
                    torch.from_numpy(v_kin).to(device)
                    & geo_d["row_ok"].bool()
                    & torch.isfinite(log_sig)
                    & ~c_info["masked_truth"]
                )
                log_sigs_m.append(torch.where(ok_step, log_sig, torch.zeros_like(log_sig)))
                ok_m.append(ok_step)

            return torch.stack(log_sigs_m, dim=1), torch.stack(ok_m, dim=1).all(dim=1)

        lp_plus, ok_plus = _score_twins_for_branch(apply_mirror=False)
        if self.cfg.t3_use_mirror:
            lp_minus, ok_minus = _score_twins_for_branch(apply_mirror=True)
            ok_all = ok_plus & ok_minus
        else:
            lp_minus = None
            ok_all = ok_plus

        valid_idx = ok_all.nonzero().flatten()
        if int(valid_idx.numel()) < 4:
            return zero, empty_metrics

        e_grid_t = torch.from_numpy(e_grid_np).to(device)[valid_idx]
        em_valid = extrap_mask_k[valid_idx] if extrap_mask_k is not None else None
        return compute_twin_stencil_loss_from_log_sigma(
            lp_plus[valid_idx],
            lp_minus[valid_idx] if lp_minus is not None else None,
            e_grid_t,
            huber_delta=float(self.cfg.t3_huber_delta),
            tail_quantile=float(self.cfg.t3_tail_quantile),
            extrap_mask=em_valid,
        )


# ---------------------------------------------------------------------------
# Unified Training Manager (strictly opt-in hook for m2_multichan/trainer.py)
# ---------------------------------------------------------------------------
