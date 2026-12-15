"""RateHeadM2 optimizer loop, Ar40 diagnostics, and bitwise non-rate preservation checks."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from .composition import RateHeadM2, _huber_mse


def fit_rate_head_on_cache(
    rate_head: RateHeadM2,
    cached_items: list[dict[str, Any]],
    interp_batches: list[dict[str, Any]],
    z_smooth_cache: dict[str, Any] | None = None,
    *,
    huber_delta: float = 1.0,
    smooth_weight: float = 1e-3,
    shape_l2_grid: float = 1e-4,
    integral_shape_l2: float = 0.25,
    interp_weight: float = 5e-3,
    unlab_prior_weight: float = 0.20,
    z_lip_weight: float = 0.20,
    weight_decay: float = 5e-5,
    steps: int = 800,
    lr_max: float = 4e-3,
    lr_min: float = 1e-4,
    lbfgs_steps: int = 200,
    tag_name: str = "ema",
) -> dict[str, Any]:
    """Fit frozen-base RateHeadM2 (33,541 params) on precomputed 18-channel targets (vectorized)."""
    for p in rate_head.parameters():
        p.requires_grad_(True)
    rate_head.reset_zero_offset_init()
    rate_head.train()

    # Stack all anchor h1s into one batch [N_sup, d] for fast single-matmul evaluation per step!
    h1_all = torch.cat([it["h1"] for it in cached_items], dim=0)
    dev = h1_all.device
    n_sup = len(cached_items)

    # Initialize unpenalized bias[0] to mean target log-integral so W0/W2 only model deviations (prevents ||h1|| blowup!)
    with torch.no_grad():
        mean_lrt_vals = []
        for it in cached_items:
            if it["kind"] in ("grid", "grid_cc"):
                mean_lrt_vals.append(float((it["target_log_sigma_tot"] - it["base_log_2mt_ps"]).mean().item()))
            else:
                mean_lrt_vals.append(float(it["log_rate_total"].item()))
        init_bias0 = float(np.mean(mean_lrt_vals)) if mean_lrt_vals else 0.0
        rate_head.net[2].bias[0] = init_bias0

    # Vectorize all grid/grid_cc knots into flat GPU tensors (zero Python loop per step!)
    grid_indices = [idx for idx, it in enumerate(cached_items) if it["kind"] in ("grid", "grid_cc")]
    int_indices = [idx for idx, it in enumerate(cached_items) if it["kind"] == "integral"]

    has_grid = len(grid_indices) > 0
    if has_grid:
        g_wid = torch.cat(
            [torch.full((int(cached_items[i]["e_grid"].numel()),), i, dtype=torch.long, device=dev) for i in grid_indices],
            dim=0,
        )
        g_w = torch.cat([cached_items[i]["weights"] for i in grid_indices], dim=0)
        g_base = torch.cat([cached_items[i]["base_log_2mt_ps"] for i in grid_indices], dim=0)
        g_bperp = torch.cat([cached_items[i]["b_perp"] for i in grid_indices], dim=0)
        g_target = torch.cat([cached_items[i]["target_log_sigma_tot"] for i in grid_indices], dim=0)
        g_idx_t = torch.tensor(grid_indices, dtype=torch.long, device=dev)
    else:
        g_wid = g_w = g_base = g_bperp = g_target = g_idx_t = None

    has_int = len(int_indices) > 0
    if has_int:
        i_idx_t = torch.tensor(int_indices, dtype=torch.long, device=dev)
        i_base = torch.stack([cached_items[i]["base_log_2mt_ps_quad"] for i in int_indices], dim=0)  # [N_i, Q]
        i_bperp = torch.stack([cached_items[i]["b_perp_quad"] for i in int_indices], dim=0)  # [N_i, Q, 4]
        i_log_w = torch.stack([cached_items[i]["log_w_quad"] for i in int_indices], dim=0)  # [N_i, Q]
        i_target = torch.stack([cached_items[i]["log_rate_total"] for i in int_indices], dim=0)  # [N_i]
    else:
        i_idx_t = i_base = i_bperp = i_log_w = i_target = None

    # Concatenate all convex-interpolation triples into one tensor [N_int, d]
    has_interp = len(interp_batches) > 0 and interp_weight > 0.0
    if has_interp:
        h1_ia = torch.cat([b["h1_a"] for b in interp_batches], dim=0)
        h1_ib = torch.cat([b["h1_b"] for b in interp_batches], dim=0)
        h1_im = torch.cat([b["h1_mix"] for b in interp_batches], dim=0)
        alpha_i = torch.cat([b["alpha"] for b in interp_batches], dim=0)
    else:
        h1_ia = h1_ib = h1_im = alpha_i = None

    zsc = z_smooth_cache or {}
    h_unlab, unlab_ch_id, ch_sup_idx_lists = zsc.get("h_unlab"), zsc.get("unlab_ch_id"), zsc.get("ch_sup_idx_lists")
    hl_a, hl_b, dl_sq = zsc.get("hl_a"), zsc.get("hl_b"), zsc.get("dl_sq")
    has_unlab_prior = (
        h_unlab is not None
        and unlab_ch_id is not None
        and ch_sup_idx_lists is not None
        and unlab_prior_weight > 0.0
    )
    has_z_lip = hl_a is not None and hl_b is not None and dl_sq is not None and z_lip_weight > 0.0

    def _compute_loss(*, include_wd: bool = True) -> tuple[torch.Tensor, float, float, float]:
        delta_all, theta_all = rate_head(h1_all)
        log_ref = rate_head.log_i_ref.to(dev)
        d_all = log_ref + delta_all
        smooth_all = rate_head.smoothness_penalty(theta_all)

        data_sum = torch.zeros((), dtype=torch.float64, device=dev)
        reg_sum = (smooth_weight * smooth_all).sum()

        if has_grid and g_wid is not None and g_w is not None and g_base is not None and g_bperp is not None and g_target is not None and g_idx_t is not None:
            pred_g = g_base + d_all[g_wid] + (g_bperp * theta_all[g_wid]).sum(dim=-1)
            res_g = pred_g - g_target
            data_sum = data_sum + (g_w * _huber_mse(res_g, huber_delta)).sum()
            reg_sum = reg_sum + shape_l2_grid * theta_all[g_idx_t].pow(2).sum()

        if has_int and i_idx_t is not None and i_base is not None and i_bperp is not None and i_log_w is not None and i_target is not None:
            th_i = theta_all[i_idx_t]
            pred_q = i_base + d_all[i_idx_t, None] + (i_bperp * th_i[:, None, :]).sum(dim=-1)
            log_int_pred = torch.logsumexp(pred_q + i_log_w, dim=-1)
            res_i = log_int_pred - i_target
            data_sum = data_sum + _huber_mse(res_i, huber_delta).sum()
            reg_sum = reg_sum + integral_shape_l2 * th_i.pow(2).sum()

        loss_data = data_sum / float(n_sup)
        loss_reg = reg_sum / float(n_sup)

        loss_interp = torch.zeros((), dtype=torch.float64, device=dev)
        if has_interp and h1_ia is not None and h1_ib is not None and h1_im is not None and alpha_i is not None:
            out_a = torch.cat([x.unsqueeze(-1) if x.ndim == 1 else x for x in rate_head(h1_ia)], dim=-1)
            out_b = torch.cat([x.unsqueeze(-1) if x.ndim == 1 else x for x in rate_head(h1_ib)], dim=-1)
            out_m = torch.cat([x.unsqueeze(-1) if x.ndim == 1 else x for x in rate_head(h1_im)], dim=-1)
            lin_target = (1.0 - alpha_i[:, None]) * out_a + alpha_i[:, None] * out_b
            loss_interp = (out_m - lin_target).pow(2).mean()

        loss_z_smooth = torch.zeros((), dtype=torch.float64, device=dev)
        if has_unlab_prior and h_unlab is not None and unlab_ch_id is not None and ch_sup_idx_lists is not None:
            o_sup_det = torch.cat([delta_all.unsqueeze(-1), theta_all], dim=-1).detach()
            ch_means = torch.stack([o_sup_det[idx_t].mean(dim=0) for idx_t in ch_sup_idx_lists], dim=0)
            du, tu = rate_head(h_unlab)
            o_u = torch.cat([du.unsqueeze(-1), tu], dim=-1)
            loss_z_smooth = loss_z_smooth + unlab_prior_weight * (o_u - ch_means[unlab_ch_id]).pow(2).sum(dim=-1).mean()
        if has_z_lip and hl_a is not None and hl_b is not None and dl_sq is not None:
            ola = torch.cat([x.unsqueeze(-1) if x.ndim == 1 else x for x in rate_head(hl_a)], dim=-1)
            olb = torch.cat([x.unsqueeze(-1) if x.ndim == 1 else x for x in rate_head(hl_b)], dim=-1)
            loss_z_smooth = loss_z_smooth + z_lip_weight * ((ola - olb).pow(2).sum(dim=-1) / dl_sq).mean()

        total = loss_data + loss_reg + interp_weight * loss_interp + loss_z_smooth
        if include_wd and weight_decay > 0.0:
            wd_pen = 0.5 * weight_decay * sum(
                p.double().pow(2).sum() for n, p in rate_head.named_parameters() if not n.endswith(".bias")
            )
            total = total + wd_pen
        return (
            total,
            float(loss_data.detach().item()),
            float(loss_reg.detach().item()),
            float((interp_weight * loss_interp + loss_z_smooth).detach().item()),
        )

    with torch.no_grad():
        init_tot_t, init_data, init_reg, init_int = _compute_loss(include_wd=True)
        init_tot = float(init_tot_t.detach().item())

    # Warm-start AdamW (weight_decay applied explicitly in _compute_loss on weights only, never unpenalized bias!)
    opt = torch.optim.AdamW(rate_head.parameters(), lr=lr_max, weight_decay=0.0)
    for st in range(1, int(steps) + 1):
        lr_now = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * st / max(int(steps), 1)))
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        opt.zero_grad(set_to_none=True)
        tot, _, _, _ = _compute_loss(include_wd=True)
        tot.backward()
        opt.step()

    # High-precision float64 L-BFGS polish (eliminates float32 strong-Wolfe stalls), then cast back to float32!
    if lbfgs_steps > 0:
        orig_param_dtype = rate_head.net[0].weight.dtype
        rate_head.double()
        lbfgs = torch.optim.LBFGS(
            rate_head.parameters(),
            lr=1.0,
            max_iter=int(lbfgs_steps),
            history_size=50,
            tolerance_grad=1e-9,
            tolerance_change=1e-11,
            line_search_fn="strong_wolfe",
        )

        def _closure():
            lbfgs.zero_grad(set_to_none=True)
            tot, _, _, _ = _compute_loss(include_wd=True)
            tot.backward()
            return tot

        lbfgs.step(_closure)
        for p in rate_head.parameters():
            p.data = p.data.to(dtype=orig_param_dtype)

    rate_head.eval()
    for p in rate_head.parameters():
        p.requires_grad_(False)

    with torch.no_grad():
        fin_tot_t, fin_data, fin_reg, fin_int = _compute_loss()
        fin_tot = float(fin_tot_t.detach().item())
        delta_all, theta_all = rate_head(h1_all)
        log_ref = rate_head.log_i_ref.to(delta_all.device)

        per_world_metrics: list[dict[str, Any]] = []
        per_channel_rms: dict[str, list[float]] = {}
        per_channel_int_err: dict[str, list[float]] = {}
        grid_rms_all: list[float] = []
        grid_cc_rms_all: list[float] = []
        stock_int_err_all: list[float] = []
        stock_diag_rms_all: list[float] = []

        for idx, it in enumerate(cached_items):
            sp = it["spec"]
            d_i = log_ref + delta_all[idx]
            th_i = theta_all[idx]
            ch = it["channel"]
            rec: dict[str, Any] = dict(
                world_idx=int(it["world_idx"]),
                tag=sp["tag"],
                channel=ch,
                label=sp["label"],
                kind=it["kind"],
                delta_log_i=float(delta_all[idx].item()),
                theta_shape=[float(x) for x in th_i.cpu().tolist()],
                theta_shape_l2=float(th_i.pow(2).sum().sqrt().item()),
            )
            if it["kind"] in ("grid", "grid_cc"):
                pred_lsig = it["base_log_2mt_ps"] + d_i + (it["b_perp"] @ th_i)
                res_log = (pred_lsig - it["target_log_sigma_tot"]).cpu().numpy()
                rel = np.expm1(res_log)
                w_np = it["weights"].cpu().numpy()
                rms_rel = float(np.sqrt(np.sum(w_np * rel * rel)))
                max_rel = float(np.max(np.abs(rel)))
                mean_rel = float(np.sum(w_np * rel))
                # Integral error over the certified knot domain
                d_np = it["delta_grid"].cpu().numpy()
                pred_int = float(np.sum(np.exp(pred_lsig.cpu().numpy()) * d_np))
                true_int = float(np.sum(np.exp(it["target_log_sigma_tot"].cpu().numpy()) * d_np))
                int_rel = (pred_int - true_int) / max(true_int, 1e-300)
                rec.update(
                    n_knots=int(len(res_log)),
                    rms_rel_err=rms_rel,
                    max_abs_rel_err=max_rel,
                    mean_rel_err=mean_rel,
                    integral_rel_err=float(int_rel),
                )
                per_channel_rms.setdefault(ch, []).append(rms_rel)
                per_channel_int_err.setdefault(ch, []).append(abs(int_rel))
                if it["kind"] == "grid":
                    grid_rms_all.append(rms_rel)
                else:
                    grid_cc_rms_all.append(rms_rel)
            else:
                pred_q = it["base_log_2mt_ps_quad"] + d_i + (it["b_perp_quad"] @ th_i)
                log_int_pred = float(torch.logsumexp(pred_q + it["log_w_quad"], dim=0).item())
                log_int_true = float(it["log_rate_total"].item())
                int_rel = float(math.expm1(log_int_pred - log_int_true))
                rec.update(
                    rate_total_true_1e38=float(math.exp(log_int_true)),
                    rate_total_pred_1e38=float(math.exp(log_int_pred)),
                    integral_rel_err=int_rel,
                )
                per_channel_int_err.setdefault(ch, []).append(abs(int_rel))
                stock_int_err_all.append(abs(int_rel))
                if "diag_e_mid" in it and "diag_sig_1e38" in it:
                    b_diag = rate_head.eval_b_perp(it["diag_e_mid"])
                    pred_diag = torch.exp(it["diag_base_log_2mt_ps"] + d_i + (b_diag @ th_i)).cpu().numpy()
                    true_diag = it["diag_sig_1e38"]
                    ok_d = np.isfinite(true_diag) & (true_diag > 0.0)
                    rel_d = (pred_diag[ok_d] - true_diag[ok_d]) / true_diag[ok_d]
                    rms_d = float(np.sqrt(np.mean(rel_d * rel_d)))
                    max_d = float(np.max(np.abs(rel_d)))
                    rec["diag_binned_rms_rel_err"] = rms_d
                    rec["diag_binned_max_abs_rel_err"] = max_d
                    per_channel_rms.setdefault(ch, []).append(rms_d)
                    stock_diag_rms_all.append(rms_d)

            per_world_metrics.append(rec)

    per_channel_summary = {}
    for ch in sorted(per_channel_int_err.keys()):
        rms_list = per_channel_rms.get(ch, [])
        ie_list = per_channel_int_err.get(ch, [])
        per_channel_summary[ch] = dict(
            n_supervised_worlds=len(ie_list),
            mean_rms_rel_err=float(np.mean(rms_list)) if rms_list else None,
            max_rms_rel_err=float(np.max(rms_list)) if rms_list else None,
            max_abs_integral_rel_err=float(np.max(ie_list)) if ie_list else None,
        )

    summary = dict(
        weights_mode=tag_name,
        n_supervised_worlds=n_sup,
        n_interp_triples=int(alpha_i.numel()) if alpha_i is not None else 0,
        loss_init=dict(total=init_tot, data=init_data, reg=init_reg, interp=init_int),
        loss_final=dict(total=fin_tot, data=fin_data, reg=fin_reg, interp=fin_int),
        grid_rms_rel_err=dict(
            n=len(grid_rms_all),
            mean=float(np.mean(grid_rms_all)) if grid_rms_all else None,
            median=float(np.median(grid_rms_all)) if grid_rms_all else None,
            max=float(np.max(grid_rms_all)) if grid_rms_all else None,
        ),
        grid_cc_rms_rel_err=dict(
            n=len(grid_cc_rms_all),
            mean=float(np.mean(grid_cc_rms_all)) if grid_cc_rms_all else None,
            median=float(np.median(grid_cc_rms_all)) if grid_cc_rms_all else None,
            max=float(np.max(grid_cc_rms_all)) if grid_cc_rms_all else None,
        ),
        stock_integral_abs_rel_err=dict(
            n=len(stock_int_err_all),
            max=float(np.max(stock_int_err_all)) if stock_int_err_all else None,
            diag_binned_rms_mean=float(np.mean(stock_diag_rms_all)) if stock_diag_rms_all else None,
            diag_binned_rms_max=float(np.max(stock_diag_rms_all)) if stock_diag_rms_all else None,
        ),
        per_channel=per_channel_summary,
        per_world=per_world_metrics,
    )
    return summary


@torch.no_grad()
def evaluate_ar40_world_rates_diagnostic(
    c: nn.Module,
    world_rates_npz: Path,
    supervised_tags: set[str],
    registry: dict[str, Any],
    device: torch.device,
) -> dict[str, Any] | None:
    """Zero-shot & anchored cross-check of fitted EMA RateHeadM2 on nu14_Ar40 against m2_159M_step100k_world_rates.npz."""
    if not world_rates_npz.is_file():
        return None
    d = np.load(str(world_rates_npz), allow_pickle=True)
    e_mid = np.asarray(d["e_bnb_mid_gev"], dtype=np.float64)
    phi_bnb = np.asarray(d["phi_hat_bnb_02_90"], dtype=np.float64)
    de_bnb = np.asarray(d["de_bnb_02_90_gev"], dtype=np.float64)
    sig_true = np.asarray(d["sigma_tot_bnb_02_90_1e38"], dtype=np.float64)  # [W, 176]
    rep_ids = np.asarray(d["rep_world_ids"], dtype=np.int64)
    labels = [str(x) for x in d["labels"].tolist()]

    # Which base labels had direct has_abs_rate=True supervision on nu14_Ar40?
    sup_ar40_labels = {
        f"{w['name']} / {w['release']} / {w['tune']}"
        for w in registry["worlds"]
        if w["channel"] == "nu14_Ar40" and w["tag"] in supervised_tags
    }

    e_t = torch.as_tensor(e_mid, dtype=torch.float64, device=device)
    rows: list[dict[str, Any]] = []
    for i, (wi, lbl) in enumerate(zip(rep_ids.tolist(), labels)):
        _, sig_pred_t = c.predict_log_sigma_tot("nu14_Ar40", e_t, int(wi))
        sig_pred = sig_pred_t.cpu().numpy()
        tr = sig_true[i]
        rel = (sig_pred - tr) / np.maximum(tr, 1e-300)
        # Flux-weighted BNB total cross-section error on [0.2, 9.0) GeV
        w_bnb = phi_bnb * de_bnb
        bnb_pred = float(np.sum(sig_pred * w_bnb))
        bnb_true = float(np.sum(tr * w_bnb))
        bnb_rel = (bnb_pred - bnb_true) / max(bnb_true, 1e-300)
        # Flux-weighted RMS on [0.2, 5.0) and [0.2, 9.0)
        m_5 = e_mid < 5.0
        w_norm_all = (w_bnb * tr) / max(float(np.sum(w_bnb * tr)), 1e-300)
        w_norm_5 = (w_bnb[m_5] * tr[m_5]) / max(float(np.sum(w_bnb[m_5] * tr[m_5])), 1e-300)
        rows.append(
            dict(
                world_idx=int(wi),
                label=lbl,
                supervised_on_ar40=(lbl in sup_ar40_labels),
                bnb_rate_true_1e38=bnb_true,
                bnb_rate_pred_1e38=bnb_pred,
                bnb_rate_rel_err=float(bnb_rel),
                rate_weighted_rms_02_50=float(np.sqrt(np.sum(w_norm_5 * rel[m_5] ** 2))),
                rate_weighted_rms_02_90=float(np.sqrt(np.sum(w_norm_all * rel**2))),
            )
        )
    return dict(world_rates_npz=str(world_rates_npz), worlds=rows)


# --------------------------------------------------------------------------- Bitwise Equality Verification
def verify_bitwise_preservation(
    orig_ckpt: dict[str, Any],
    new_ckpt: dict[str, Any],
    *,
    stage_label: str,
) -> dict[str, int]:
    """Assert 100% bitwise equality (torch.equal) on EVERY non-rate_head tensor in raw model & EMA shadow."""
    orig_model = orig_ckpt["model"]
    new_model = new_ckpt["model"]
    added_model = sorted(set(new_model.keys()) - set(orig_model.keys()))
    missing_model = sorted(set(orig_model.keys()) - set(new_model.keys()))
    if missing_model:
        raise AssertionError(f"[{stage_label}] Missing original model keys: {missing_model}")
    bad_added_model = [k for k in added_model if not k.startswith("composition.rate_head.")]
    if bad_added_model or len(added_model) == 0:
        raise AssertionError(f"[{stage_label}] Unexpected added model keys: {added_model}")
    for k, v_orig in orig_model.items():
        v_new = new_model[k]
        if not torch.equal(v_orig, v_new):
            raise AssertionError(f"[{stage_label}] BITWISE MISMATCH in model[{k!r}]!")

    orig_ema = orig_ckpt["ema"]["shadow"]
    new_ema = new_ckpt["ema"]["shadow"]
    added_ema = sorted(set(new_ema.keys()) - set(orig_ema.keys()))
    missing_ema = sorted(set(orig_ema.keys()) - set(new_ema.keys()))
    if missing_ema:
        raise AssertionError(f"[{stage_label}] Missing original EMA shadow keys: {missing_ema}")
    bad_added_ema = [k for k in added_ema if not k.startswith("composition.rate_head.")]
    if bad_added_ema or len(added_ema) == 0:
        raise AssertionError(f"[{stage_label}] Unexpected added EMA keys: {added_ema}")
    for k, v_orig in orig_ema.items():
        v_new = new_ema[k]
        if not torch.equal(v_orig, v_new):
            raise AssertionError(f"[{stage_label}] BITWISE MISMATCH in ema.shadow[{k!r}]!")

    return dict(
        verified_model_tensors=len(orig_model),
        added_model_rate_head_tensors=len(added_model),
        verified_ema_tensors=len(orig_ema),
        added_ema_rate_head_tensors=len(added_ema),
    )


