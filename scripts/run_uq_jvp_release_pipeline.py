#!/usr/bin/env python3
"""Production Central-Fit + Exact JVP + Extreme-Universe Verification Pipeline.

Stages (idempotent & resumable):
  1. compile_suites    : Compile mx1/cmp/x3/j95 + raw kinematics + flux weights on central pool
  2. discover_basis    : Discover exact 16 z' + 32 C + 64 K (112-D default, formula-free
                         univ_exp_enu_rff; or legacy 80-D release_cov) tangent directions
  3. eval_jvp_shard    : Evaluate exact JVP directional derivatives on 1 GPU shard (A_fit + A_h1)
  4. assemble_release  : Fit block-orthogonal whitener, save tangent_basis_v112.pt (or v80) + pure-CPU
                         uq_release_bundle_{A_fit,A_h1}.npz, run B=128 T2 bootstraps, and emit
                         extreme-universe targets (for independent gn93 refits & shifted-weight checks)
  5. eval_neural_univ  : Generate fresh unweighted events from an exact shifted-weight OR independently
                         gn93-refitted 20.2M m2_nsm checkpoint (A_fit or brand-new A_h1 flux!) & score
  6. summarize         : Head-to-head JVP vs Exact Fresh 20.2M Neural Generation Trust Certificate
"""
from __future__ import annotations

import argparse
import gc
import glob
import json
import os
import sys
import time
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp

REPO_ROOT = Path(__file__).resolve().parents[1]
UQ_FAST_DIR = REPO_ROOT / "nutmeg" / "uq"
if str(UQ_FAST_DIR) not in sys.path:
    sys.path.insert(0, str(UQ_FAST_DIR))

from jvp_release import (
    TangentBasis,
    UQReleaseBundle,
    apply_alpha_shift_to_model,
    apply_whitener,
    build_block_orthogonal_whitener,
    evaluate_raw_scores_jvp,
    filter_trainable_params,
    reweight_events_exp_tilt,
    select_extreme_universes,
)
from priors import (
    DEFAULT_LOCAL_MIN_ESS,
    DEFAULT_LOCAL_VETO_DELTA_Q,
    DEFAULT_PRIOR_WEIGHTING,
    build_structured_prior_cov,
    compute_local_data_weighted_t1_cov,
)
from t1_bounds import (
    DEFAULT_T1XT2_V25_BETA2_EXPLICIT_LR4,
    DEFAULT_T1XT2_V25_T1_CORR_SHRINK_ETA1,
    DEFAULT_T1XT2_V25_T1_ORTHO_FLOOR_TAU0,
)
from two_tier_t2 import (
    ScoreBasisTiltModel as ExponentialTiltModel,
)
from two_tier_t2 import (
    build_explicit_woodbury,
    build_shape_projector,
    build_suite_operator,
    extract_named_scalars_from_shares,
)
from universal_tangent_probes import (
    DEFAULT_TANGENT_BASIS_RECIPE,
    DEFAULT_TANGENT_N_C,
    DEFAULT_TANGENT_N_K,
    SUPPORTED_TANGENT_BASIS_RECIPES,
    build_universal_enu_probes,
    extract_kinematics_from_lab_arrays,
)

SUITES = ("mx1", "cmp", "x3", "j95")
PROMPT_7 = [
    "cc_ge1_pi0",
    "1p0pi_ge1_n",
    "1p0pi_photon",
    "cc0pi_ge1_n",
    "cc_0_pic",
    "cc1pi_ge2_p",
    "cc0pi_0p",
]


# =============================================================================
# Shared Helpers (exact parity with fast_score95 & extract_score_basis)
# =============================================================================
def _load_target_energy_hist(targets_dir: str, truth: str, window: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact copy of fast_score95.score_from_columns 50-MeV target spectrum qT."""
    tz = np.load(f"{targets_dir}/T_{truth}__{window}_mx1.npz")
    wins = tz["window"]
    tev = [np.load(p) for p in sorted(glob.glob(f"{targets_dir}/../feat/T_{truth}_*_ev.npz"))]
    Et = np.concatenate([z["E"] for z in tev]).astype(np.float64)
    wt = np.concatenate([z["w"] for z in tev]).astype(np.float64)
    ct = np.concatenate([z["cc"] for z in tev]).astype(bool) & ~np.concatenate([z["pseudo"] for z in tev]).astype(bool)
    lo_, hi_ = float(wins.min()), float(wins.max())
    edg = np.arange(lo_, hi_ + 1e-9, 0.05)
    qT = np.histogram(Et[ct], edg, weights=wt[ct])[0].astype(np.float64)
    qT = qT / max(float(qT.sum()), 1e-300)
    return wins, edg, qT


def _compute_spec_weights(E: np.ndarray, cc: np.ndarray, wins: np.ndarray, edg: np.ndarray, qT: np.ndarray) -> np.ndarray:
    """Compute exact 50-MeV target-matched flux weights matching fast_score95."""
    E64 = np.asarray(E, dtype=np.float64)
    cc_b = np.asarray(cc, dtype=bool)
    sel = np.zeros(len(E64), dtype=bool)
    for lo, hi in wins:
        sel |= (E64 >= lo) & (E64 < hi)
    qM = np.histogram(E64[sel & cc_b], edg)[0].astype(np.float64)
    qM_norm = qM / max(float(qM.sum()), 1e-300)
    u = np.where(qM > 0, qT / np.maximum(qM_norm, 1e-300), 0.0)
    k_bin = np.clip(np.searchsorted(edg, E64, side="right") - 1, 0, len(u) - 1)
    w = np.where(sel, u[k_bin], 0.0)
    w /= max(float(w.sum()), 1e-300)
    return w


def _build_chunk_inputs(ctx, rows_chunk, dev):
    import torch

    with torch.no_grad():
        rows = {k: v.to(dev) for k, v in rows_chunk.items() if torch.is_tensor(v)}
        src, classes, mask, rem = ctx._row_identity(rows)
        q = ctx.q_table[classes]
        ledger = (q * mask[..., None]).sum(1)
        a = torch.arange(len(rem), device=classes.device)
        dep = classes[a, rem]
        residual = ledger.new_tensor((18, 40, 0, 1)) - (ledger - ctx.q_table[dep])
        ledger_ok = ctx.c.tables().remnant(residual) == dep
        bt, enc, M, _, _ = ctx._prepare_k(src)
        if "g61_top" in bt and "g61_sub" in bt:
            from night_chart import generated_groups

            with generated_groups.builder_capacity(bt):
                geo = ctx.runtime.geometry(bt, M)
        else:
            geo = ctx.runtime.geometry(bt, M)
        geo_ok = geo["row_ok"].clone()
    return enc, geo, dict(src=src, ledger_ok=ledger_ok, geo_ok=geo_ok)


def _set_eval_modes(ctx, tf32: bool = False):
    import torch

    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
    ctx.k.eval()
    ctx.c.eval()
    ctx.k.__dict__["_val59"] = True
    if hasattr(ctx.k, "cmp_eps"):
        ctx.k.cmp_eps = 0.0


def _eval_c_logp_chunks(ctx, chunks):
    import torch

    out = []
    with torch.no_grad():
        for _enc, _geo, crow in chunks:
            cc, _ = ctx.c.nll_rows(crow["src"])
            cc = torch.where(crow["ledger_ok"], cc, torch.full_like(cc, float("inf")))
            out.append(-cc.double())
    return torch.cat(out)


def _eval_k_logp_chunks(ctx, chunks):
    import torch

    out = []
    with torch.no_grad():
        for enc, geo, _crow in chunks:
            kk = ctx.k.nll(enc, geo)[0]
            kk = torch.where(geo["row_ok"], kk, torch.full_like(kk, float("inf")))
            out.append(-kk.double())
    return torch.cat(out)


def _fisher_svd_directions(grads_cpu, fdiag_cpu, n_keep: int, damp_frac: float = 1e-2):
    import torch

    f = fdiag_cpu.double().clamp_min(0.0)
    pos = f[f > 0]
    tau = float(torch.median(pos)) * damp_frac if len(pos) else 1e-6
    f_eff = f + tau
    V = grads_cpu.double() / f_eff[None, :]
    W = grads_cpu.double() / torch.sqrt(f_eff)[None, :]
    Gram = (W @ W.T).numpy()
    Gram = 0.5 * (Gram + Gram.T)
    evals, evecs = np.linalg.eigh(Gram)
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]
    n_pos = int(np.sum(evals > 1e-12 * max(float(evals[0]), 1e-30)))
    k = min(int(n_keep), n_pos)
    coeffs = torch.as_tensor(evecs[:, :k] / np.sqrt(evals[:k])[None, :], dtype=torch.float64)
    dirs = (coeffs.T @ V).float()
    fnorms = torch.sqrt(((dirs.double() ** 2) * f_eff[None, :]).sum(dim=1))
    dirs = (dirs.double() / fnorms[:, None].clamp_min(1e-30)).float()
    return dirs, evals[:k], tau


def _compute_probe_influence(probes_449: np.ndarray, w: np.ndarray, h77_mx1: np.ndarray, offsets: np.ndarray, n_bins: np.ndarray, idx_act: np.ndarray) -> np.ndarray:
    B_bin, B_row, b2r = build_suite_operator(h77_mx1, offsets, n_bins)
    B_bin_act = B_bin[idx_act].tocsr()
    b2r_act = b2r[idx_act]
    num = np.asarray(B_bin_act @ w, dtype=np.float64)
    den = np.asarray(B_row @ w, dtype=np.float64)
    den_b = den[b2r_act]
    h_act = np.divide(num, den_b, out=np.zeros_like(num), where=den_b > 0)
    P = probes_449.shape[0]
    inv_den = np.divide(1.0, den, out=np.zeros_like(den), where=den > 0)
    q_scaled = probes_449 / np.maximum(den_b[None, :], 1e-300)
    term1 = B_bin_act.T @ q_scaled.T
    q_bar = np.zeros((P, len(den)), dtype=np.float64)
    for b_idx, r_idx in enumerate(b2r_act):
        q_bar[:, r_idx] += h_act[b_idx] * probes_449[:, b_idx]
    term2 = B_row.T @ (q_bar * inv_den[None, :]).T
    gamma = w[:, None] * (term1 - term2)
    gamma = gamma / np.maximum(np.std(gamma, axis=0, keepdims=True), 1e-12)
    return gamma.astype(np.float32)


def _eval_all_suite_shares(w: np.ndarray, bank: Mapping[str, Any]) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    wn = np.asarray(w, dtype=np.float64)
    suite_shares: Dict[str, np.ndarray] = {}
    suite_meta: Dict[str, Any] = {}
    for su in SUITES:
        h_mat = bank[f"{su}_h77"]
        offs = bank[f"{su}_offsets"]
        nbs = bank[f"{su}_n_bins"]
        ids = bank[f"{su}_ids"]
        B_b, B_r, b2r = build_suite_operator(h_mat, offs, nbs)
        num = np.asarray(B_b @ wn, dtype=np.float64)
        den = np.asarray(B_r @ wn, dtype=np.float64)
        suite_shares[su] = np.divide(num, den[b2r], out=np.zeros_like(num), where=den[b2r] > 0)
        suite_meta[su] = dict(ids=list(ids), n_bins=nbs, offsets=offs)
    scalars = extract_named_scalars_from_shares(suite_shares, suite_meta)
    return suite_shares, scalars


def _eval_all_suite_shares_fast(w: np.ndarray, ops: Dict[str, Tuple[sp.csr_matrix, sp.csr_matrix, np.ndarray]], suite_meta: Dict[str, Any]) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    wn = np.asarray(w, dtype=np.float64)
    suite_shares: Dict[str, np.ndarray] = {}
    for su in SUITES:
        B_b, B_r, b2r = ops[su]
        num = np.asarray(B_b @ wn, dtype=np.float64)
        den = np.asarray(B_r @ wn, dtype=np.float64)
        suite_shares[su] = np.divide(num, den[b2r], out=np.zeros_like(num), where=den[b2r] > 0)
    scalars = extract_named_scalars_from_shares(suite_shares, suite_meta)
    return suite_shares, scalars


# =============================================================================
# Stage 1: compile_suites (all 4 suites mx1, cmp, x3, j95 for A_fit & A_h1)
# =============================================================================
def stage_compile_suites(args):
    import fast_score95
    import torch

    t0 = time.perf_counter()
    pool_dir = Path(args.pool_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suite_dirs = tuple(args.suites.split(","))

    for win_tag, strata_tags in (("A_fit", ("w0", "w1")), ("A_h1", ("w2",))):
        pt_files = []
        for c_i in range(4):
            for wt in strata_tags:
                matches = sorted(pool_dir.glob(f"cohort_{c_i*8192:06d}_{(c_i+1)*8192:06d}_{wt}__d*.pt"))
                matches = [m for m in matches if not m.name.endswith(".lab.pt")]
                assert len(matches) == 1, f"Expected 1 pool file for cohort {c_i} {wt}, got {matches}"
                pt_files.append((c_i, matches[0]))

        lab_list, pdg_list, mask_list, ip4_list, lp0_list, cohort_list = [], [], [], [], [], []
        file_names, file_lens = [], []
        for c_i, p in pt_files:
            lab_p = Path(str(p)[:-3] + ".lab.pt")
            rows = torch.load(p, map_location="cpu", weights_only=False)
            L = torch.load(lab_p, map_location="cpu", weights_only=False)
            n = len(rows["lp0"])
            file_names.append(p.name)
            file_lens.append(n)
            lp0_list.append(rows["lp0"].numpy().astype(np.float64))
            cohort_list.append(np.full(n, c_i, dtype=np.int32))
            lab_list.append(L["lab"])
            pdg_list.append(L["pdg"])
            mask_list.append(L["mask"])
            ip4_list.append(L["initial_p4"])
            del rows, L

        max_m = max(x.shape[1] for x in lab_list)

        def _pad(xs, fill=0):
            out = []
            for x in xs:
                if x.shape[1] < max_m:
                    pad_s = (x.shape[0], max_m - x.shape[1]) + tuple(x.shape[2:])
                    x = torch.cat([x, torch.full(pad_s, fill, dtype=x.dtype)], dim=1)
                out.append(x)
            return torch.cat(out, dim=0)

        p4_all = _pad(lab_list, 0.0).double().numpy()
        pdg_all = _pad(pdg_list, 0).numpy()
        mask_all = _pad(mask_list, False).numpy()
        ip4_all = torch.cat(ip4_list, dim=0).numpy().astype(np.float64)
        lp0_all = np.concatenate(lp0_list)
        cohort_all = np.concatenate(cohort_list)

        fpdg, fmask, fp4_f32, rem = fast_score95.split_remnant(pdg_all, mask_all, p4_all)
        N = len(fpdg)
        arrays = dict(
            initial_pdg=np.tile(fast_score95.INIT_PDG, (N, 1)),
            initial_mask=np.ones((N, 2), dtype=np.bool_),
            initial_p4=ip4_all,
            final_pdg=fpdg,
            final_mask=fmask,
            final_p4=fp4_f32.astype(np.float64),
            w=np.ones(N, dtype=np.float64),
            total_xsec_weight=np.full(N, np.nan, dtype=np.float64),
            remnant_fields=rem,
        )
        x3, j95, ev = fast_score95.compute_obs82_obs95(arrays)
        mock = fast_score95.compile_mock_suites(arrays, suite_dirs, use_vectorized=True)
        cols = {"mx1": mock["mx1"], "cmp": mock["cmp"], "x3": x3, "j95": j95}

        wins, edg, qT = _load_target_energy_hist(args.targets_dir, args.truth, win_tag)
        w_spec = _compute_spec_weights(ev["E"], ev["cc"], wins, edg, qT)
        # Also save a standard fast_score95 reference score for exact central bank baseline!
        fast_score95.score_from_columns(
            cols,
            ev,
            truth=args.truth,
            window=win_tag,
            out_npz=out_dir / f"score_central_bank_{win_tag}.npz",
            targets_dir=args.targets_dir,
            model_label=f"central_bank_{win_tag}",
        )

        payload: Dict[str, Any] = dict(
            N=np.int64(N),
            E=ev["E"].astype(np.float64),
            cc=ev["cc"].astype(bool),
            w_spec=w_spec,
            lp0=lp0_all,
            cohort=cohort_all,
            fit_mask=(cohort_all < 2),
            edg=edg,
            qT=qT,
            wins=wins,
            file_names=np.array(file_names),
            file_lens=np.array(file_lens, dtype=np.int64),
        )
        for su in SUITES:
            T_su = np.load(f"{args.targets_dir}/T_{args.truth}__{win_tag}_{su}.npz")
            payload[f"{su}_h77"] = cols[su]["h77"].astype(np.int32)
            payload[f"{su}_offsets"] = T_su["offsets"].astype(np.int64)
            payload[f"{su}_n_bins"] = T_su["n_bins"].astype(np.int64)
            payload[f"{su}_ids"] = T_su["meas_ids"]
            payload[f"{su}_target"] = T_su["target"].astype(np.float64)

        kin_raw = extract_kinematics_from_lab_arrays(
            arrays["final_p4"],
            arrays["final_pdg"],
            arrays["final_mask"],
            arrays["initial_p4"],
            initial_pdg=arrays["initial_pdg"],
            remnant_fields=arrays["remnant_fields"],
        )
        for kk, kv in kin_raw.items():
            payload[f"kin_{kk}"] = kv.astype(np.float32) if kv.dtype == np.float64 else kv

        out_p = out_dir / f"bank_{win_tag}.npz"
        np.savez(out_p, **payload)
        print(f"[compile_suites] Saved {out_p} (N={N}, fit_half={int((cohort_all<2).sum())}) in {time.perf_counter()-t0:.1f}s", flush=True)


# =============================================================================
# Stage 2: discover_basis (exact 16 z' + 32 C + 32 K tangent directions on GPU 0)
# =============================================================================
def stage_discover_basis(args):
    import torch
    from zp import solverzp

    solverzp.install()
    from open_remnant91 import integration

    t0 = time.perf_counter()
    dev = torch.device("cuda:0")
    out_dir = Path(args.out_dir)
    pool_dir = Path(args.pool_dir)

    os.environ["SC_ZP_TRAIN"] = "weights_u"
    os.environ["SC_ZP_LIFT"] = "0"
    os.environ["SC_ZP_WEIGHTS_FROM"] = args.central_ckpt

    ctx, _ = integration.load_arm(args.arm_snap, dev)
    _set_eval_modes(ctx, tf32=False)

    # Exact 38-dial Jacobian dz'/dd at d=0
    zmap = ctx.zp_context.zmap
    d0 = torch.zeros((1, zmap.ndial), device=dev, dtype=torch.float32, requires_grad=True)
    z_d = zmap.dial(d0)[0]
    dial_jac = np.zeros((zmap.zdim, zmap.ndial), dtype=np.float64)
    for a in range(zmap.zdim):
        g_d = torch.autograd.grad(z_d[a], d0, retain_graph=(a < zmap.zdim - 1))[0]
        dial_jac[a] = g_d[0].detach().cpu().numpy()

    c_names, c_params = filter_trainable_params(ctx.c)
    k_names, k_params = filter_trainable_params(ctx.k)
    n_c_tot = sum(p.numel() for p in c_params)
    n_k_tot = sum(p.numel() for p in k_params)
    print(f"[discover_basis] C={len(c_params)} ({n_c_tot:,} params), K={len(k_params)} ({n_k_tot:,} params)", flush=True)

    bank = np.load(out_dir / "bank_A_fit.npz", allow_pickle=True)
    rel = np.load(args.target_npz, allow_pickle=True)
    cov_proj = build_shape_projector(rel["cov"], rel["published"], rel["meas"])
    idx_act = cov_proj["idx_act"]

    requested_recipe = str(getattr(args, "basis_recipe", DEFAULT_TANGENT_BASIS_RECIPE)).strip().lower()
    has_kin_arrays = ("kin_e_nu" in bank.files)
    if requested_recipe != "release_cov" and not has_kin_arrays:
        print(
            f"[discover_basis] WARNING: bank_A_fit.npz lacks kin_* arrays needed for recipe={requested_recipe!r}; "
            f"falling back to legacy 'release_cov'. Re-run compile_suites to enable formula-free 112-D discovery.",
            flush=True,
        )
        effective_recipe = "release_cov"
    else:
        effective_recipe = requested_recipe

    # Load stratified fit-half discovery subset (strictly cohorts 0, 1 -> ZERO eval leakage!)
    file_names = list(bank["file_names"])
    file_lens = bank["file_lens"]
    fit_chunks = []
    sub_global_idx = []
    off = 0
    for fname, n_f in zip(file_names, file_lens):
        n_f = int(n_f)
        if fname.startswith("cohort_000000_") or fname.startswith("cohort_008192_"):
            t = torch.load(pool_dir / fname, map_location="cpu", weights_only=False)
            take = np.linspace(0, n_f - 1, min(args.sub_per_file, n_f), dtype=np.int64)
            sub_global_idx.append(off + take)
            sub_rows = {k: v[take] for k, v in t.items() if torch.is_tensor(v) and v.ndim and len(v) == n_f}
            for s0 in range(0, len(take), args.chunk):
                s1 = min(s0 + args.chunk, len(take))
                fit_chunks.append(_build_chunk_inputs(ctx, {k: v[s0:s1] for k, v in sub_rows.items()}, dev))
            del t
        off += n_f
    sub_global_idx = np.concatenate(sub_global_idx)
    assert bank["fit_mask"][sub_global_idx].all(), "Basis discovery leaked into eval-half!"

    # Verify bitwise lp0 anchor consistency at CENTRAL_CKPT!
    lp_tot = (_eval_c_logp_chunks(ctx, fit_chunks) + _eval_k_logp_chunks(ctx, fit_chunks)).cpu().numpy()
    ok_sub = np.isfinite(lp_tot) & np.isfinite(bank["lp0"][sub_global_idx])
    lp_diff = np.abs(lp_tot[ok_sub] - bank["lp0"][sub_global_idx][ok_sub])
    print(f"[discover_basis] Central anchor lp0 check ({int(ok_sub.sum())}/{len(lp_tot)}): med={np.median(lp_diff):.3e}, p99={np.quantile(lp_diff, 0.99):.3e}", flush=True)

    # Diagonal Fisher on fit-half
    _set_eval_modes(ctx, tf32=True)
    fdiag_c = torch.zeros(n_c_tot, device=dev, dtype=torch.float64)
    fdiag_k = torch.zeros(n_k_tot, device=dev, dtype=torch.float64)
    n_mb = 0
    for enc, geo, crow in fit_chunks:
        ok = crow["ledger_ok"] & crow["geo_ok"]
        if not ok.any():
            continue
        cc, _ = ctx.c.nll_rows(crow["src"])
        ok_c = ok & torch.isfinite(cc)
        if ok_c.any():
            gc_l = torch.autograd.grad((-cc[ok_c].double()).mean(), c_params, allow_unused=True)
            fdiag_c += torch.cat([
                g.detach().reshape(-1).double() if (g is not None and torch.isfinite(g).all()) else torch.zeros(p.numel(), device=dev, dtype=torch.float64)
                for g, p in zip(gc_l, c_params)
            ]) ** 2
        kk = ctx.k.nll(enc, geo)[0]
        ok_k = ok & torch.isfinite(kk)
        if ok_k.any():
            gk_l = torch.autograd.grad((-kk[ok_k].double()).mean(), k_params, allow_unused=True)
            fdiag_k += torch.cat([
                g.detach().reshape(-1).double() if (g is not None and torch.isfinite(g).all()) else torch.zeros(p.numel(), device=dev, dtype=torch.float64)
                for g, p in zip(gk_l, k_params)
            ]) ** 2
        n_mb += 1
    fdiag_c = (fdiag_c / max(n_mb, 1)).cpu()
    fdiag_k = (fdiag_k / max(n_mb, 1)).cpu()

    w_sub = bank["w_spec"][sub_global_idx].astype(np.float64)
    if effective_recipe == "release_cov":
        # Legacy 80 release-only covariance probes (ZERO truth leakage)
        rng = np.random.default_rng(20261130)
        U_pos, W_cov = cov_proj["U_pos"], cov_proj["W"]
        P_top = U_pos[:, :16].T
        P_wh = rng.standard_normal((32, cov_proj["rank"])) @ W_cov
        P_wh /= np.linalg.norm(P_wh, axis=1, keepdims=True)
        P_pl = rng.standard_normal((32, cov_proj["rank"])) @ U_pos.T
        P_pl /= np.linalg.norm(P_pl, axis=1, keepdims=True)
        probes = np.vstack([P_top, P_wh, P_pl])  # [80, 449]
        gamma = _compute_probe_influence(
            probes,
            w_sub,
            bank["mx1_h77"][sub_global_idx],
            bank["mx1_offsets"],
            bank["mx1_n_bins"],
            idx_act,
        )
    else:
        # Promoted formula-free universal probe matrix (default: univ_exp_enu_rff, 128 probes -> 64 K)
        kin_sub = {
            k[4:]: np.asarray(bank[k][sub_global_idx], dtype=np.float64 if bank[k].dtype.kind == "f" else bank[k].dtype)
            for k in bank.files
            if k.startswith("kin_")
        }
        p_univ = build_universal_enu_probes(kin_sub, n_fit=len(sub_global_idx), recipe=effective_recipe).astype(np.float64)
        wn = w_sub / max(float(np.sum(w_sub)), 1e-300)
        p_univ = p_univ - np.sum(wn[:, None] * p_univ, axis=0, keepdims=True)
        gamma = w_sub[:, None] * p_univ
        gamma = (gamma / np.maximum(np.std(gamma, axis=0, keepdims=True), 1e-12)).astype(np.float32)

    n_probes = int(gamma.shape[1])
    print(f"[discover_basis] recipe={effective_recipe!r}, n_probes={n_probes}, target n_c={args.n_c}, n_k={args.n_k}", flush=True)
    gamma_t = torch.from_numpy(gamma).to(dev)
    chunk_lens = [len(crow["ledger_ok"]) for _, _, crow in fit_chunks]
    chunk_offs = np.concatenate([[0], np.cumsum(chunk_lens)])

    grads_c = torch.zeros((n_probes, n_c_tot), dtype=torch.float32)
    grads_k = torch.zeros((n_probes, n_k_tot), dtype=torch.float32)
    c_chunks = list(range(len(fit_chunks)))
    k_chunks = list(range(0, len(fit_chunks), max(1, len(fit_chunks) // 6)))
    for p_i in range(n_probes):
        acc_c = torch.zeros(n_c_tot, device=dev, dtype=torch.float64)
        for ci in c_chunks:
            enc, geo, crow = fit_chunks[ci]
            ok = crow["ledger_ok"] & crow["geo_ok"]
            wp = gamma_t[chunk_offs[ci] : chunk_offs[ci + 1], p_i]
            cc, _ = ctx.c.nll_rows(crow["src"])
            ok_c = ok & torch.isfinite(cc)
            if ok_c.any():
                gc_l = torch.autograd.grad((-cc[ok_c].double() * wp[ok_c].double()).sum(), c_params, allow_unused=True)
                acc_c += torch.cat([
                    g.detach().reshape(-1).double() if (g is not None and torch.isfinite(g).all()) else torch.zeros(p.numel(), device=dev, dtype=torch.float64)
                    for g, p in zip(gc_l, c_params)
                ])
        grads_c[p_i] = acc_c.float().cpu()

        acc_k = torch.zeros(n_k_tot, device=dev, dtype=torch.float64)
        for ci in k_chunks:
            enc, geo, crow = fit_chunks[ci]
            ok = crow["ledger_ok"] & crow["geo_ok"]
            wp = gamma_t[chunk_offs[ci] : chunk_offs[ci + 1], p_i]
            kk = ctx.k.nll(enc, geo)[0]
            ok_k = ok & torch.isfinite(kk)
            if ok_k.any():
                gk_l = torch.autograd.grad((-kk[ok_k].double() * wp[ok_k].double()).sum(), k_params, allow_unused=True)
                acc_k += torch.cat([
                    g.detach().reshape(-1).double() if (g is not None and torch.isfinite(g).all()) else torch.zeros(p.numel(), device=dev, dtype=torch.float64)
                    for g, p in zip(gk_l, k_params)
                ])
        grads_k[p_i] = acc_k.float().cpu()
        if (p_i + 1) % 20 == 0 or p_i == 0:
            print(f"  probe {p_i+1}/{n_probes} elapsed {time.perf_counter()-t0:.1f}s", flush=True)

    dirs_c, sv_c, _ = _fisher_svd_directions(grads_c, fdiag_c, args.n_c)
    dirs_k, sv_k, _ = _fisher_svd_directions(grads_k, fdiag_k, args.n_k)

    # Calibrate eps_c & eps_k and measure FD vs CD parity
    _set_eval_modes(ctx, tf32=False)
    from jvp_release import _add_flat_inplace, _copy_flat_inplace, _flatten_params

    c0_flat = _flatten_params(c_params).to(dev)
    k0_flat = _flatten_params(k_params).to(dev)
    chk0 = fit_chunks[: min(4, len(fit_chunks))]
    lc0 = _eval_c_logp_chunks(ctx, chk0)
    lk0 = _eval_k_logp_chunks(ctx, chk0)
    ok0 = torch.isfinite(lc0) & torch.isfinite(lk0)

    def _cal(params, base_flat, dvec, eval_fn, l0):
        trial = 1e-4
        dg = dvec.to(dev)
        _add_flat_inplace(params, dg, +trial)
        lp = eval_fn(ctx, chk0)
        _copy_flat_inplace(params, base_flat)
        rms = float(torch.sqrt(torch.mean(((lp[ok0] - l0[ok0]) / trial) ** 2)))
        eps = float(np.clip(2e-3 / max(rms, 1e-6), 1e-6, 1e-1))
        _add_flat_inplace(params, dg, +eps)
        lp_p = eval_fn(ctx, chk0)
        _copy_flat_inplace(params, base_flat)
        _add_flat_inplace(params, dg, -eps)
        lp_m = eval_fn(ctx, chk0)
        _copy_flat_inplace(params, base_flat)
        fd = (lp_p[ok0] - l0[ok0]) / eps
        cd = (lp_p[ok0] - lp_m[ok0]) / (2.0 * eps)
        rel = float(torch.norm(fd - cd) / torch.norm(cd).clamp_min(1e-12))
        return eps, rel

    eps_c, rel_c = zip(*[_cal(c_params, c0_flat, dirs_c[j], _eval_c_logp_chunks, lc0) for j in range(len(dirs_c))])
    eps_k, rel_k = zip(*[_cal(k_params, k0_flat, dirs_k[j], _eval_k_logp_chunks, lk0) for j in range(len(dirs_k))])

    out_p = out_dir / "raw_tangent_dirs.pt"
    torch.save(
        dict(
            c_param_names=c_names,
            k_param_names=k_names,
            dirs_c=dirs_c.half().cpu(),
            dirs_k=dirs_k.half().cpu(),
            eps_z=2e-3,
            eps_c=np.array(eps_c, dtype=np.float64),
            eps_k=np.array(eps_k, dtype=np.float64),
            rel_c=np.array(rel_c, dtype=np.float64),
            rel_k=np.array(rel_k, dtype=np.float64),
            z0_vec=zmap.free_u.detach().cpu().numpy().astype(np.float64),
            dial_jac=dial_jac,
            sv_c=sv_c,
            sv_k=sv_k,
            n_z=int(zmap.zdim),
            n_c=int(len(dirs_c)),
            n_k=int(len(dirs_k)),
            basis_recipe=effective_recipe,
        ),
        out_p,
    )
    print(
        f"[discover_basis] DONE in {time.perf_counter()-t0:.1f}s -> {out_p} "
        f"(med rel_c={np.median(rel_c):.2e}, rel_k={np.median(rel_k):.2e})",
        flush=True,
    )


# =============================================================================
# Stage 3: eval_jvp_shard (4 GPUs in parallel across A_fit & brand-new A_h1!)
# =============================================================================
def stage_eval_jvp_shard(args):
    import torch
    from zp import solverzp

    solverzp.install()
    from open_remnant91 import integration

    t0 = time.perf_counter()
    dev = torch.device("cuda:0")
    out_dir = Path(args.out_dir)
    pool_dir = Path(args.pool_dir)
    c_idx = int(args.cohort_idx)

    os.environ["SC_ZP_TRAIN"] = "weights_u"
    os.environ["SC_ZP_LIFT"] = "0"
    os.environ["SC_ZP_WEIGHTS_FROM"] = args.central_ckpt

    ctx, _ = integration.load_arm(args.arm_snap, dev)
    _set_eval_modes(ctx, tf32=False)

    rd = torch.load(out_dir / "raw_tangent_dirs.pt", map_location="cpu", weights_only=False)
    _, c_params = filter_trainable_params(ctx.c, rd["c_param_names"])
    _, k_params = filter_trainable_params(ctx.k, rd["k_param_names"])
    zmap = ctx.zp_context.zmap
    dirs_c = rd["dirs_c"].float()
    dirs_k = rd["dirs_k"].float()

    prefix = f"cohort_{c_idx*8192:06d}_{(c_idx+1)*8192:06d}_"
    for win_tag, strata_tags in (("A_fit", ("w0", "w1")), ("A_h1", ("w2",))):
        psi_parts, ok_parts = [], []
        for wt in strata_tags:
            matches = [m for m in sorted(pool_dir.glob(f"{prefix}{wt}__d*.pt")) if not m.name.endswith(".lab.pt")]
            assert len(matches) == 1
            t = torch.load(matches[0], map_location="cpu", weights_only=False)
            n_f = len(t["lp0"])
            chunks = []
            for s0 in range(0, n_f, args.chunk):
                s1 = min(s0 + args.chunk, n_f)
                ch = {k: v[s0:s1] for k, v in t.items() if torch.is_tensor(v) and v.ndim and len(v) == n_f}
                chunks.append(_build_chunk_inputs(ctx, ch, dev))
            del t

            psi_f, ok_f = evaluate_raw_scores_jvp(
                lambda _c=chunks: _eval_c_logp_chunks(ctx, _c),
                lambda _c=chunks: _eval_k_logp_chunks(ctx, _c),
                zmap.free_u,
                c_params,
                k_params,
                dirs_c,
                dirs_k,
                float(rd["eps_z"]),
                rd["eps_c"],
                rd["eps_k"],
                central_z=False,
                central_c=True,
                central_k=False,
            )
            psi_parts.append(psi_f)
            ok_parts.append(ok_f)
            del chunks
            gc.collect()
            torch.cuda.empty_cache()

        out_p = out_dir / f"jvp_raw_{win_tag}_c{c_idx}.npz"
        np.savez(out_p, psi_raw=np.concatenate(psi_parts, axis=0), ok=np.concatenate(ok_parts, axis=0))
        print(f"[eval_jvp_shard c={c_idx}] {win_tag}: N={len(np.concatenate(ok_parts))} done in {time.perf_counter()-t0:.1f}s -> {out_p.name}", flush=True)


# =============================================================================
# Stage 4: assemble_release (Pure CPU: tangent_basis_v80.pt + UQReleaseBundle + extremes)
# =============================================================================
_BOOT_CTX: Dict[str, Any] = {}


def _boot_worker(b_idx: int) -> Tuple[int, np.ndarray, np.ndarray]:
    m: ExponentialTiltModel = _BOOT_CTX["model"]
    M = _BOOT_CTX["M_metric"]
    L_H = _BOOT_CTX["L_H"]
    D_b = _BOOT_CTX["D_boots"][b_idx]
    res = m.solve(D_b, M, lam_kl=200.0, L_H_precond=L_H, max_iter=30, need_hessian=False)
    return b_idx, res["alpha"], res["h_act"]


def stage_assemble_release(args):
    import torch

    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    rd = torch.load(out_dir / "raw_tangent_dirs.pt", map_location="cpu", weights_only=False)

    bank_fit = np.load(out_dir / "bank_A_fit.npz", allow_pickle=True)
    bank_h1 = np.load(out_dir / "bank_A_h1.npz", allow_pickle=True)

    # Concatenate 4 shards in exact cohort order (matching compile_suites order!)
    psi_raw_fit = np.concatenate([np.load(out_dir / f"jvp_raw_A_fit_c{c}.npz")["psi_raw"] for c in range(4)], axis=0)
    ok_fit = np.concatenate([np.load(out_dir / f"jvp_raw_A_fit_c{c}.npz")["ok"] for c in range(4)], axis=0)
    psi_raw_h1 = np.concatenate([np.load(out_dir / f"jvp_raw_A_h1_c{c}.npz")["psi_raw"] for c in range(4)], axis=0)
    ok_h1 = np.concatenate([np.load(out_dir / f"jvp_raw_A_h1_c{c}.npz")["ok"] for c in range(4)], axis=0)

    # Fit exact block-orthogonal [16 z' | 64 CK_perp] whitener strictly on fit-half of A_fit!
    w_fit_wh = bank_fit["w_spec"] * bank_fit["fit_mask"].astype(np.float64) * ok_fit.astype(np.float64)
    wh = build_block_orthogonal_whitener(psi_raw_fit, w_fit_wh, n_z=int(rd["n_z"]), clip_sigma=20.0)
    print(f"[assemble_release] Block-ortho whitener: K={wh['W_ortho'].shape[1]} (nz={wh['n_z']}, nck={wh['n_ck']}), ortho_err={wh['ortho_err']:.2e}", flush=True)

    psi_80_fit = apply_whitener(psi_raw_fit, wh["mu_raw"], wh["sd_raw"], wh["mu_post"], wh["W_ortho"], clip_sigma=20.0)
    psi_80_fit[~ok_fit] = 0.0
    psi_80_h1 = apply_whitener(psi_raw_h1, wh["mu_raw"], wh["sd_raw"], wh["mu_post"], wh["W_ortho"], clip_sigma=20.0)
    psi_80_h1[~ok_h1] = 0.0

    # Save portable FP16 TangentBasis (112-D default ~2.1 GB; legacy 80-D ~1.29 GB)
    basis_recipe = str(rd.get("basis_recipe", "release_cov"))
    basis = TangentBasis(
        c_param_names=rd["c_param_names"],
        k_param_names=rd["k_param_names"],
        dirs_c=rd["dirs_c"],
        dirs_k=rd["dirs_k"],
        eps_z=float(rd["eps_z"]),
        eps_c=rd["eps_c"],
        eps_k=rd["eps_k"],
        z0_vec=rd["z0_vec"],
        mu_raw=wh["mu_raw"],
        sd_raw=wh["sd_raw"],
        clip_sigma=20.0,
        mu_post=wh["mu_post"],
        W_ortho=wh["W_ortho"],
        n_z=int(rd["n_z"]),
        n_c=int(rd["n_c"]),
        n_k=int(rd["n_k"]),
        dial_jac=rd["dial_jac"],
        metadata=dict(
            central_ckpt=str(args.central_ckpt),
            truth=args.truth,
            basis_recipe=basis_recipe,
            ortho_err=float(wh["ortho_err"]),
            med_rel_c_fd_cd=float(np.median(rd["rel_c"])),
            med_rel_k_fd_cd=float(np.median(rd["rel_k"])),
        ),
    )
    basis_fname = f"tangent_basis_v{basis.total_dim}.pt"
    basis_path = basis.save(out_dir / basis_fname)
    print(f"[assemble_release] Saved {basis_path} (dim={basis.total_dim}, recipe={basis_recipe}, {basis_path.stat().st_size / 1e6:.1f} MB)", flush=True)

    # Build exact shape-projected Woodbury lr4 metric from CENTRAL_TARGET
    rel = np.load(args.target_npz, allow_pickle=True)
    cov_proj = build_shape_projector(rel["cov"], rel["published"], rel["meas"])
    idx_act = cov_proj["idx_act"]
    P = cov_proj["P"]
    c_stat_act = rel["woodbury_c_stat_reg"][np.ix_(idx_act, idx_act)].astype(np.float64)
    j_aug_act = rel["woodbury_j_det"][idx_act].astype(np.float64)  # [449, 30]
    c_nl_diag_act = rel["woodbury_c_nonlin_diag"][idx_act].astype(np.float64)
    w_metric = build_explicit_woodbury(
        c_stat_act,
        j_aug_act,
        P,
        C_nonlin_diag=c_nl_diag_act,
        mc_var_scale=0.0,  # woodbury_c_stat_reg is ALREADY MC-regularized!
        name="woodbury_nonlin_lowrank4",
    )
    M_metric = w_metric.M_metric

    # Fit-half ExponentialTiltModel anchored directly at central fit (alpha = 0!)
    fit_m = bank_fit["fit_mask"].astype(bool) & ok_fit
    eval_m = (~bank_fit["fit_mask"].astype(bool)) & ok_fit
    B_mx1_f, B_row_f, b2r_f = build_suite_operator(bank_fit["mx1_h77"][fit_m], bank_fit["mx1_offsets"], bank_fit["mx1_n_bins"])
    m_fit = ExponentialTiltModel(
        psi=psi_80_fit[fit_m],
        w0=bank_fit["w_spec"][fit_m],
        B_mx1_bin=B_mx1_f,
        B_mx1_row=B_row_f,
        mx1_b2r=b2r_f,
        idx_act=idx_act,
        E=bank_fit["E"][fit_m],
        cc=bank_fit["cc"][fit_m],
        E_edges=bank_fit["edg"],
        pin_energy=True,
    )

    # Generate B = 128 parametric bootstrap noisy datasets centered at H_cent = m_fit.h0_act!
    # C_eff = C_stat_reg + diag(c_nl_diag) + J_aug J_aug^T (exact Woodbury data covariance!)
    rng = np.random.default_rng(20261130)
    B = int(args.n_boot)
    C_eff_p = P @ w_metric.C_eff @ P
    C_eff_p = 0.5 * (C_eff_p + C_eff_p.T)
    ev_c, U_c = np.linalg.eigh(C_eff_p)
    pos_c = ev_c > 1e-12 * max(float(ev_c.max()), 1e-30)
    L_boot = U_c[:, pos_c] * np.sqrt(ev_c[pos_c])[None, :]  # [449, rank]

    # Exact central mx1 prediction across ALL 655 bins (eval-half for clean baseline)
    h_cent_655_fit, _ = _eval_all_suite_shares(bank_fit["w_spec"][eval_m], {k: bank_fit[k][eval_m] if k.endswith("_h77") else bank_fit[k] for k in bank_fit.files})
    h0_act = m_fit.h0_act.copy()
    eps_boot = (rng.standard_normal((B, L_boot.shape[1])) @ L_boot.T)
    D_boots = h0_act[None, :] + eps_boot  # unclipped parametric bootstrap redraws!

    H0 = m_fit.J0_act.T @ (M_metric @ m_fit.J0_act) + 200.0 * m_fit.F0_kl + 1e-8 * np.eye(m_fit.K)
    H0 = 0.5 * (H0 + H0.T)
    L_H = sla.cholesky(H0 + 1e-9 * np.eye(m_fit.K), lower=True)

    _BOOT_CTX["model"] = m_fit
    _BOOT_CTX["M_metric"] = M_metric
    _BOOT_CTX["L_H"] = L_H
    _BOOT_CTX["D_boots"] = D_boots

    t2_boot_alphas = np.zeros((B, m_fit.K), dtype=np.float64)
    n_workers = min(32, max(1, os.cpu_count() or 1))
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for b_i, a_b, _ in ex.map(_boot_worker, range(B)):
            t2_boot_alphas[b_i] = a_b
    print(f"[assemble_release] Solved B={B} exact Woodbury bootstrap fits in {time.perf_counter()-t0:.1f}s (max |a|={np.linalg.norm(t2_boot_alphas, axis=1).max():.3f})", flush=True)

    # Exact conditional T1 Term-1 covariance & Kish finite-bank covariance in 80-D parameter space
    K = m_fit.K
    nz = wh["n_z"]
    # Map 38 GENIE dials into whitened z' space: dial_jac_raw [16, 38] -> z_wh [nz, 38]
    W_z = wh["W_ortho"][:nz, :nz]
    sd_z = wh["sd_raw"][:nz]
    J_dial_wh = (W_z.T @ (rd["dial_jac"] / sd_z[:, None]))  # [nz, 38]
    J_vis = m_fit.J0_act  # [449, K]
    K_200 = sla.solve(J_vis.T @ (M_metric @ J_vis) + 200.0 * np.eye(K), J_vis.T @ M_metric, assume_a="pos")
    I_minus = np.eye(K) - K_200 @ J_vis

    prior_meta: Dict[str, Any] = {}
    heldin_fam_weights: Optional[np.ndarray] = None
    if getattr(args, "heldin_alphas_npz", ""):
        hp = np.load(args.heldin_alphas_npz, allow_pickle=True)
        a_hi = np.asarray(hp["alphas"], dtype=np.float64)
        fams_hi = [str(x) for x in hp["families"]] if "families" in hp else None
        pr_res = build_structured_prior_cov(
            a_hi,
            n_z=nz,
            dial_to_alpha_z=J_dial_wh,
            weighting=args.prior_weighting,
            families=fams_hi,
            huber_c=args.prior_huber_c,
        )
        Sigma_80 = pr_res.sigma_prior
        if args.local_prior_mode != "global":
            h_obs_key = "target" if "target" in rel else ("h" if "h" in rel else None)
            h_obs_act = np.asarray(rel[h_obs_key][idx_act], dtype=np.float64) if h_obs_key else h0_act
            c_ref_act = np.diag(np.maximum(h0_act * (1.0 - h0_act) / 10000.0, 1e-8))
            p_c_p = 0.5 * (P @ c_ref_act @ P + (P @ c_ref_act @ P).T)
            w_phys_act = sla.pinvh(p_c_p, atol=1e-12, rtol=1e-10) if args.local_prior_mode == "wphys_local_k200" else None
            loc_res = compute_local_data_weighted_t1_cov(
                a_hi, pr_res, K_200, J_vis,
                delta_f_obs=(h_obs_act - h0_act),
                m_wood=M_metric,
                w_phys=w_phys_act,
                mode=args.local_prior_mode,
                min_ess=args.local_min_ess,
                veto_delta_q=args.local_veto_delta_q,
            )
            Sigma_alpha_t1 = loc_res.sigma_alpha_t1
            Sigma_80 = loc_res.sigma_prior_eff
            w_fam_raw = np.asarray(loc_res.posterior_weights, dtype=np.float64)
            mu_fam_center = np.asarray(loc_res.mu_alpha_post, dtype=np.float64)
            n_vetoed = int(np.sum(w_fam_raw <= 1e-12))
            prior_meta = dict(
                weighting=args.prior_weighting, local_mode=args.local_prior_mode,
                n_eff_prior=loc_res.n_eff_prior, n_eff_post=loc_res.n_eff_post,
                temperature=loc_res.temperature,
                veto_delta_q=args.local_veto_delta_q,
                n_zero_weight_or_vetoed=n_vetoed,
            )
        else:
            Sigma_alpha_t1 = I_minus @ Sigma_80 @ I_minus.T
            Sigma_alpha_t1 = 0.5 * (Sigma_alpha_t1 + Sigma_alpha_t1.T)
            w_fam_raw = np.asarray(pr_res.geom_weights.weights, dtype=np.float64)
            mu_fam_center = np.asarray(pr_res.mu, dtype=np.float64)
            prior_meta = dict(
                weighting=args.prior_weighting, local_mode="global",
                length_scale=pr_res.geom_weights.length_scale,
                n_eff_kish=pr_res.geom_weights.n_eff_kish,
            )
        keep_fam = w_fam_raw > 1e-12
        heldin_fam_alphas = a_hi[keep_fam] - mu_fam_center[None, :]
        heldin_fam_weights = w_fam_raw[keep_fam] / float(np.sum(w_fam_raw[keep_fam]))
        print(f"[assemble_release] Built Fisher-geometry prior ({prior_meta})", flush=True)
    else:
        # Structured isotropic+dial fallback when held-in generator bank coordinates are omitted
        C_dial_z = J_dial_wh @ J_dial_wh.T
        C_dial_z = C_dial_z / max(float(np.trace(C_dial_z)) / nz, 1e-12)
        v_z, v_ck = 0.045, 0.015
        Sigma_80 = np.zeros((K, K), dtype=np.float64)
        Sigma_80[:nz, :nz] = v_z * (0.55 * C_dial_z + 0.45 * np.eye(nz))
        Sigma_80[nz:, nz:] = v_ck * np.eye(K - nz)
        Sigma_alpha_t1 = I_minus @ Sigma_80 @ I_minus.T
        Sigma_alpha_t1 = 0.5 * (Sigma_alpha_t1 + Sigma_alpha_t1.T)
        rng_fam = np.random.default_rng(777)
        L_p = sla.cholesky(Sigma_80 + 1e-10 * np.eye(K), lower=True)
        heldin_fam_alphas = (rng_fam.standard_normal((6, K)) @ L_p.T)
        heldin_fam_weights = None
        prior_meta = dict(weighting="dial_iso_fallback", local_mode="global")

    # Exact Kish C_bank on fit-half active bins
    wf_n = bank_fit["w_spec"][fit_m]
    wf_n = wf_n / wf_n.sum()
    B_act = B_mx1_f[idx_act].tocsr()
    den_r = np.asarray(B_row_f @ wf_n, dtype=np.float64)
    den_b = den_r[b2r_f[idx_act]]
    inv_den_b = np.divide(1.0, den_b, out=np.zeros_like(den_b), where=den_b > 0)
    # A_kish[b, i] = w_i * (B_act[b, i] - h0_act[b] * B_row[row(b), i]) / den_b[b]
    # Fast sparse: C_bank = (A_kish @ A_kish.T)
    W_sp = sp.diags(wf_n)
    X_b = sp.diags(inv_den_b) @ (B_act - sp.diags(h0_act) @ B_row_f[b2r_f[idx_act]]) @ W_sp
    C_bank_act = (X_b @ X_b.T).toarray()
    C_bank_act = 0.5 * (C_bank_act + C_bank_act.T)
    Sigma_alpha_bank = K_200 @ C_bank_act @ K_200.T
    Sigma_alpha_bank = 0.5 * (Sigma_alpha_bank + Sigma_alpha_bank.T)

    # Build pure-CPU UQReleaseBundles for BOTH A_fit (0.2-2.5 GeV) and brand-new A_h1 (2.5-3.2 GeV)!
    # Use disjoint eval-half of A_fit as release reference events, and ALL of A_h1 for new-flux release!
    delta_eff_release = float(args.delta_eff)

    bundle_fit = UQReleaseBundle(
        psi_80=psi_80_fit[eval_m],
        w0=bank_fit["w_spec"][eval_m],
        t2_boot_alphas=t2_boot_alphas,
        sigma_alpha_t1=Sigma_alpha_t1,
        sigma_alpha_bank=Sigma_alpha_bank,
        sigma_alpha_prior=Sigma_80,
        heldin_family_alphas=heldin_fam_alphas,
        heldin_family_weights=heldin_fam_weights,
        delta_eff=delta_eff_release,
        beta2=DEFAULT_T1XT2_V25_BETA2_EXPLICIT_LR4,
        eta1=DEFAULT_T1XT2_V25_T1_CORR_SHRINK_ETA1,
        tau0=DEFAULT_T1XT2_V25_T1_ORTHO_FLOOR_TAU0,
        energy_GeV=bank_fit["E"][eval_m],
        cc_mask=bank_fit["cc"][eval_m],
        energy_edges=bank_fit["edg"],
        metadata=dict(window="A_fit", E_range="0.2-2.5 GeV", central_ckpt=str(args.central_ckpt), truth=args.truth, prior=prior_meta),
    )
    bundle_fit.save(out_dir / "uq_release_bundle_A_fit.npz")

    bundle_h1 = UQReleaseBundle(
        psi_80=psi_80_h1[ok_h1],
        w0=bank_h1["w_spec"][ok_h1],
        t2_boot_alphas=t2_boot_alphas,
        sigma_alpha_t1=Sigma_alpha_t1,
        sigma_alpha_bank=Sigma_alpha_bank,
        sigma_alpha_prior=Sigma_80,
        heldin_family_alphas=heldin_fam_alphas,
        heldin_family_weights=heldin_fam_weights,
        delta_eff=delta_eff_release,
        beta2=DEFAULT_T1XT2_V25_BETA2_EXPLICIT_LR4,
        eta1=DEFAULT_T1XT2_V25_T1_CORR_SHRINK_ETA1,
        tau0=DEFAULT_T1XT2_V25_T1_ORTHO_FLOOR_TAU0,
        energy_GeV=bank_h1["E"][ok_h1],
        cc_mask=bank_h1["cc"][ok_h1],
        energy_edges=bank_h1["edg"],
        metadata=dict(window="A_h1", E_range="2.5-3.2 GeV (unseen higher-E flux)", central_ckpt=str(args.central_ckpt), truth=args.truth, prior=prior_meta),
    )
    bundle_h1.save(out_dir / "uq_release_bundle_A_h1.npz")
    print("[assemble_release] Saved pure-CPU release bundles A_fit & A_h1!", flush=True)

    # Compute local Jacobian of 1p0pi >= 1n and CC >= 1 pi0 on eval-half for extreme-universe selection
    def _named_obs_num_den(bank_d, mask_b, su, rid, sel_fn):
        ids = list(bank_d[f"{su}_ids"])
        k = ids.index(rid)
        off_k = int(bank_d[f"{su}_offsets"][k])
        nb_k = int(bank_d[f"{su}_n_bins"][k])
        h_col = bank_d[f"{su}_h77"][mask_b, k]
        den = (h_col >= off_k) & (h_col < off_k + nb_k)
        rel_bin = np.where(den, h_col - off_k, -1)
        sel_bins = set(np.flatnonzero(sel_fn(nb_k)).tolist())
        num = np.isin(rel_bin, list(sel_bins)) & den
        return num.astype(np.float64), den.astype(np.float64)

    n_1p1n, d_1p1n = _named_obs_num_den(bank_fit, eval_m, "cmp", "mockexpcompact_score_focus_onep0pi_nucleon_counts", lambda n: (np.arange(n) % 5) >= 1)
    n_pi0, d_pi0 = _named_obs_num_den(bank_fit, eval_m, "x3", "cc pi0 count", lambda n: np.arange(n) >= 1)
    eb_e, ebv_e, qt_e = bundle_fit._energy_pin_state(bundle_fit.w0, pin_energy=True)
    _, G_2 = bundle_fit._observable_jacobian(
        bundle_fit.w0,
        np.column_stack([n_1p1n, n_pi0]),
        np.column_stack([d_1p1n, d_pi0]),
        eb=eb_e,
        eb_valid=ebv_e,
        q_target=qt_e,
    )  # [2, 80]

    ext_n = select_extreme_universes(t2_boot_alphas, Sigma_alpha_t1, G_2, obs_idx=0, z_sigma_t1=2.0, max_norm_t1=0.65)
    ext_pi0 = select_extreme_universes(t2_boot_alphas, Sigma_alpha_t1, G_2, obs_idx=1, z_sigma_t1=2.0, max_norm_t1=0.65)

    # Save exact gn93-format target files for T2_EXTREME_HI and T2_EXTREME_LO independent neural refits!
    for lbl, b_idx in (("T2_EXTREME_HI", ext_n["t2_hi_idx"]), ("T2_EXTREME_LO", ext_n["t2_lo_idx"])):
        t_dict = {k: rel[k] for k in rel.files}
        t_655 = h_cent_655_fit["mx1"].copy()
        t_655[idx_act] = D_boots[b_idx]
        t_dict["target"] = t_655
        t_dict["bias"] = np.zeros_like(t_655)
        t_dict["target_kind"] = np.asarray(f"jvp_boot_{lbl}")
        t_dict["boot_idx"] = np.int64(b_idx)
        np.savez(out_dir / f"T_BOOT_{lbl}.npz", **t_dict)

    # Build dictionary of all verification universes (T2 extremes + T1 +/-1,2,3 sigma + T1 pi0 +2 sigma!)
    da_1n_2s = ext_n["t1_null_hi_alpha"]
    universes: Dict[str, np.ndarray] = dict(
        CENTRAL=np.zeros(K, dtype=np.float64),
        T2_EXTREME_HI=ext_n["t2_hi_alpha"],
        T2_EXTREME_LO=ext_n["t2_lo_alpha"],
        T1_NULL_1SIG=0.5 * da_1n_2s,
        T1_NULL_HI=da_1n_2s,
        T1_NULL_LO=-da_1n_2s,
        T1_NULL_3SIG=1.5 * da_1n_2s,
        T1_PI0_HI=ext_pi0["t1_null_hi_alpha"],
    )
    np.savez(out_dir / "extreme_universe_alphas.npz", **universes)

    # Evaluate exact JVP predictions for every universe across BOTH A_fit (eval-half) and brand-new A_h1!
    jvp_preds: Dict[str, Any] = {}
    jvp_arrays: Dict[str, np.ndarray] = {}
    for win_tag, bank_d, psi_w, mask_w in (
        ("A_fit", bank_fit, psi_80_fit, eval_m),
        ("A_h1", bank_h1, psi_80_h1, ok_h1),
    ):
        w_base = bank_d["w_spec"][mask_w]
        E_w, cc_w, edg_w = bank_d["E"][mask_w], bank_d["cc"][mask_w], bank_d["edg"]
        nb_e = len(edg_w) - 1
        eb_w = np.clip(np.searchsorted(edg_w, E_w, side="right") - 1, 0, nb_e - 1)
        ebv_w = (w_base > 0) & cc_w
        qt_w = np.bincount(eb_w[ebv_w], weights=w_base[ebv_w], minlength=nb_e)
        qt_w /= max(float(qt_w.sum()), 1e-300)

        ops, smeta = {}, {}
        for su in SUITES:
            ops[su] = build_suite_operator(bank_d[f"{su}_h77"][mask_w], bank_d[f"{su}_offsets"], bank_d[f"{su}_n_bins"])
            smeta[su] = dict(ids=list(bank_d[f"{su}_ids"]), n_bins=bank_d[f"{su}_n_bins"], offsets=bank_d[f"{su}_offsets"])

        jvp_preds[win_tag] = {}
        for uname, da in universes.items():
            wu, kl_u, ess_n, ess_f = reweight_events_exp_tilt(
                psi_w[mask_w], w_base, da, eb=eb_w, eb_valid=ebv_w, q_target=qt_w
            )
            sh_u, sc_u = _eval_all_suite_shares_fast(wu, ops, smeta)
            jvp_preds[win_tag][uname] = dict(
                alpha_norm=float(np.linalg.norm(da)),
                kl_nats=float(kl_u),
                ess_count=float(ess_n),
                ess_frac=float(ess_f),
                scalars_pct={k: 100.0 * float(v) for k, v in sc_u.items()},
            )
            for su in SUITES:
                jvp_arrays[f"{win_tag}__{uname}__{su}_shares"] = sh_u[su]

    (out_dir / "jvp_predictions.json").write_text(json.dumps(jvp_preds, indent=2) + "\n")
    np.savez(out_dir / "jvp_predictions.npz", **jvp_arrays)
    print(f"[assemble_release] DONE in {time.perf_counter()-t0:.1f}s!", flush=True)
    for uname in ("CENTRAL", "T2_EXTREME_HI", "T2_EXTREME_LO", "T1_NULL_HI", "T1_NULL_LO", "T1_PI0_HI", "T1_NULL_3SIG"):
        p_f = jvp_preds["A_fit"][uname]
        p_h = jvp_preds["A_h1"][uname]
        print(
            f"  {uname:14s} | |a|={p_f['alpha_norm']:.3f} ESS(A_fit)={p_f['ess_frac']:.3f} ESS(A_h1)={p_h['ess_frac']:.3f} | "
            f"1p1n={p_f['scalars_pct']['1p0pi_ge1_n']:.2f}% (h1 {p_h['scalars_pct']['1p0pi_ge1_n']:.2f}%) | "
            f"pi0={p_f['scalars_pct']['cc_ge1_pi0']:.2f}%",
            flush=True,
        )


# =============================================================================
# Stage 5: eval_neural_univ (Exact Shifted-Weight OR Independent Refit Fresh Generation!)
# =============================================================================
def stage_eval_neural_univ(args):
    import fast_evgen93
    import fast_score95
    import fast_uq_sampler as FUS

    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    score_out = out_dir / "verify" / f"score_{args.tag}__{args.window_name}.npz"
    meta_out = out_dir / "verify" / f"meta_{args.tag}__{args.window_name}.json"
    score_out.parent.mkdir(parents=True, exist_ok=True)
    if score_out.exists() and meta_out.exists() and not args.overwrite:
        print(f"[eval_neural_univ] REUSE {score_out.name}", flush=True)
        return

    os.environ["SC_ZP_WEIGHTS_FROM"] = args.ckpt
    os.environ["SC_ZP_TRAIN"] = "u"
    os.environ["SC_ZP_LIFT"] = "0"
    ctx, _, _ = FUS.load_uq_model(args.arm_snap, "cuda", fused_inverse=True, gpu_particle_grids=True, fast_c_sample=True)

    # Optionally shift the actual 20.2M weights via exact Delta_alpha -> Delta_theta(Delta_alpha)!
    alpha_norm = 0.0
    if args.alpha_key:
        basis_cands = [out_dir / "tangent_basis_v112.pt", out_dir / "tangent_basis_v80.pt"] + sorted(out_dir.glob("tangent_basis_v*.pt"))
        basis_file = next((p for p in basis_cands if p.exists()), out_dir / "tangent_basis_v112.pt")
        basis = TangentBasis.load(basis_file)
        alphas = np.load(out_dir / "extreme_universe_alphas.npz")
        da = alphas[args.alpha_key].astype(np.float64)
        alpha_norm = float(np.linalg.norm(da))
        apply_alpha_shift_to_model(ctx, basis, da, scale=1.0)
        print(f"[eval_neural_univ] Applied EXACT 20.2M parameter shift for {args.alpha_key} (|a|={alpha_norm:.3f})", flush=True)

    pieces = sorted(args.pieces)
    records = []
    pstats = []
    for piece in pieces:
        res, st = fast_evgen93.generate_piece(
            ctx,
            args.arm_snap,
            piece,
            0,
            int(args.n_draws),
            window=args.window_range,
            chunk=16384,
            score_check="none",
        )
        records.append(res)
        pstats.append(st)

    arrays, dstats = fast_score95.draws_to_arrays(records, check_dup=True)
    summary, timings = fast_score95.score_arrays(
        arrays,
        truth=args.truth,
        window=args.window_name,
        out_npz=score_out,
        targets_dir=args.targets_dir,
        suite_dirs=tuple(args.suites.split(",")),
        model_label=f"{args.tag}_{args.window_name}",
    )
    meta = dict(
        tag=args.tag,
        window_name=args.window_name,
        window_range=args.window_range,
        ckpt=str(args.ckpt),
        alpha_key=args.alpha_key or "",
        alpha_norm=alpha_norm,
        events=int(sum(s["events"] for s in pstats)),
        failed=int(sum(s["failed"] for s in pstats)),
        max_lab_closure_GeV=float(max(s["max_lab_closure_GeV"] for s in pstats)),
        wall_s=round(time.perf_counter() - t0, 2),
        summary=summary,
    )
    meta_out.write_text(json.dumps(meta, indent=2) + "\n")
    print(
        f"[eval_neural_univ] DONE {args.tag} ({args.window_name}) events={meta['events']:,} "
        f"fail={meta['failed']} max_lab={meta['max_lab_closure_GeV']:.2e} GeV in {meta['wall_s']}s",
        flush=True,
    )


# =============================================================================
# Stage 6: summarize (Head-to-Head JVP vs Exact Fresh 20.2M Neural Generation!)
# =============================================================================
def stage_summarize(args):
    out_dir = Path(args.out_dir)
    jvp_json = json.loads((out_dir / "jvp_predictions.json").read_text())
    jvp_npz = np.load(out_dir / "jvp_predictions.npz", allow_pickle=True)
    rel = np.load(args.target_npz, allow_pickle=True)
    idx_act = build_shape_projector(rel["cov"], rel["published"], rel["meas"])["idx_act"]

    def _extract_scalars_from_score(sc_npz) -> Dict[str, float]:
        sh, sm = {}, {}
        for su in SUITES:
            sh[su] = sc_npz[f"{su}_shares"].astype(np.float64)
            nb = sc_npz[f"{su}_n_bins"].astype(int)
            offs = np.zeros(len(nb), dtype=int)
            offs[1:] = np.cumsum(nb[:-1])
            sm[su] = dict(ids=list(sc_npz[f"{su}_ids"]), n_bins=nb, offsets=offs)
        return {k: 100.0 * float(v) for k, v in extract_named_scalars_from_shares(sh, sm).items()}

    # Load exact neural central baseline for A_fit and A_h1
    cent_scores = {}
    for wn in ("A_fit", "A_h1"):
        p_c = out_dir / "verify" / f"score_CENTRAL__{wn}.npz"
        if not p_c.exists():
            p_c = out_dir / f"score_central_bank_{wn}.npz"
        cent_scores[wn] = np.load(p_c, allow_pickle=True)

    rows = []
    detailed: Dict[str, Any] = {}
    for meta_p in sorted((out_dir / "verify").glob("meta_*__*.json")):
        meta = json.loads(meta_p.read_text())
        tag = meta["tag"]
        wn = meta["window_name"]
        sc_p = out_dir / "verify" / f"score_{tag}__{wn}.npz"
        if not sc_p.exists() or tag not in jvp_json.get(wn, {}):
            continue
        sc_ex = np.load(sc_p, allow_pickle=True)
        sc_c = cent_scores[wn]
        ex_scal = _extract_scalars_from_score(sc_ex)
        c_scal = _extract_scalars_from_score(sc_c)
        jvp_scal = jvp_json[wn][tag]["scalars_pct"]
        jvp_c_scal = jvp_json[wn]["CENTRAL"]["scalars_pct"]

        # Compare shifts Delta_pred (JVP - JVP_central) vs Delta_exact (Exact - Exact_central)
        # AND raw shares across all 4 suites + 7 prompt scalars!
        d_jvp_7 = np.array([jvp_scal[k] - jvp_c_scal[k] for k in PROMPT_7])
        d_ex_7 = np.array([ex_scal[k] - c_scal[k] for k in PROMPT_7])
        raw_jvp_7 = np.array([jvp_scal[k] for k in PROMPT_7])
        raw_ex_7 = np.array([ex_scal[k] for k in PROMPT_7])

        # Suite-level bin comparison (pp)
        suite_metrics = {}
        for su in SUITES:
            j_sh = 100.0 * jvp_npz[f"{wn}__{tag}__{su}_shares"]
            jc_sh = 100.0 * jvp_npz[f"{wn}__CENTRAL__{su}_shares"]
            e_sh = 100.0 * sc_ex[f"{su}_shares"].astype(np.float64)
            ec_sh = 100.0 * sc_c[f"{su}_shares"].astype(np.float64)
            dj = j_sh - jc_sh
            de = e_sh - ec_sh
            sl = idx_act if su == "mx1" else np.arange(len(j_sh))
            r_shift = float(np.corrcoef(dj[sl], de[sl])[0, 1]) if (np.std(dj[sl]) > 1e-9 and np.std(de[sl]) > 1e-9) else float("nan")
            suite_metrics[su] = dict(
                shift_rmse_pp=float(np.sqrt(np.mean((dj[sl] - de[sl]) ** 2))),
                shift_max_abs_pp=float(np.max(np.abs(dj[sl] - de[sl]))),
                exact_shift_rms_pp=float(np.sqrt(np.mean(de[sl] ** 2))),
                jvp_shift_rms_pp=float(np.sqrt(np.mean(dj[sl] ** 2))),
                shift_corr_r=r_shift,
                raw_rmse_pp=float(np.sqrt(np.mean((j_sh[sl] - e_sh[sl]) ** 2))),
            )

        rec = dict(
            tag=tag,
            window=wn,
            mode="independent_gn93_refit" if not meta["alpha_key"] and tag != "CENTRAL" else ("central_anchor" if tag == "CENTRAL" else "exact_shifted_20M_weights"),
            alpha_norm=float(jvp_json[wn][tag]["alpha_norm"]),
            kl_nats=float(jvp_json[wn][tag]["kl_nats"]),
            ess_frac=float(jvp_json[wn][tag]["ess_frac"]),
            events=int(meta["events"]),
            max_lab_closure_GeV=float(meta["max_lab_closure_GeV"]),
            prompt7_shift_rmse_pp=float(np.sqrt(np.mean((d_jvp_7 - d_ex_7) ** 2))),
            prompt7_shift_max_pp=float(np.max(np.abs(d_jvp_7 - d_ex_7))),
            prompt7_raw_rmse_pp=float(np.sqrt(np.mean((raw_jvp_7 - raw_ex_7) ** 2))),
            prompt7_shift_corr_r=float(np.corrcoef(d_jvp_7, d_ex_7)[0, 1]) if (np.std(d_jvp_7) > 1e-9 and np.std(d_ex_7) > 1e-9) else float("nan"),
            jvp_shift_7={k: round(float(jvp_scal[k] - jvp_c_scal[k]), 3) for k in PROMPT_7},
            exact_shift_7={k: round(float(ex_scal[k] - c_scal[k]), 3) for k in PROMPT_7},
            jvp_raw_7={k: round(float(jvp_scal[k]), 3) for k in PROMPT_7},
            exact_raw_7={k: round(float(ex_scal[k]), 3) for k in PROMPT_7},
            suites=suite_metrics,
        )
        rows.append(rec)
        detailed[f"{wn}__{tag}"] = rec

    report = dict(
        schema="uq-jvp-verification-certificate-v1",
        truth=args.truth,
        central_ckpt=str(args.central_ckpt),
        rows=rows,
        by_key=detailed,
    )
    out_p = out_dir / "VERIFICATION_REPORT.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n=== COMMUNITY TRUST VERIFICATION CERTIFICATE ({out_p}) ===", flush=True)
    for r in rows:
        print(
            f"  [{r['window']:5s}] {r['tag']:14s} ({r['mode'][:12]:12s}) | |a|={r['alpha_norm']:.2f} KL={r['kl_nats']:.3f} ESS={r['ess_frac']:.3f} | "
            f"7-scalar dRMSE={r['prompt7_shift_rmse_pp']:.2f}pp r={r['prompt7_shift_corr_r']:.3f} | "
            f"cmp dRMSE={r['suites']['cmp']['shift_rmse_pp']:.2f}pp r={r['suites']['cmp']['shift_corr_r']:.3f} | "
            f"mx1 dRMS={r['suites']['mx1']['exact_shift_rms_pp']:.2f}pp",
            flush=True,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=("compile_suites", "discover_basis", "eval_jvp_shard", "assemble_release", "eval_neural_univ", "summarize"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--pool-dir", default="")
    ap.add_argument("--arm-snap", default="")
    ap.add_argument("--central-ckpt", default="")
    ap.add_argument("--target-npz", default="")
    ap.add_argument("--targets-dir", default="${NUTMEG_WORK_DIR:-.}/runs/zprime_front_e/fz/targets")
    ap.add_argument("--suites", default="${NUTMEG_WORK_DIR:-.}/runs/test95_coverage_prep/suites/mx1,${NUTMEG_WORK_DIR:-.}/runs/test95_coverage_prep/suites/cmp")
    ap.add_argument("--truth", default="NUWRO25h")
    ap.add_argument("--n-c", type=int, default=DEFAULT_TANGENT_N_C)
    ap.add_argument("--n-k", type=int, default=DEFAULT_TANGENT_N_K)
    ap.add_argument("--basis-recipe", default=DEFAULT_TANGENT_BASIS_RECIPE, choices=SUPPORTED_TANGENT_BASIS_RECIPES)
    ap.add_argument("--sub-per-file", type=int, default=4096)
    ap.add_argument("--chunk", type=int, default=4096)
    ap.add_argument("--cohort-idx", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=128)
    ap.add_argument("--delta-eff", type=float, default=3.80)
    ap.add_argument("--heldin-alphas-npz", default="")
    ap.add_argument("--prior-weighting", default=DEFAULT_PRIOR_WEIGHTING)
    ap.add_argument("--prior-huber-c", type=float, default=None)
    ap.add_argument("--local-prior-mode", default="global", choices=("global", "bma_mog_k200", "wphys_local_k200"))
    ap.add_argument("--local-min-ess", type=float, default=DEFAULT_LOCAL_MIN_ESS)
    ap.add_argument("--local-veto-delta-q", type=float, default=DEFAULT_LOCAL_VETO_DELTA_Q)
    # Stage 5 args
    ap.add_argument("--tag", default="")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--alpha-key", default="")
    ap.add_argument("--window-name", default="A_fit")
    ap.add_argument("--window-range", default="0.2:2.5")
    ap.add_argument("--n-draws", type=int, default=22)
    ap.add_argument("--pieces", nargs="*", default=[])
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    dispatch = dict(
        compile_suites=stage_compile_suites,
        discover_basis=stage_discover_basis,
        eval_jvp_shard=stage_eval_jvp_shard,
        assemble_release=stage_assemble_release,
        eval_neural_univ=stage_eval_neural_univ,
        summarize=stage_summarize,
    )
    dispatch[args.stage](args)


if __name__ == "__main__":
    main()
