"""Layer A1 persistent single-process multi-cohort evaluator (fast drop-in for evgen93 + dup93 + h5_77 + score95).

Loads G4m2 + V12 + optional full weights / LoRA adapter ONCE and iterates over all cohort pieces,
with qualified fused FP64 K91 inverse kernels, exact KV-cached active-compacted C sampler,
GPU-cached OpenRemnant completion, strided vm91 sync, verified validation gate, and direct in-memory fast_score95.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import fast_uq_sampler as FUS


def _pad_slots(x: torch.Tensor, M: int) -> torch.Tensor:
    if x.shape[1] >= M:
        return x
    pad_shape = (x.shape[0], M - x.shape[1]) + tuple(x.shape[2:])
    return torch.cat([x, torch.zeros(pad_shape, dtype=x.dtype, device=x.device)], dim=1)


def generate_piece(
    ctx,
    arm: str,
    piece: str,
    da: int,
    db: int,
    *,
    window: str = "",
    rows_limit: int = 0,
    chunk: int = 16384,
    score_check: str = "none",
) -> tuple[dict, dict]:
    """Generate draws [da, db) for one cohort piece using an already-loaded ctx."""
    import fixed93

    t0 = time.perf_counter()
    piece_id = int(os.path.basename(piece).split("_")[1]) // 8192
    win_id = int(round(float(window.split(":")[0]) * 100)) + 1 if window else 0

    P = torch.load(piece, map_location="cpu", weights_only=False)
    ok = P["true_ok"] & P["v12_ok_s11"] & P["v12_ok_s22"]
    N0 = len(P["W"])
    T = {k: v[ok] for k, v in P.items() if torch.is_tensor(v) and v.ndim and len(v) == N0}
    if rows_limit:
        T = {k: v[:rows_limit] for k, v in T.items()}
    T["p"] = T["p_true"]
    if window:
        lo, hi = (float(x) for x in window.split(":"))
        e = T["initial_p4"][:, 0, 0].double()
        T = {k: v[(e >= lo) & (e < hi)] for k, v in T.items()}

    N, D = len(T["W"]), db - da
    max_cm_close = 0.0
    max_lab_close = 0.0
    score_check_rejected = 0
    sampler_fail_count = 0

    def block(rows, sd_):
        nonlocal max_cm_close, max_lab_close, score_check_rejected, sampler_fail_count
        n = len(rows["W"])
        with torch.no_grad():
            o = fixed93.sample_fixed(ctx, rows, sd_) if window else ctx.sample(rows, sd_)
        k = o["k"]
        M = k["slot_mask"].shape[1] if k is not None else 1
        lab = torch.zeros(n, M, 4, dtype=torch.float32)
        pdg = torch.zeros(n, M, dtype=torch.int64)
        mask = torch.zeros(n, M, dtype=torch.bool)
        ip4 = rows["initial_p4"].float().clone().cpu()
        fail = torch.ones(n, dtype=torch.bool)
        s = torch.full((n,), float("nan"), dtype=torch.float64)
        if k is not None and k["scored_rows"] is not None:
            src = o["source_indices"].cpu()
            good = ~k["fail"].cpu()
            sampler_fail_count += int(k["fail"].sum().item()) + int(o["c"]["dead"].sum().item())
            v = k["valid"].cpu()
            if score_check == "full":
                with torch.no_grad():
                    sv = ctx.score(k["scored_rows"])["valid"].cpu()
                score_check_rejected += int((~sv).sum().item())
                okv = torch.zeros(len(src), dtype=torch.bool)
                okv[v[sv]] = True
                good &= okv
            elif score_check == "geometry":
                with torch.no_grad():
                    sv = FUS.lightweight_geometry_check(ctx, k["scored_rows"]).cpu()
                score_check_rejected += int((~sv).sum().item())
                okv = torch.zeros(len(src), dtype=torch.bool)
                okv[v[sv]] = True
                good &= okv
            elif score_check == "none":
                pass
            else:
                raise ValueError(f"Unknown score_check={score_check!r}")

            if bool(good.any()):
                cm_cl = float(k["closure_max_abs_GeV"].cpu()[good].max().item())
                lab_cl = float(k["lab_closure_max_abs_GeV"].cpu()[good].max().item())
                if cm_cl > max_cm_close:
                    max_cm_close = cm_cl
                if lab_cl > max_lab_close:
                    max_lab_close = lab_cl
            rr = src[good]
            lab[rr] = k["p4_lab"].cpu()[good].float()
            pdg[rr] = k["pdg"].cpu()[good].long()
            mask[rr] = k["slot_mask"].cpu()[good]
            ip4[rr] = k["input_p4"].cpu()[good].float()
            fail[rr] = False
            if o["c"]["s"].shape[0] == n:
                s[src] = o["c"]["s"].double().cpu()[src]
        return lab, pdg, mask, ip4, fail, s

    per = []
    nfail = 0
    tile = max(1, chunk // max(N, 1)) if window else 1
    if tile > 1:
        for g0 in range(da, db, tile):
            ds = list(range(g0, min(g0 + tile, db)))
            rows = {k_: v.repeat(len(ds), *([1] * (v.ndim - 1))) for k_, v in T.items()}
            sd_ = 931000000 + 4099 * g0 + 7919 * piece_id + 104729 * win_id + 524287
            out_ = block(rows, sd_)
            for j in range(len(ds)):
                per.append(tuple(x[j * N : (j + 1) * N] for x in out_))
                nfail += int(per[-1][4].sum())
    else:
        for d in range(da, db):
            parts = []
            for ci, s0 in enumerate(range(0, N, chunk)):
                rows = {k_: v[s0 : s0 + chunk] for k_, v in T.items()}
                parts.append(block(rows, 931000000 + 4099 * d + 17 * ci + 7919 * piece_id + 104729 * win_id))
            M = max(x[0].shape[1] for x in parts)
            per.append(tuple(torch.cat([_pad_slots(x[i], M) if i < 3 else x[i] for x in parts]) for i in range(6)))
            nfail += int(per[-1][4].sum())

    M = max(p[0].shape[1] for p in per)
    res = dict(
        model="G4",
        arm=os.path.basename(arm),
        piece=piece,
        draws=(da, db),
        free_s=not window,
        window=window,
        lab_model=torch.stack([_pad_slots(p[0], M) for p in per]),
        pdg_model=torch.stack([_pad_slots(p[1], M) for p in per]),
        mask_model=torch.stack([_pad_slots(p[2], M) for p in per]),
        initial_p4_model=torch.stack([p[3] for p in per]),
        fail_model=torch.stack([p[4] for p in per]),
        s_model=torch.stack([p[5] for p in per]),
    )
    import dup93

    lab_, msk_, fl_ = res["lab_model"], res["mask_model"], res["fail_model"]
    kp_ = ~fl_.reshape(-1)
    dd = dup93.distinct(dup93.row_hash(lab_.reshape(-1, *lab_.shape[2:])[kp_], msk_.reshape(-1, msk_.shape[-1])[kp_]))
    res["distinct"] = dd
    if dd["fraction"] < dup93.MIN_DISTINCT:
        raise RuntimeError(f"fast_evgen93: only {dd['distinct']} distinct of {dd['rows']} draws in {piece}")

    piece_stats = dict(
        piece=os.path.basename(piece),
        draws=D,
        rows=N,
        events=int(kp_.sum().item()),
        failed=int(nfail),
        sampler_fail=int(sampler_fail_count),
        score_check_rejected=int(score_check_rejected),
        max_cm_closure_GeV=max_cm_close,
        max_lab_closure_GeV=max_lab_close,
        tile=int(tile),
        seconds=round(time.perf_counter() - t0, 3),
    )
    return res, piece_stats


def main(argv=None):
    t_all = time.perf_counter()
    ap = argparse.ArgumentParser(description="Persistent multi-cohort fast evgen93 + optional in-memory fast_score95")
    ap.add_argument("arm")
    ap.add_argument("outdir")
    ap.add_argument("da", type=int)
    ap.add_argument("db", type=int)
    ap.add_argument("--pieces", nargs="+", required=True)
    ap.add_argument("--device", default=os.environ.get("T29_DEVICE", "cuda"))
    ap.add_argument("--rows", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=int(os.environ.get("FAST_UQ_EVAL_CHUNK", "16384")))
    ap.add_argument("--window", default="")
    ap.add_argument("--score-check", choices=("none", "geometry", "full"), default=os.environ.get("FAST_UQ_SCORE_CHECK", "none"))
    ap.add_argument("--no-fused-inverse", action="store_true")
    ap.add_argument("--no-gpu-particle-grids", action="store_true")
    ap.add_argument("--no-fast-c-sample", action="store_true")
    ap.add_argument("--vm-sync-stride", type=int, default=None)
    ap.add_argument("--merge-lora", action="store_true")
    ap.add_argument("--no-merge-lora", action="store_true")
    ap.add_argument("--count-kernels", action="store_true")
    ap.add_argument("--no-save-pt", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    # Optional direct in-memory scoring via fast_score95
    ap.add_argument("--score-truth", default=None)
    ap.add_argument("--score-window", default=None)
    ap.add_argument("--score-out", default=None)
    ap.add_argument("--model-label", default=None)
    ap.add_argument("--targets", default="${NUTMEG_WORK_DIR:-.}/runs/zprime_front_e/fz/targets")
    ap.add_argument(
        "--suites",
        default="${NUTMEG_WORK_DIR:-.}/runs/test95_coverage_prep/suites/mx1,"
        "${NUTMEG_WORK_DIR:-.}/runs/test95_coverage_prep/suites/cmp",
    )
    ap.add_argument("--timing-out", default=None)
    a = ap.parse_args(argv)

    os.makedirs(a.outdir, exist_ok=True)
    merge_lora = True if a.merge_lora else (False if a.no_merge_lora else None)
    fused_inv = False if a.no_fused_inverse else None
    gpu_pg = False if a.no_gpu_particle_grids else None
    fast_c = False if a.no_fast_c_sample else None

    if str(a.device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    t_load0 = time.perf_counter()
    ctx, info, rt_meta = FUS.load_uq_model(
        a.arm,
        a.device,
        fused_inverse=fused_inv,
        vm_sync_stride=a.vm_sync_stride,
        gpu_particle_grids=gpu_pg,
        fast_c_sample=fast_c,
        merge_lora=merge_lora,
        count_kernels=a.count_kernels,
    )
    t_load1 = time.perf_counter()

    records = []
    piece_stats_all = []
    save_s = 0.0
    t_gen0 = time.perf_counter()
    for piece in a.pieces:
        stem = os.path.basename(piece)[:-3] + ("_w" + a.window.replace(":", "_") if a.window else "")
        out = os.path.join(a.outdir, f"{stem}__d{a.da:03d}_{a.db:03d}.pt")
        if os.path.exists(out) and not a.overwrite:
            print("exists", out, flush=True)
            if a.score_out:
                records.append(torch.load(out, map_location="cpu", weights_only=False))
            continue
        res, pstat = generate_piece(
            ctx,
            a.arm,
            piece,
            a.da,
            a.db,
            window=a.window,
            rows_limit=a.rows,
            chunk=a.chunk,
            score_check=a.score_check,
        )
        piece_stats_all.append(pstat)
        if not a.no_save_pt:
            ts0 = time.perf_counter()
            torch.save(res, out + ".tmp")
            os.replace(out + ".tmp", out)
            save_s += time.perf_counter() - ts0
            print(
                "saved",
                out,
                "draws",
                pstat["draws"],
                "rows",
                pstat["rows"],
                "failed",
                pstat["failed"],
                "seconds",
                pstat["seconds"],
                flush=True,
            )
        if a.score_out:
            records.append(res)
    if str(a.device).startswith("cuda"):
        torch.cuda.synchronize()
    t_gen1 = time.perf_counter()
    peak_alloc_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if str(a.device).startswith("cuda") else 0.0
    peak_res_mb = torch.cuda.max_memory_reserved() / (1024 ** 2) if str(a.device).startswith("cuda") else 0.0

    score_summary = None
    score_timings = None
    draw_stats = None
    if a.score_out:
        assert a.score_truth and a.score_window, "--score-out requires --score-truth and --score-window"
        import fast_score95

        t_sc0 = time.perf_counter()
        arrays, draw_stats = fast_score95.draws_to_arrays(records, check_dup=True)
        t_sc1 = time.perf_counter()
        suite_dirs = tuple(a.suites.split(","))
        score_summary, score_timings = fast_score95.score_arrays(
            arrays,
            truth=a.score_truth,
            window=a.score_window,
            out_npz=a.score_out,
            targets_dir=a.targets,
            suite_dirs=suite_dirs,
            model_label=a.model_label or a.outdir,
        )
        score_timings["assemble_and_dup_s"] = round(t_sc1 - t_sc0, 3)
        score_timings["total_score_s"] = round(time.perf_counter() - t_sc0, 3)
        print(json.dumps(score_summary), flush=True)

    total_events = sum(p["events"] for p in piece_stats_all)
    total_failed = sum(p["failed"] for p in piece_stats_all)
    gpu_draw_s = (t_gen1 - t_gen0) - save_s
    total_wall = time.perf_counter() - t_all
    report = dict(
        model_load_s=round(t_load1 - t_load0, 3),
        gpu_draw_s=round(gpu_draw_s, 3),
        save_pt_s=round(save_s, 3),
        score_s=score_timings["total_score_s"] if score_timings else 0.0,
        total_s=round(total_wall, 3),
        events=total_events,
        failed=total_failed,
        events_per_s_gpu=round(total_events / max(gpu_draw_s, 1e-9), 1),
        events_per_s_e2e=round(total_events / max(total_wall, 1e-9), 1),
        max_cm_closure_GeV=max((p["max_cm_closure_GeV"] for p in piece_stats_all), default=0.0),
        max_lab_closure_GeV=max((p["max_lab_closure_GeV"] for p in piece_stats_all), default=0.0),
        peak_vram_alloc_MiB=round(peak_alloc_mb, 1),
        peak_vram_reserved_MiB=round(peak_res_mb, 1),
        chunk=a.chunk,
        score_check=a.score_check,
        runtime=dict(
            fused_inverse=rt_meta["fused_inverse"],
            open_remnant_fast_completion=rt_meta["open_remnant_fast_completion"],
            gpu_particle_grids=rt_meta["gpu_particle_grids"],
            fast_c_sample=rt_meta["fast_c_sample"],
            vm_sync_stride=rt_meta["vm_sync_stride"],
            merge_lora=rt_meta["merge_lora"],
            merged_lora_modules=rt_meta["merged_lora_modules"],
            inverse_kernel_launches=dict(rt_meta["inverse_counter"]),
            completion_calls=dict(rt_meta["completion_counter"]),
        ),
        score_summary=score_summary,
        score_timings=score_timings,
        draw_stats=draw_stats,
        pieces=piece_stats_all,
    )
    if a.timing_out:
        Path(a.timing_out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.timing_out).write_text(json.dumps(report, indent=2) + "\n")
    print(
        "FAST_EVGEN93_DONE",
        json.dumps({k: v for k, v in report.items() if k != "pieces"}),
        flush=True,
    )


if __name__ == "__main__":
    main()
