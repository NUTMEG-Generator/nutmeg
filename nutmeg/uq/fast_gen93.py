"""Layer A1 persistent single-process pool generator (fast drop-in for gen93 + optional in-memory h77/h90 columns).

Loads G4m2 + V12 + optional full weights / LoRA adapter ONCE and generates all (piece, stratum) pool tables,
keeping exact gen93 seeds, exact lp0 = -ctx.score(sc)['joint_nll'], exact dup93 distinct check, and exact schema.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import fast_uq_sampler as FUS


def features(scored, lab, pdg, mask, ip4):
    """Exact match to gen93.features."""
    n = len(pdg)
    a = torch.arange(n)
    ls = scored["lep_slot"].long().cpu()
    lp = pdg[a, ls]
    ap = lp.abs()
    assert bool(((ap >= 11) & (ap <= 16)).all()), "lep_slot is not a lepton in some rows"
    k = ip4[:, 0].double()
    l = lab[a, ls].double()
    q4 = k - l
    apdg = pdg.abs()
    return dict(
        r93_E=k[:, 0],
        r93_q=q4[:, 1:].norm(dim=-1),
        r93_w=q4[:, 0],
        r93_npi=(mask & ((apdg == 211) | (pdg == 111))).sum(1).to(torch.int16),
        r93_np=(mask & (pdg == 2212)).sum(1).to(torch.int16),
        r93_cur=(ap % 2 == 0).to(torch.int8),
    )


def _pad_width_28_if_needed(rows: dict, padfills_path: str) -> bool:
    """Auto-pad slot width 28 -> 29 with zero/False fill to prevent col93 ambiguous-padding refusal."""
    if rows["slot_mask"].shape[1] != 28:
        return False
    fills = json.loads(Path(padfills_path).read_text())
    for key, val in list(rows.items()):
        if not torch.is_tensor(val) or val.ndim < 2 or val.shape[1] != 28:
            continue
        fill = fills.get(key, 0 if val.dtype != torch.bool else False)
        pad_shape = (val.shape[0], 1) + tuple(val.shape[2:])
        extra = torch.full(pad_shape, fill, dtype=val.dtype)
        rows[key] = torch.cat([val, extra], dim=1)
    return True


def _attach_pool_columns_in_memory(rows: dict, lab_dict: dict, fit_dir: str, hold_dir: str):
    """Compute h77 (hfA_fit_mx1) and h90 (hfA_h1_cmp) directly in memory via fast_score95 vectorized mockexp."""
    import fast_score95

    pdg = lab_dict["pdg"].numpy()
    mask = lab_dict["mask"].numpy()
    p4 = lab_dict["lab"].double().numpy()
    ip = lab_dict["initial_p4"].numpy().astype(np.float32)
    fpdg, fmask, fp4_f32, rem = fast_score95.split_remnant(pdg, mask, p4)
    n = len(fpdg)
    arrays = dict(
        initial_pdg=np.tile(fast_score95.INIT_PDG, (n, 1)),
        initial_mask=np.ones((n, 2), dtype=np.bool_),
        initial_p4=ip.astype(np.float64),
        final_pdg=fpdg,
        final_mask=fmask,
        final_p4=fp4_f32.astype(np.float64),
        w=np.ones(n, dtype=np.float64),
        total_xsec_weight=np.full(n, np.nan, dtype=np.float64),
        remnant_fields=rem,
    )
    cols = fast_score95.compile_mock_suites(arrays, (fit_dir, hold_dir), use_vectorized=True)
    for key, su, sdir in (("h77", "mx1", fit_dir), ("h90", "cmp", hold_dir)):
        z = cols[su]
        h = torch.from_numpy(z["h77"].astype(np.int32))
        assert h.shape[1] != rows["slot_mask"].shape[1], "column width equals slot width (ambiguous padding)"
        rows[key] = h
        rows.setdefault("meta", {})[key] = dict(
            inc=f"in_memory:{sdir}",
            measurements=[str(x) for x in z["meas_ids"]],
            features=int(z["target"].size),
        )


def generate_pool_table(
    ctx,
    arm: str,
    piece: str,
    outdir: str,
    da: int,
    db: int,
    *,
    window: str = "",
    stratum: int = -1,
    rows_limit: int = 0,
    chunk: int = 8192,
    overwrite: bool = False,
    build_columns: bool = False,
    fit_dir: str = "${NUTMEG_WORK_DIR:-.}/runs/test93_g4_solver_born/targets/hfA_fit_mx1",
    hold_dir: str = "${NUTMEG_WORK_DIR:-.}/runs/test93_g4_solver_born/targets/hfA_h1_cmp",
    padfills_path: str = "/srv/runs/t2_lora_20261127/tree/fz2/padfills_zero.json",
) -> dict:
    import dup93
    import fixed93
    from gn93 import pad_rows

    stem = os.path.basename(piece)[:-3] + (f"_w{stratum}" if window else "")
    piece_id = int(os.path.basename(piece).split("_")[1]) // 8192
    out = os.path.join(outdir, f"{stem}__d{da:03d}_{db:03d}.pt")
    if os.path.exists(out) and not overwrite:
        print("exists", out, flush=True)
        return dict(out=out, skipped=True)

    t0 = time.perf_counter()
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
    rep = 1
    if window and 0 < len(T["W"]) < chunk:
        rep = chunk // len(T["W"])
        n1 = len(T["W"])
        T = {k: v.repeat(rep, *([1] * (v.ndim - 1))) for k, v in T.items()}
        T["tile93"] = torch.arange(rep).repeat_interleave(n1)

    n = len(T["W"])
    parts, labs = [], []
    stats = dict(
        arm=arm,
        piece=piece,
        draws=[da, db],
        template_rows=n,
        tiles=rep,
        window=window,
        stratum=stratum,
        attempts=0,
        sampler_fail=0,
        score_invalid=0,
        kept=0,
    )
    t_sample_s = 0.0
    t_score_s = 0.0
    for d in range(da, db):
        for ci, s in enumerate(range(0, n, chunk)):
            rows = {k: v[s : s + chunk] for k, v in T.items()}
            seed = 930000000 + 4099 * d + 17 * ci + 7919 * piece_id + 104729 * (stratum + 1)
            ts0 = time.perf_counter()
            with torch.no_grad():
                o = fixed93.sample_fixed(ctx, rows, seed) if window else ctx.sample(rows, seed)
            t_sample_s += time.perf_counter() - ts0
            stats["attempts"] += len(rows["W"])
            k = o["k"]
            if k is None or k["scored_rows"] is None:
                continue
            v = k["valid"]
            stats["sampler_fail"] += int(k["fail"].sum()) + int(o["c"]["dead"].sum())
            sc = k["scored_rows"]
            tsc0 = time.perf_counter()
            with torch.no_grad():
                r = ctx.score(sc)
            t_score_s += time.perf_counter() - tsc0
            keep = r["valid"].cpu()
            stats["score_invalid"] += int((~keep).sum())
            src = o["source_indices"][v].cpu()[keep]
            cpu = {kk: vv.detach().cpu()[keep] for kk, vv in sc.items() if torch.is_tensor(vv) and vv.ndim and vv.shape[0] == len(keep)}
            lab = k["p4_lab"][v].detach().cpu()[keep]
            pdg = k["pdg"][v].detach().cpu()[keep]
            mask = k["slot_mask"][v].detach().cpu()[keep]
            ip4 = k["input_p4"][v].detach().cpu()[keep]
            cpu.update(features(cpu, lab, pdg, mask, ip4))
            tl = rows["tile93"].cpu()[src].long() if "tile93" in rows else torch.zeros(len(src), dtype=torch.long)
            cpu["source_row_id"] = (
                (2 ** 40 + 2 ** 20 * (d * rep + tl) + rows["row"].cpu()[src].long()).long()
                if "row" in rows
                else (2 ** 40 + 2 ** 20 * d + s + src).long()
            )
            cpu["lp0"] = -r["joint_nll"].detach().cpu()[keep]
            cpu["r93_stratum"] = torch.full((int(keep.sum()),), stratum, dtype=torch.int8)
            parts.append(cpu)
            labs.append(dict(lab=lab.float(), pdg=pdg.long(), mask=mask.bool(), initial_p4=ip4.float()))
            stats["kept"] += int(keep.sum())

    rows_out = pad_rows(parts)
    L_out = pad_rows(labs)
    dd = dup93.distinct(dup93.row_hash(rows_out["p"], rows_out["slot_mask"], rows_out["lp0"]))
    stats["distinct"] = dd
    rows_out["meta"] = dict(stats)
    if dd["fraction"] < dup93.MIN_DISTINCT:
        torch.save(rows_out, out + ".DUPLICATES")
        raise SystemExit(f"fast_gen93: only {dd['distinct']} distinct of {dd['rows']} rows")

    t_col_s = 0.0
    if build_columns:
        tc0 = time.perf_counter()
        padded28 = _pad_width_28_if_needed(rows_out, padfills_path)
        _attach_pool_columns_in_memory(rows_out, L_out, fit_dir, hold_dir)
        t_col_s = time.perf_counter() - tc0
        stats["auto_padded_28_to_29"] = padded28

    torch.save(rows_out, out + ".tmp")
    os.replace(out + ".tmp", out)
    lab_out = out[:-3] + ".lab.pt"
    torch.save(L_out, lab_out + ".tmp")
    os.replace(lab_out + ".tmp", lab_out)
    stats["seconds"] = round(time.perf_counter() - t0, 2)
    stats["sample_s"] = round(t_sample_s, 2)
    stats["score_s"] = round(t_score_s, 2)
    stats["col_s"] = round(t_col_s, 2)
    print("fast_gen93", json.dumps(stats), flush=True)
    return stats


def main(argv=None):
    t_all = time.perf_counter()
    ap = argparse.ArgumentParser(description="Persistent multi-table fast gen93 pool generator")
    ap.add_argument("arm")
    ap.add_argument("outdir")
    ap.add_argument("--pieces", nargs="+", required=True)
    ap.add_argument(
        "--strata",
        nargs="+",
        default=["0.2:1.6:0:6", "1.6:2.5:1:6", "2.5:3.2:2:6", "3.2:4.0:3:6", "4.0:9.0:4:8"],
        help="List of lo:hi:stratum:nd specs (exact pool.sh layout)",
    )
    ap.add_argument("--device", default=os.environ.get("T29_DEVICE", "cuda"))
    ap.add_argument("--rows", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=int(os.environ.get("FAST_UQ_POOL_CHUNK", "8192")))
    ap.add_argument("--no-fused-inverse", action="store_true")
    ap.add_argument("--no-gpu-particle-grids", action="store_true")
    ap.add_argument("--no-fast-c-sample", action="store_true")
    ap.add_argument("--vm-sync-stride", type=int, default=None)
    ap.add_argument("--merge-lora", action="store_true")
    ap.add_argument("--no-merge-lora", action="store_true")
    ap.add_argument("--build-columns", action="store_true")
    ap.add_argument("--fit-dir", default="${NUTMEG_WORK_DIR:-.}/runs/test93_g4_solver_born/targets/hfA_fit_mx1")
    ap.add_argument("--hold-dir", default="${NUTMEG_WORK_DIR:-.}/runs/test93_g4_solver_born/targets/hfA_h1_cmp")
    ap.add_argument("--padfills", default="${NUTMEG_WORK_DIR:-.}/runs/t2_pilot/tree/fz2/padfills_zero.json")
    ap.add_argument("--overwrite", action="store_true")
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
    )
    t_load1 = time.perf_counter()

    tables = []
    for piece in a.pieces:
        for spec in a.strata:
            lo, hi, s_str, nd_str = spec.split(":")
            tables.append(
                generate_pool_table(
                    ctx,
                    a.arm,
                    piece,
                    a.outdir,
                    0,
                    int(nd_str),
                    window=f"{lo}:{hi}",
                    stratum=int(s_str),
                    rows_limit=a.rows,
                    chunk=a.chunk,
                    overwrite=a.overwrite,
                    build_columns=a.build_columns,
                    fit_dir=a.fit_dir,
                    hold_dir=a.hold_dir,
                    padfills_path=a.padfills,
                )
            )

    if str(a.device).startswith("cuda"):
        torch.cuda.synchronize()
    total_s = time.perf_counter() - t_all
    total_kept = sum(t.get("kept", 0) for t in tables)
    report = dict(
        model_load_s=round(t_load1 - t_load0, 3),
        total_s=round(total_s, 3),
        tables_count=len(tables),
        total_kept=total_kept,
        events_per_s_e2e=round(total_kept / max(total_s, 1e-9), 1),
        peak_vram_alloc_MiB=round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
        if str(a.device).startswith("cuda")
        else 0.0,
        peak_vram_reserved_MiB=round(torch.cuda.max_memory_reserved() / (1024 ** 2), 1)
        if str(a.device).startswith("cuda")
        else 0.0,
        chunk=a.chunk,
        build_columns=a.build_columns,
        runtime=dict(
            fused_inverse=rt_meta["fused_inverse"],
            open_remnant_fast_completion=rt_meta["open_remnant_fast_completion"],
            gpu_particle_grids=rt_meta["gpu_particle_grids"],
            fast_c_sample=rt_meta["fast_c_sample"],
            vm_sync_stride=rt_meta["vm_sync_stride"],
            merge_lora=rt_meta["merge_lora"],
            merged_lora_modules=rt_meta["merged_lora_modules"],
        ),
        tables=tables,
    )
    if a.timing_out:
        Path(a.timing_out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.timing_out).write_text(json.dumps(report, indent=2) + "\n")
    print("FAST_GEN93_DONE", json.dumps({k: v for k, v in report.items() if k != "tables"}), flush=True)


if __name__ == "__main__":
    main()
