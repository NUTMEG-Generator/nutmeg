"""Parallel CPU builder CLI for multi-channel M2 shards (All-Gen + matched Hold-Out-GiBUU).

Subcommands:
  plan      Write multi-channel plan.json (inspects NUISANCE + GENIE + RW metadata only)
  build     Build shards & parser_inputs in parallel across CPU workers (resumable per shard)
  finalize  Recompute exact grid cell_w and verify m2_receipt.json (PASS, 0 empty cells)
  strip     Create matched Hold-Out-GiBUU dataset by stripping GiBUU train rows & parser_inputs
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import torch  # noqa: E402

from nutmeg.m2.builder import (  # noqa: E402
    build_channel_shards,
    finalize_cell_weights_and_receipt,
    make_multichan_plan,
    strip_gibuu_dataset,
)
from nutmeg.m2.slot_cap import (  # noqa: E402
    DEFAULT_SLOT_CAP,
    SUPPORTED_SLOT_CAPS,
    resolve_slot_cap,
)


def _worker_build(job):
    plan_path, outdir, channel, split, shard_idx = job
    torch.set_num_threads(1)
    plan = json.loads(Path(plan_path).read_text())
    return build_channel_shards(plan, outdir, channel, split=split, shard_range=(shard_idx, shard_idx))


def main(argv: list[str] | None = None, *, prog: str | None = None):
    resolved_prog = prog or (Path(sys.argv[0]).name if sys.argv and sys.argv[0] else "nutmeg build-shards")
    p = argparse.ArgumentParser(
        prog=resolved_prog,
        description="Build multi-channel NUTMEG M2 training/validation shards and world registry.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Workflow example:\n"
            f"  {resolved_prog} plan --out data/m2/plan.json\n"
            f"  {resolved_prog} build --plan data/m2/plan.json --outdir data/m2 --workers 32\n"
            f"  {resolved_prog} finalize --plan data/m2/plan.json --outdir data/m2\n"
            f"  {resolved_prog} strip --src data/m2 --dst data/m2_holdout_gibuu"
        ),
    )
    sub = p.add_subparsers(dest="cmd", required=False)

    sp = sub.add_parser("plan", help="Write multi-channel plan.json from source metadata.")
    sp.add_argument("--out", required=True, help="Output plan.json path")
    sp.add_argument(
        "--campaign-profile",
        choices=("v1", "stream_a_v2"),
        default="v1",
        help="Campaign world roster profile ('v1' stock default, 'stream_a_v2' bundled Stream A)",
    )
    sp.add_argument(
        "--e-lo",
        type=float,
        default=None,
        help="Global projectile-energy lower bound in GeV (defaults to 0.2 for v1, 0.11 for stream_a_v2)",
    )
    sp.add_argument(
        "--e-hi",
        type=float,
        default=9.0,
        help="Global projectile-energy upper bound in GeV (<= 9.0 default; up to 50.0 with --allow-high-e-beyond-9-gev and --legacy-e-hi-cap <= 8.0)",
    )
    sp.add_argument(
        "--slot-cap",
        type=int,
        choices=SUPPORTED_SLOT_CAPS,
        default=DEFAULT_SLOT_CAP,
        help="Particle slot capacity (33=stock S_MAX=32, 64=native 64-bit S_MAX=63, 120=two-word 128-bit S_MAX=119)",
    )
    sp.add_argument(
        "--legacy-e-hi-cap",
        type=float,
        default=None,
        help="Optional upper energy cap (GeV) for legacy flat-E GENIE banks (e.g. 8.0 to exclude >8.1 GeV spline artifacts)",
    )
    sp.add_argument(
        "--high-e-supplement-root",
        default="",
        help="Optional root directory of clean >=100 GeV spline cap120 high-E supplement banks",
    )
    sp.add_argument(
        "--allow-high-e-beyond-9-gev",
        action="store_true",
        help="Explicit opt-in allowing global e_hi in (9.0, 50.0] GeV when paired with --legacy-e-hi-cap <= 8.0",
    )
    sp.add_argument(
        "--allow-unsupervised-high-e-rate",
        action="store_true",
        help="Explicit opt-out allowing >10 GeV plans without calibrated absolute-rate supervision (disabled by default; fail-closed)",
    )
    sp.add_argument("--nuis-root", default="", help="Override core NUISANCE H5v2 root")
    sp.add_argument("--genie-ar-root", default="", help="Override legacy GENIE Ar40 H5v2 root")
    sp.add_argument("--genie-c-root", default="", help="Override legacy GENIE C12 H5v2 root")
    sp.add_argument("--dial-root", default="", help="Override GENIE RW dial H5v2 root")
    sp.add_argument("--dial-table", default="", help="Override GENIE RW dial_table.npz path")
    sp.add_argument("--stream-a-ar40-root", default="", help="Override Stream A AR23/SuSAv2 Ar40 H5v2 root")
    sp.add_argument("--stream-a-nuisance-root", default="", help="Override Stream A unseen NUISANCE H5v2 root")
    sp.add_argument("--channels", default="", help="Optional comma-separated channel subset")
    sp.add_argument("--rows-per-shard", type=int, default=1_000_000, help="Target train rows per output shard (default: %(default)s)")
    sp.add_argument("--scale", type=float, default=1.0, help="Multiply default per-channel row counts by this factor")
    sp.add_argument("--val-rows", type=int, default=16_384, help="Validation rows per channel (default: %(default)s)")
    sp.add_argument("--holdout-gibuu", action="store_true", help="Exclude GiBUU train rows for Hold-Out-GiBUU evaluation")
    sp.add_argument("--seed", type=int, default=20261130, help="PRNG seed for shard sampling (default: %(default)s)")

    sb = sub.add_parser("build", help="Build shards and parser_inputs in parallel across CPU workers.")
    sb.add_argument("--plan", required=True, help="Path to plan.json created by 'plan'")
    sb.add_argument("--outdir", required=True, help="Output dataset directory")
    sb.add_argument("--workers", type=int, default=32, help="Parallel CPU worker processes (default: %(default)s)")
    sb.add_argument("--splits", default="train,val", help="Comma-separated splits to build (default: %(default)s)")
    sb.add_argument("--channels", default="", help="Optional comma-separated channel subset")

    sf = sub.add_parser("finalize", help="Recompute exact grid cell_w and verify m2_receipt.json.")
    sf.add_argument("--plan", required=True, help="Path to plan.json")
    sf.add_argument("--outdir", required=True, help="Dataset directory to finalize and verify")

    ss = sub.add_parser("strip", help="Create matched Hold-Out-GiBUU dataset by stripping GiBUU train rows.")
    ss.add_argument("--src", required=True, help="All-Generators dataset directory")
    ss.add_argument("--dst", required=True, help="Hold-Out-GiBUU output directory")

    args = p.parse_args(argv)
    if not args.cmd:
        p.print_help()
        return 0
    t0 = time.monotonic()

    if args.cmd == "plan":
        from nutmeg.m2.builder import STREAM_A_CHANNEL_ROWS
        from nutmeg.m2.channels import DEFAULT_CHANNEL_ROWS

        chans = [c.strip() for c in args.channels.split(",") if c.strip()] or None
        base_rows = STREAM_A_CHANNEL_ROWS if args.campaign_profile == "stream_a_v2" else DEFAULT_CHANNEL_ROWS
        ch_rows = {k: max(10_000, int(round(v * args.scale))) for k, v in base_rows.items()}
        plan_kw = dict(
            campaign_profile=args.campaign_profile,
            e_lo=args.e_lo,
            e_hi=args.e_hi,
            slot_cap=args.slot_cap,
            legacy_e_hi_cap=args.legacy_e_hi_cap,
            high_e_supplement_root=args.high_e_supplement_root or None,
            allow_high_e_beyond_9_gev=bool(args.allow_high_e_beyond_9_gev),
            require_high_e_abs_rate=bool(args.allow_high_e_beyond_9_gev) and (not bool(args.allow_unsupervised_high_e_rate)),
            channels=chans,
            channel_rows=ch_rows,
            rows_per_shard=args.rows_per_shard,
            val_rows_per_channel=args.val_rows,
            holdout_gibuu=args.holdout_gibuu,
            seed=args.seed,
        )
        if args.nuis_root:
            plan_kw["nuis_root"] = args.nuis_root
        if args.genie_ar_root:
            plan_kw["genie_ar_root"] = args.genie_ar_root
        if args.genie_c_root:
            plan_kw["genie_c_root"] = args.genie_c_root
        if args.dial_root:
            plan_kw["dial_root"] = args.dial_root
        if args.dial_table:
            plan_kw["dial_table"] = args.dial_table
        if args.stream_a_ar40_root:
            plan_kw["stream_a_ar40_root"] = args.stream_a_ar40_root
        if args.stream_a_nuisance_root:
            plan_kw["stream_a_nuisance_root"] = args.stream_a_nuisance_root
        plan = make_multichan_plan(args.out, **plan_kw)
        tot_rows = sum(v["target_rows"] for v in plan["channels"].values())
        tot_shards = sum(v["shards"] for v in plan["channels"].values())
        print(
            json.dumps(
                dict(
                    stage="PLAN_READY",
                    out=args.out,
                    campaign_profile=plan.get("campaign_profile", "v1"),
                    e_lo=plan.get("e_lo"),
                    e_hi=plan.get("e_hi"),
                    slot_cap=resolve_slot_cap(plan),
                    legacy_e_hi_cap=plan.get("legacy_e_hi_cap"),
                    allow_high_e_beyond_9_gev=bool(plan.get("allow_high_e_beyond_9_gev", False)),
                    high_e_supplement_root=plan.get("high_e_supplement_root"),
                    high_e_rate_coverage=plan.get("high_e_rate_coverage"),
                    channels=len(plan["channels"]),
                    worlds=len(plan["worlds"]),
                    target_train_rows=tot_rows,
                    train_shards=tot_shards,
                    holdout_gibuu=plan["holdout_gibuu"],
                    excluded_ood_tunes=plan.get("excluded_ood_tunes", []),
                    seconds=round(time.monotonic() - t0, 1),
                ),
                indent=2,
            ),
            flush=True,
        )

    elif args.cmd == "build":
        plan = json.loads(Path(args.plan).read_text())
        outdir = Path(args.outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        (outdir / "plan.json").write_text(json.dumps(plan, indent=1) + "\n")
        ch_filter = {c.strip() for c in args.channels.split(",") if c.strip()}
        splits = [s.strip() for s in args.splits.split(",") if s.strip()]
        jobs = []
        for ch, info in plan["channels"].items():
            if ch_filter and ch not in ch_filter:
                continue
            for sp_name in splits:
                n_sh = 1 if sp_name == "val" else int(info["shards"])
                for k in range(n_sh):
                    stem = f"ar_mix_{ch}_{sp_name}_{k:04d}"
                    if (outdir / "shards" / f"{stem}.pt").exists() and (outdir / "parser_inputs" / f"{stem}.pt").exists():
                        continue
                    jobs.append((str(outdir / "plan.json"), str(outdir), ch, sp_name, k))
        print(json.dumps(dict(stage="BUILD_START", jobs=len(jobs), workers=args.workers)), flush=True)
        done = 0
        if jobs:
            if args.workers <= 1:
                for j in jobs:
                    res = _worker_build(j)
                    done += 1
                    print(json.dumps(dict(done=done, total=len(jobs), **res)), flush=True)
            else:
                with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as ex:
                    futs = [ex.submit(_worker_build, j) for j in jobs]
                    for fut in as_completed(futs):
                        res = fut.result()
                        done += 1
                        print(json.dumps(dict(done=done, total=len(jobs), **res)), flush=True)
        print(json.dumps(dict(stage="BUILD_DONE", completed=done, seconds=round(time.monotonic() - t0, 1))), flush=True)

    elif args.cmd == "finalize":
        plan = json.loads(Path(args.plan).read_text())
        rec = finalize_cell_weights_and_receipt(args.outdir, plan)
        print(json.dumps(dict(stage="FINALIZE", seconds=round(time.monotonic() - t0, 1), **rec), indent=2), flush=True)
        if rec["status"] != "PASS":
            raise SystemExit(f"Receipt check failed: {rec['status']} empty={rec['empty_cells']}")

    elif args.cmd == "strip":
        rec = strip_gibuu_dataset(args.src, args.dst)
        print(json.dumps(dict(stage="STRIP_GIBUU", seconds=round(time.monotonic() - t0, 1), **rec), indent=2), flush=True)
        if rec["status"] != "PASS":
            raise SystemExit(f"Stripped receipt check failed: {rec['status']}")


if __name__ == "__main__":
    main()
