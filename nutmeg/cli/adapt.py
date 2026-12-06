"""CLI entrypoint for adapting NUTMEG models to published or custom experimental data releases."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from nutmeg.adapt.pipeline import (
    AdaptationConfig,
    adapt_to_experimental_release,
    run_offline_adaptation_demo,
)
from nutmeg.adapt.releases import (
    BUILTIN_RELEASES,
    list_builtin_releases,
    load_experimental_release,
)
from nutmeg.cli.banner import print_banner


def adapt_main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for ``nutmeg adapt`` / ``nutmeg-adapt``."""
    if sys.argv[0].endswith("nutmeg-adapt"):
        print_banner(stream=sys.stderr)

    parser = argparse.ArgumentParser(
        prog="nutmeg adapt",
        description="Adapt pretrained NUTMEG generators to published or custom experimental cross-section releases.",
    )
    sub = parser.add_subparsers(dest="action", required=True)

    # list-releases
    p_list = sub.add_parser("list-releases", help="List built-in published experimental data releases.")
    p_list.add_argument("--json", action="store_true", help="Emit JSON output.")

    # inspect-release
    p_insp = sub.add_parser("inspect-release", help="Inspect bins, flux range, and covariance of a built-in release.")
    p_insp.add_argument("release", choices=sorted(BUILTIN_RELEASES), help="Built-in experimental release name.")
    p_insp.add_argument("--data-root", type=Path, default=None, help="Optional override for data/experimental directory.")
    p_insp.add_argument("--json", action="store_true", help="Emit JSON output.")

    # demo
    p_demo = sub.add_parser(
        "demo",
        help="Run a fast offline CPU demonstration of experimental adaptation and uncertainty propagation.",
    )
    p_demo.add_argument(
        "--release",
        default="t2k_nd280_cc0pi_stv",
        choices=("t2k_nd280_cc0pi_stv", "minerva_le_cc0pi_stv"),
        help="Bundled published release to use (default: t2k_nd280_cc0pi_stv).",
    )
    p_demo.add_argument("--json", action="store_true", help="Emit JSON output.")

    # run
    p_run = sub.add_parser("run", help="Adapt a local or Hugging Face NUTMEG checkpoint to an experimental release.")
    p_run.add_argument("--model", required=True, help="Local checkpoint (.pt / directory) or Hugging Face repo ID.")
    p_run.add_argument("--worlds", type=Path, default=None, help="Optional path to worlds.json.")
    p_run.add_argument(
        "--release",
        required=True,
        choices=sorted(BUILTIN_RELEASES),
        help="Target experimental cross-section release.",
    )
    p_run.add_argument(
        "--holdout-release",
        action="append",
        default=[],
        choices=sorted(BUILTIN_RELEASES),
        help="Optional blind held-out experimental release(s) for cross-experiment transfer evaluation.",
    )
    p_run.add_argument(
        "--mode",
        choices=("zero-shot", "latent", "lora", "full"),
        default="lora",
        help="Adaptation mode (default: lora).",
    )
    p_run.add_argument("--n-events", type=int, default=16384, help="Flux-folded events sampled per evaluation.")
    p_run.add_argument("--steps", type=int, default=8, help="Gauss-Newton adaptation iterations.")
    p_run.add_argument("--damping", type=float, default=1.0, help="Prior regularization damping.")
    p_run.add_argument("--lora-rank", type=int, default=8, help="LoRA rank when --mode lora.")
    p_run.add_argument("--world", default="0", help="Starting generator world index or label.")
    p_run.add_argument("--device", default="auto", help="Compute device: auto, cpu, or cuda.")
    p_run.add_argument("--data-root", type=Path, default=None, help="Optional override for data/experimental directory.")
    p_run.add_argument("--out-dir", type=Path, required=True, help="Output directory for adapted checkpoint & summary JSON.")
    p_run.add_argument("--json", action="store_true", help="Emit JSON summary to stdout.")

    args = parser.parse_args(argv)

    if args.action == "list-releases":
        infos = list_builtin_releases()
        if args.json:
            print(json.dumps([i.__dict__ for i in infos], indent=2))
            return 0
        print("Built-in experimental cross-section releases:\n")
        for info in infos:
            print(f"  - {info.name}")
            print(f"      Experiment : {info.experiment} ({info.target_label}, channel={info.channel})")
            print(f"      Citation   : {info.citation}")
            print(f"      Observables: {', '.join(info.observables)}")
            print(f"      Notes      : {info.notes}")
        print("\nCustom datasets: pass a CustomExperimentalRelease via Python (see docs/experimental_adaptation.md).")
        return 0

    if args.action == "inspect-release":
        loaded = load_experimental_release(args.release, data_root=args.data_root)
        summary = loaded.summary_dict()
        if args.json:
            print(json.dumps(summary, indent=2))
            return 0
        for k, v in summary.items():
            print(f"  {k:<22}: {v}")
        return 0

    if args.action == "demo":
        res = run_offline_adaptation_demo(args.release)
        if args.json:
            print(json.dumps(res.summary_dict(), indent=2))
            return 0
        print(f"Offline experimental adaptation demo ({res.release_name}, channel={res.channel})")
        print(f"  Bins (ndof)             : {res.ndof}")
        print(f"  Before adaptation chi^2 : {res.chi2_before:.2f} ({res.chi2_before / res.ndof:.2f} / ndof)")
        print(f"  After adaptation  chi^2 : {res.chi2_after:.2f} ({res.chi2_after / res.ndof:.2f} / ndof)")
        print(f"  Mean data-only 1-sigma  : {float(res.sigma_fit_only.mean()):.4g}")
        print(f"  Mean total 1-sigma      : {float(res.sigma_total.mean()):.4g} (data + nuclear model)")
        print(f"  Elapsed                 : {res.elapsed_s:.2f} s")
        return 0

    if args.action == "run":
        cfg = AdaptationConfig(
            mode=args.mode,
            n_events=args.n_events,
            steps=args.steps,
            damping=args.damping,
            lora_rank=args.lora_rank,
            device=args.device,
            world_spec=args.world,
        )
        res = adapt_to_experimental_release(
            args.model,
            args.release,
            config=cfg,
            holdout_releases=args.holdout_release,
            worlds_path=args.worlds,
            data_root=args.data_root,
            out_dir=args.out_dir,
        )
        summary = res.summary_dict()
        if args.json:
            print(json.dumps(summary, indent=2))
            return 0
        print(f"Experimental adaptation complete ({res.release_name}, mode={res.mode})")
        print(f"  Before adaptation chi^2 : {res.chi2_before:.2f} / {res.ndof} ({res.chi2_before / res.ndof:.2f})")
        print(f"  After adaptation  chi^2 : {res.chi2_after:.2f} / {res.ndof} ({res.chi2_after / res.ndof:.2f})")
        print(f"  Saved checkpoint        : {res.checkpoint_out}")
        if res.holdout_evaluations:
            print("  Blind holdout transfer:")
            for hname, hres in res.holdout_evaluations.items():
                print(f"    - {hname}: chi^2 = {hres['chi2']:.2f} / {hres['n_bins']} ({hres['chi2_per_ndof']:.2f})")
        return 0

    return 0
