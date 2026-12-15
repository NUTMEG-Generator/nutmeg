"""CLI entrypoint for adapting NUTMEG models to published or custom experimental data releases."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from nutmeg.cli._common import prepare_subcommand_cli, print_cli_error


def _validate_adapt_device(device: str) -> str:
    req = device.strip().lower()
    if req in {"auto", "cpu", "cuda"}:
        return req
    if req.startswith("cuda:") and req[5:].isdigit():
        return req
    raise ValueError(f"Unsupported --device {device!r}; expected auto, cpu, cuda, or cuda:<idx>.")


def adapt_main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for ``nutmeg adapt`` / ``nutmeg-adapt``."""
    clean_argv, prog, early_rc = prepare_subcommand_cli(argv, "adapt")
    if early_rc is not None:
        return early_rc

    parser = argparse.ArgumentParser(
        prog=prog,
        description="Adapt pretrained NUTMEG generators to published or custom experimental cross-section releases.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Quick-start examples:\n"
            f"  {prog} list-releases\n"
            f"  {prog} inspect-release t2k_nd280_cc0pi_stv\n"
            f"  {prog} demo --release t2k_nd280_cc0pi_stv\n"
            f"  {prog} run --model NUTMEG-Generator/nutmeg-m2-50gev --release t2k_nd280_cc0pi_stv --out-dir ./adapted_t2k"
        ),
    )
    sub = parser.add_subparsers(dest="action", required=False)

    # list-releases
    p_list = sub.add_parser("list-releases", help="List built-in published experimental data releases.")
    p_list.add_argument("--json", action="store_true", help="Emit JSON output.")

    # inspect-release
    p_insp = sub.add_parser("inspect-release", help="Inspect bins, flux range, and covariance of a built-in release.")
    p_insp.add_argument("release", help="Built-in experimental release ID (see `list-releases`).")
    p_insp.add_argument(
        "--data-root",
        "--data-dir",
        dest="data_root",
        type=Path,
        default=None,
        help="Optional override for experimental release directory.",
    )
    p_insp.add_argument("--json", action="store_true", help="Emit JSON output.")

    # demo
    p_demo = sub.add_parser(
        "demo",
        help="Run a fast offline CPU demonstration of experimental adaptation and uncertainty propagation.",
    )
    p_demo.add_argument(
        "--release",
        default="t2k_nd280_cc0pi_stv",
        help="Bundled published release to use (default: t2k_nd280_cc0pi_stv).",
    )
    p_demo.add_argument("--json", action="store_true", help="Emit JSON output.")

    # run
    p_run = sub.add_parser("run", help="Adapt a local or Hugging Face NUTMEG checkpoint to an experimental release.")
    p_run.add_argument(
        "--model",
        "--checkpoint",
        dest="model",
        required=True,
        help="Local checkpoint (.pt / directory) or Hugging Face repo ID.",
    )
    p_run.add_argument("--worlds", type=Path, default=None, help="Optional path to worlds.json.")
    p_run.add_argument(
        "--release",
        required=True,
        help="Target experimental cross-section release ID (see `list-releases`).",
    )
    p_run.add_argument(
        "--holdout-release",
        action="append",
        default=[],
        help="Optional blind held-out experimental release(s) for cross-experiment transfer evaluation.",
    )
    p_run.add_argument(
        "--mode",
        choices=("zero-shot", "latent", "lora", "full"),
        default="lora",
        help="Adaptation mode (default: lora).",
    )
    p_run.add_argument(
        "--n-events",
        "--events",
        "-n",
        dest="n_events",
        type=int,
        default=16384,
        help="Flux-folded events sampled per evaluation (default: 16384).",
    )
    p_run.add_argument("--steps", type=int, default=8, help="Gauss-Newton adaptation iterations (default: 8).")
    p_run.add_argument("--damping", type=float, default=1.0, help="Prior regularization damping (default: 1.0).")
    p_run.add_argument("--lora-rank", type=int, default=8, help="LoRA rank when --mode lora (default: 8).")
    p_run.add_argument("--world", default="0", help="Starting generator world index or label.")
    p_run.add_argument("--device", default="auto", help="Compute device: auto, cpu, cuda, or cuda:<idx> (default: auto).")
    p_run.add_argument(
        "--data-root",
        "--data-dir",
        dest="data_root",
        type=Path,
        default=None,
        help="Optional override for experimental data directory.",
    )
    p_run.add_argument(
        "--out-dir",
        "--outdir",
        "--out",
        "-o",
        dest="out_dir",
        type=Path,
        required=True,
        help="Output directory for adapted checkpoint & summary JSON.",
    )
    p_run.add_argument("--json", action="store_true", help="Emit JSON summary to stdout.")

    args = parser.parse_args(clean_argv)

    if not args.action:
        parser.print_help()
        return 0

    if args.action == "list-releases":
        try:
            from nutmeg.adapt.releases import list_builtin_releases

            infos = list_builtin_releases()
        except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
            return print_cli_error(prog, exc)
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
        try:
            from nutmeg.adapt.releases import load_experimental_release

            loaded = load_experimental_release(args.release, data_root=args.data_root)
            summary = loaded.summary_dict()
        except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
            return print_cli_error(prog, exc)
        if args.json:
            print(json.dumps(summary, indent=2))
            return 0
        for k, v in summary.items():
            print(f"  {k:<22}: {v}")
        return 0

    if args.action == "demo":
        try:
            from nutmeg.adapt.pipeline import run_offline_adaptation_demo

            res = run_offline_adaptation_demo(args.release)
        except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
            return print_cli_error(prog, exc)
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
        if args.n_events <= 0:
            parser.error("--n-events must be a positive integer.")
        if args.steps <= 0:
            parser.error("--steps must be a positive integer.")
        if not math.isfinite(args.damping) or args.damping <= 0:
            parser.error("--damping must be a finite positive number.")
        if args.lora_rank <= 0:
            parser.error("--lora-rank must be a positive integer.")
        try:
            device = _validate_adapt_device(args.device)
        except ValueError as exc:
            parser.error(str(exc))

        try:
            from nutmeg.adapt.pipeline import AdaptationConfig, adapt_to_experimental_release

            cfg = AdaptationConfig(
                mode=args.mode,
                n_events=args.n_events,
                steps=args.steps,
                damping=args.damping,
                lora_rank=args.lora_rank,
                device=device,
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
        except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
            return print_cli_error(prog, exc)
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
