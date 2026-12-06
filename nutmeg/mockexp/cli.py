from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from .generator import generate_mock_dataset
from .schema import GeneratorConfig, InputSampleSpec, UncertaintySpec
from .validation import validate_dataset


def generate_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate model-agnostic mock experimental histogram datasets.")
    parser.add_argument("--input-h5", type=Path, help="NUTMEG HDF5 event shard input")
    parser.add_argument("--split", default="train", help="HDF5 split group to read")
    parser.add_argument("--events", type=Path, help="Columnar event table input")
    parser.add_argument("--particles", type=Path, help="Columnar particle table input")
    parser.add_argument("--sample-id", default="truth_sample", help="Truth sample identifier")
    parser.add_argument("--suite", action="append", required=True, help="Suite id; may be repeated")
    parser.add_argument("--out", type=Path, required=True, help="Output dataset directory")
    parser.add_argument("--dataset-id", help="Output dataset id")
    parser.add_argument("--overwrite", action="store_true", help="Replace a non-empty output directory")
    parser.add_argument("--min-selected-events", type=int, default=0)
    parser.add_argument("--strict-empty", action="store_true", help="Fail if a measurement selects no events")
    parser.add_argument("--generator", help="Truth generator name")
    parser.add_argument("--generator-tune", help="Truth generator tune name")
    parser.add_argument("--flux-id", help="Flux/beam identifier")
    parser.add_argument("--target-label", help="Target label override")
    parser.add_argument(
        "--event-weight-dataset",
        help=(
            "Optional H5 split-level dataset to use as the mockexp event weight, "
            "for example adaptation/calibrated_weight or metadata/event_loss_weight. "
            "Defaults to metadata/wght when present."
        ),
    )
    parser.add_argument("--uncertainty", choices=["none", "poisson", "fractional", "experimental"], default="none")
    parser.add_argument("--fractional-uncertainty", type=float, default=None)
    parser.add_argument(
        "--systematic-scale",
        type=float,
        default=1.0,
        help="Scale factor for the literature-inspired experimental systematic profile",
    )
    parser.add_argument("--include-covariance", action="store_true")
    parser.add_argument("--include-correlation", action="store_true")
    parser.add_argument(
        "--allow-model-specific-metadata",
        action="store_true",
        help=(
            "Allow model/checkpoint/adaptation tokens in manifest metadata. "
            "Use only for generated-model evaluation artifacts, not truth mockexp datasets."
        ),
    )
    parser.add_argument(
        "--allow-invalid-sampled-energy-absolute",
        action="store_true",
        help=(
            "Keep absolute/rate-like mockexp rows even when an input H5 marks copied "
            "sampled-energy source-row rate fields as diagnostic-only."
        ),
    )
    parser.add_argument(
        "--include-measurement-family",
        "--include-observable-family",
        action="append",
        default=[],
        help=(
            "Keep only measurements in this derived family, for example "
            "observable_family:recoil_tki. Repeatable."
        ),
    )
    parser.add_argument(
        "--exclude-measurement-family",
        "--exclude-observable-family",
        action="append",
        default=[],
        help=(
            "Drop measurements in this derived family, for leave-one-family-out "
            "studies. Plain names like recoil_tki are accepted."
        ),
    )
    args = parser.parse_args(argv)

    if args.input_h5 is None and (args.events is None or args.particles is None):
        parser.error("provide --input-h5 or both --events and --particles")
    sample = InputSampleSpec(
        sample_id=args.sample_id,
        h5_path=args.input_h5,
        h5_split=args.split,
        events_path=args.events,
        particles_path=args.particles,
        generator=args.generator,
        generator_tune=args.generator_tune,
        flux_id=args.flux_id,
        target_label=args.target_label,
        event_weight_dataset=args.event_weight_dataset,
    )
    uncertainty = UncertaintySpec(
        kind=args.uncertainty,
        fractional=args.fractional_uncertainty,
        include_covariance=bool(args.include_covariance or args.uncertainty == "experimental"),
        include_correlation=bool(args.include_correlation or args.uncertainty == "experimental"),
        systematic_scale=float(args.systematic_scale),
    )
    dataset_id = args.dataset_id or f"{'_'.join(args.suite)}_{args.sample_id}"
    config = GeneratorConfig(
        dataset_id=dataset_id,
        overwrite=bool(args.overwrite),
        allow_empty_measurements=not bool(args.strict_empty),
        min_selected_events=int(args.min_selected_events),
        allow_model_specific_metadata=bool(args.allow_model_specific_metadata),
        skip_invalid_sampled_energy_absolute=not bool(args.allow_invalid_sampled_energy_absolute),
        include_measurement_families=tuple(args.include_measurement_family or ()),
        exclude_measurement_families=tuple(args.exclude_measurement_family or ()),
    )
    result = generate_mock_dataset([sample], args.suite, args.out, config, uncertainty=uncertainty)
    print(json.dumps({"output_dir": result["output_dir"], "validation": result["validation"]}, indent=2, sort_keys=True))
    return 0 if result["validation"]["ok"] else 1


def validate_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate a mock experimental histogram dataset.")
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("--json", action="store_true", help="Print JSON report")
    parser.add_argument(
        "--allow-model-specific-metadata",
        action="store_true",
        help="Allow model/checkpoint/adaptation tokens in manifest metadata.",
    )
    args = parser.parse_args(argv)
    report = validate_dataset(
        args.dataset_dir,
        write_report=True,
        allow_model_specific_metadata=bool(args.allow_model_specific_metadata),
    )
    if args.json:
        print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    else:
        print(f"ok: {report.ok}")
        print(f"checked_measurements: {report.checked_measurements}")
        for warning in report.warnings:
            print(f"warning: {warning}")
        for error in report.errors:
            print(f"error: {error}")
    return 0 if report.ok else 1


def summary_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Print a compact mock experiment summary table.")
    parser.add_argument("dataset_dir", type=Path)
    args = parser.parse_args(argv)
    path = args.dataset_dir / "summaries" / "summary_table.jsonl"
    if not path.exists():
        raise FileNotFoundError(path)
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        print(
            f"{row.get('split')}\t{row.get('measurement_id')}\t"
            f"selected={row.get('selected_events')}\tsum={row.get('sum_values')}"
        )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mock experimental histogram dataset tools.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("generate")
    sub.add_parser("validate")
    sub.add_parser("summary")
    args, rest = parser.parse_known_args(argv)
    if args.command == "generate":
        return generate_main(rest)
    if args.command == "validate":
        return validate_main(rest)
    return summary_main(rest)


if __name__ == "__main__":
    raise SystemExit(main())
