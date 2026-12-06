from __future__ import annotations

import argparse
import csv
import fnmatch
import glob
import json
import math
import shutil
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import h5py
import yaml

DEFAULT_COLUMNS = (
    "step",
    "epoch",
    "lr",
    "grad_norm",
    "train/loss",
    "val/loss",
    "train/set_loss",
    "train/remnant_nll",
    "train/pid_nll",
    "train/momentum_nll",
    "train/physics_loss",
    "train/p4_loss",
    "train/p4_conservation",
    "train/p4_conservation_E",
    "train/p4_conservation_px",
    "train/p4_conservation_py",
    "train/p4_conservation_pz",
)


@dataclass(frozen=True)
class TrainingLog:
    path: Path
    fieldnames: tuple[str, ...]
    rows: tuple[dict[str, str], ...]


@dataclass(frozen=True)
class RunStepInfo:
    steps_per_epoch: int | None
    events_per_step: int | None
    max_steps: int | None = None
    source: str | None = None


@dataclass(frozen=True)
class SpeedEstimate:
    seconds_per_step: float
    steps_per_second: float
    events_per_second: float | None
    remaining_epoch_steps: int | None
    eta_seconds: float | None
    remaining_run_steps: int | None
    run_eta_seconds: float | None
    averaged_steps: int


@dataclass(frozen=True)
class _StepPoint:
    step: int
    epoch: int
    observed_at: float


class SpeedTracker:
    def __init__(
        self,
        steps_per_epoch: int | None = None,
        events_per_step: int | None = None,
        max_steps: int | None = None,
        window: int = 5,
    ) -> None:
        self.steps_per_epoch = steps_per_epoch
        self.events_per_step = events_per_step
        self.max_steps = max_steps
        self._intervals: deque[tuple[float, int]] = deque(maxlen=window)
        self._last: _StepPoint | None = None
        self._epoch_start_steps: dict[int, int] = {}

    def observe_rows(self, rows: Sequence[dict[str, str]], observed_at: float | None = None) -> SpeedEstimate | None:
        observed = time.monotonic() if observed_at is None else observed_at
        self._observe_epoch_starts(rows)
        point = _latest_step_point(rows, observed)
        if point is None:
            return self.estimate()
        if self._last is None or point.step < self._last.step:
            self._last = point
            self._intervals.clear()
            return self.estimate()
        if point.step > self._last.step:
            elapsed = point.observed_at - self._last.observed_at
            step_delta = point.step - self._last.step
            if elapsed > 0.0 and step_delta > 0:
                self._intervals.append((elapsed, step_delta))
            self._last = point
        return self.estimate()

    def estimate(self) -> SpeedEstimate | None:
        if not self._intervals:
            return None
        total_seconds = sum(seconds for seconds, _ in self._intervals)
        total_steps = sum(steps for _, steps in self._intervals)
        if total_seconds <= 0.0 or total_steps <= 0:
            return None
        seconds_per_step = total_seconds / total_steps
        steps_per_second = total_steps / total_seconds
        events_per_second = None
        if self.events_per_step:
            events_per_second = steps_per_second * self.events_per_step
        remaining_steps = None
        eta_seconds = None
        if self.steps_per_epoch and self._last is not None:
            epoch_start_step = self._epoch_start_steps.get(self._last.epoch)
            if epoch_start_step is None:
                epoch_start_step = self._last.epoch * self.steps_per_epoch
            steps_into_epoch = max(self._last.step - epoch_start_step, 0)
            remaining_steps = max(self.steps_per_epoch - steps_into_epoch, 0)
            eta_seconds = remaining_steps * seconds_per_step
        remaining_run_steps = None
        run_eta_seconds = None
        if self.max_steps and self._last is not None:
            remaining_run_steps = max(self.max_steps - self._last.step, 0)
            run_eta_seconds = remaining_run_steps * seconds_per_step
        return SpeedEstimate(
            seconds_per_step=seconds_per_step,
            steps_per_second=steps_per_second,
            events_per_second=events_per_second,
            remaining_epoch_steps=remaining_steps,
            eta_seconds=eta_seconds,
            remaining_run_steps=remaining_run_steps,
            run_eta_seconds=run_eta_seconds,
            averaged_steps=total_steps,
        )

    def _observe_epoch_starts(self, rows: Sequence[dict[str, str]]) -> None:
        for row in rows:
            step = _to_int(row.get("step"))
            epoch = _to_int(row.get("epoch"))
            if step is None or epoch is None:
                continue
            previous = self._epoch_start_steps.get(epoch)
            if previous is None or step < previous:
                self._epoch_start_steps[epoch] = step


def discover_latest_log(root: str | Path = ".") -> Path:
    root_path = Path(root)
    candidates = list(root_path.glob("artifacts/*/diagnostics/training_log.csv"))
    if not candidates:
        raise FileNotFoundError(f"no training logs found under {root_path / 'artifacts'}")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def read_training_log(path: str | Path) -> TrainingLog:
    log_path = Path(path)
    with log_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = tuple(dict(row) for row in reader)
        fieldnames = tuple(reader.fieldnames or ())
    return TrainingLog(path=log_path, fieldnames=fieldnames, rows=rows)


def load_run_step_info(path: str | Path) -> RunStepInfo:
    log_path = Path(path)
    artifact_dir = log_path.parent.parent if log_path.parent.name == "diagnostics" else log_path.parent
    config_path = artifact_dir / "config_resolved.yaml"
    summary_path = artifact_dir / "diagnostics" / "train_dataset_summary.json"
    config: dict[str, object] = {}
    if config_path.exists():
        with config_path.open("r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle) or {}
            if isinstance(loaded, dict):
                config = loaded
    training = config.get("training") if isinstance(config.get("training"), dict) else {}
    batch_size = _to_int((training or {}).get("batch_size"))
    max_steps = _to_int((training or {}).get("max_steps")) if isinstance(training, dict) else None
    drop_last = bool((training or {}).get("drop_last", False)) if isinstance(training, dict) else False
    uses_uncached_shards = bool(
        isinstance(training, dict)
        and isinstance(config.get("paths"), dict)
        and (config.get("paths") or {}).get("train_data_glob")
        and not bool(training.get("use_dataset_cache", True))
    )
    n_events: int | None = None
    if uses_uncached_shards:
        balanced_steps = _balanced_sharded_steps_per_epoch(config, batch_size, drop_last)
        if balanced_steps is not None:
            return RunStepInfo(
                steps_per_epoch=balanced_steps,
                events_per_step=batch_size,
                max_steps=max_steps,
                source="paths.train_data_glob",
            )
        sharded_events = _sharded_train_event_count(config)
        if sharded_events is not None:
            n_events = sharded_events
    if summary_path.exists():
        with summary_path.open("r", encoding="utf-8") as handle:
            summary = json.load(handle)
        n_events = n_events or _to_int(summary.get("n_events"))
    if n_events is None and isinstance(training, dict):
        n_events = _to_int(training.get("synthetic_events"))
    if n_events is None and isinstance(training, dict) and isinstance(config.get("paths"), dict):
        balanced_steps = _balanced_sharded_steps_per_epoch(config, batch_size, drop_last)
        if balanced_steps is not None:
            return RunStepInfo(
                steps_per_epoch=balanced_steps,
                events_per_step=batch_size,
                max_steps=max_steps,
                source="paths.train_data_glob",
            )
        sharded_events = _sharded_train_event_count(config)
        if sharded_events is not None:
            n_events = sharded_events
    if not n_events or not batch_size:
        return RunStepInfo(steps_per_epoch=None, events_per_step=batch_size, max_steps=max_steps)
    steps = _steps_per_epoch_for_events(config, n_events, batch_size, drop_last)
    return RunStepInfo(
        steps_per_epoch=max(steps, 1),
        events_per_step=batch_size,
        max_steps=max_steps,
        source=str(summary_path if summary_path.exists() else config_path),
    )


def _balanced_sharded_steps_per_epoch(config: dict[str, object], batch_size: int | None, drop_last: bool) -> int | None:
    if not batch_size:
        return None
    training = config.get("training") if isinstance(config.get("training"), dict) else {}
    paths_cfg = config.get("paths") if isinstance(config.get("paths"), dict) else {}
    domain_balance = (training or {}).get("domain_balance") if isinstance(training, dict) else {}
    if not isinstance(domain_balance, dict):
        return None
    train_balance = domain_balance.get("train") if isinstance(domain_balance.get("train"), dict) else domain_balance
    if not isinstance(train_balance, dict) or not bool(train_balance.get("enabled", False)):
        return None
    files = _train_shard_files(paths_cfg)
    if not files:
        return None
    domain_batches: list[int] = []
    for file_name in files:
        n_events = _h5_split_event_count(Path(file_name), "train")
        if n_events is None:
            return None
        batches = n_events // batch_size if drop_last else math.ceil(n_events / batch_size)
        if batches <= 0:
            return None
        domain_batches.append(batches)
    configured = _to_int(train_balance.get("batches_per_domain"))
    batches_per_domain = max(configured, 1) if configured is not None else min(domain_batches)
    return len(domain_batches) * batches_per_domain


def _sharded_train_event_count(config: dict[str, object]) -> int | None:
    paths_cfg = config.get("paths") if isinstance(config.get("paths"), dict) else {}
    files = _train_shard_files(paths_cfg)
    if files:
        return _regular_shard_event_count(files)

    train_data = paths_cfg.get("train_data")
    if isinstance(train_data, str) and train_data:
        return _h5_split_event_count(Path(train_data), "train")
    return None


def _regular_shard_event_count(files: Sequence[str]) -> int | None:
    if not files:
        return None
    first = _h5_split_event_count(Path(files[0]), "train")
    if first is None:
        return None
    if len(files) == 1:
        return first
    last = _h5_split_event_count(Path(files[-1]), "train")
    if last is None:
        return None
    return first * (len(files) - 1) + last


def _train_shard_files(paths_cfg: dict[str, object]) -> list[str]:
    pattern = paths_cfg.get("train_data_glob")
    if not isinstance(pattern, str) or not pattern:
        return []
    files = sorted(glob.glob(pattern))
    if files:
        return files
    train_data = paths_cfg.get("train_data")
    if not isinstance(train_data, str) or not train_data:
        return []
    wildcard_name = Path(pattern).name
    train_path = Path(train_data)
    if not fnmatch.fnmatch(train_path.name, wildcard_name):
        return []
    return sorted(glob.glob(str(train_path.parent / wildcard_name)))


def _steps_per_epoch_for_events(
    config: dict[str, object],
    n_events: int,
    batch_size: int,
    drop_last: bool,
) -> int:
    training = config.get("training") if isinstance(config.get("training"), dict) else {}
    shuffle_strategy = str((training or {}).get("shuffle_strategy", "sample")) if isinstance(training, dict) else "sample"
    if shuffle_strategy == "mixed_subblocks":
        subblock_size = _to_int((training or {}).get("batch_subblock_size")) if isinstance(training, dict) else None
        if subblock_size and batch_size % subblock_size == 0:
            n_subblocks = n_events // subblock_size if drop_last else math.ceil(n_events / subblock_size)
            blocks_per_batch = batch_size // subblock_size
            return n_subblocks // blocks_per_batch if drop_last else math.ceil(n_subblocks / blocks_per_batch)
    return n_events // batch_size if drop_last else math.ceil(n_events / batch_size)


def _h5_split_event_count(path: Path, split: str) -> int | None:
    try:
        with h5py.File(path, "r") as handle:
            group = handle.get(split)
            if group is None:
                return None
            metadata = group.get("metadata")
            if isinstance(metadata, h5py.Group):
                for key in ("Q2", "W_leptonic", "x", "y"):
                    dataset = metadata.get(key)
                    if isinstance(dataset, h5py.Dataset) and dataset.shape:
                        return int(dataset.shape[0])
            for key in ("final_pdg", "final_p3", "initial_pdg", "initial_p4"):
                dataset = group.get(key)
                if isinstance(dataset, h5py.Dataset) and dataset.shape:
                    return int(dataset.shape[0])
    except OSError:
        return None
    return None


def parse_columns(value: str) -> tuple[str, ...]:
    columns = tuple(part.strip() for part in value.split(",") if part.strip())
    if not columns:
        raise argparse.ArgumentTypeError("--columns must name at least one CSV column")
    return columns


def choose_columns(log: TrainingLog, requested: Sequence[str] | None = None, show_all: bool = False) -> tuple[str, ...]:
    if show_all:
        return log.fieldnames
    if requested:
        missing = [column for column in requested if column not in log.fieldnames]
        if missing:
            raise ValueError(f"missing columns in {log.path}: {', '.join(missing)}")
        return tuple(requested)
    chosen = [column for column in DEFAULT_COLUMNS if column in log.fieldnames]
    return tuple(chosen or log.fieldnames)


def format_value(column: str, value: str) -> str:
    if value is None or value == "":
        return ""
    if column in {"step", "epoch"}:
        return str(int(float(value)))
    try:
        number = float(value)
    except ValueError:
        return value
    if column == "lr":
        return f"{number:.3e}"
    magnitude = abs(number)
    if magnitude >= 1000.0 or (0.0 < magnitude < 1.0e-4):
        return f"{number:.3e}"
    if magnitude < 0.1:
        return f"{number:.5f}".rstrip("0").rstrip(".")
    if magnitude < 10.0:
        return f"{number:.4f}".rstrip("0").rstrip(".")
    return f"{number:.3f}".rstrip("0").rstrip(".")


def format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "unknown"
    total = max(int(round(seconds)), 0)
    days, rem = divmod(total, 24 * 60 * 60)
    hours, rem = divmod(rem, 60 * 60)
    minutes, secs = divmod(rem, 60)
    parts: list[str] = []
    if days:
        parts.append(f"{days}d")
    if hours or days:
        parts.append(f"{hours}h")
    if minutes or hours or days:
        parts.append(f"{minutes}m")
    if not parts:
        parts.append(f"{secs}s")
    return " ".join(parts)


def format_speed_estimate(estimate: SpeedEstimate | None, logged_events_per_second: float | None = None) -> str | None:
    if estimate is None:
        return None
    eta_parts: list[str] = []
    if estimate.eta_seconds is not None and estimate.remaining_epoch_steps is not None:
        eta_parts.append(
            f"epoch ETA {format_duration(estimate.eta_seconds)} ({estimate.remaining_epoch_steps} steps remaining)"
        )
    if estimate.run_eta_seconds is not None and estimate.remaining_run_steps is not None:
        eta_parts.append(
            f"run ETA {format_duration(estimate.run_eta_seconds)} ({estimate.remaining_run_steps} steps remaining)"
        )
    if not eta_parts:
        eta_parts.append("ETA unknown (unknown steps remaining)")
    events_per_second = logged_events_per_second if logged_events_per_second is not None else estimate.events_per_second
    events_source = " logged" if logged_events_per_second is not None else ""
    events = f", {events_per_second:.1f} events/s{events_source}" if events_per_second is not None else ""
    return (
        f"speed: {estimate.steps_per_second:.2f} steps/s{events} "
        f"({estimate.seconds_per_step:.2f}s/step, avg over {estimate.averaged_steps} steps); "
        f"{'; '.join(eta_parts)}"
    )


def _truncate(value: str, width: int) -> str:
    if len(value) <= width:
        return value
    if width <= 1:
        return value[:width]
    return value[: width - 1] + "."


def _visible_columns(columns: Sequence[str], formatted_rows: Sequence[Sequence[str]], max_width: int | None) -> tuple[str, ...]:
    if max_width is None or not columns:
        return tuple(columns)
    widths = [max(len(column), *(len(row[i]) for row in formatted_rows)) for i, column in enumerate(columns)]
    visible = list(columns)
    while len(visible) > 1 and sum(widths[: len(visible)]) + 2 * (len(visible) - 1) > max_width:
        visible.pop()
    return tuple(visible)


def render_table(
    log: TrainingLog,
    columns: Sequence[str],
    last: int | None = None,
    max_width: int | None = None,
) -> str:
    rows = log.rows[-last:] if last else log.rows
    formatted = tuple(tuple(format_value(column, row.get(column, "")) for column in columns) for row in rows)
    visible = _visible_columns(columns, formatted, max_width)
    n_visible = len(visible)
    formatted = tuple(row[:n_visible] for row in formatted)
    widths = [max(len(column), *(len(row[i]) for row in formatted)) for i, column in enumerate(visible)]

    def render_line(cells: Iterable[str]) -> str:
        return "  ".join(_truncate(cell, widths[i]).rjust(widths[i]) for i, cell in enumerate(cells))

    lines = [render_line(visible), render_line("-" * width for width in widths)]
    lines.extend(render_line(row) for row in formatted)
    if len(visible) < len(columns):
        lines.append(f"[{len(columns) - len(visible)} columns hidden; widen terminal or use --columns/--all]")
    return "\n".join(lines)


def _print_snapshot(path: Path, args: argparse.Namespace) -> tuple[tuple[str, ...], int]:
    log = read_training_log(path)
    columns = choose_columns(log, requested=args.columns, show_all=args.all)
    width = args.width or shutil.get_terminal_size(fallback=(120, 24)).columns
    print(render_table(log, columns, last=args.last, max_width=width))
    return columns, len(log.rows)


def _wait_for_log(path: Path, interval: float) -> None:
    if path.exists():
        return
    print(f"waiting for training log: {path}", flush=True)
    while not path.exists():
        time.sleep(interval)


def follow(path: Path, args: argparse.Namespace) -> None:
    _wait_for_log(path, args.interval)
    _, seen = _print_snapshot(path, args)
    run_info = load_run_step_info(path)
    tracker = SpeedTracker(
        steps_per_epoch=run_info.steps_per_epoch,
        events_per_step=run_info.events_per_step,
        max_steps=run_info.max_steps,
        window=args.speed_window,
    )
    tracker.observe_rows(read_training_log(path).rows, observed_at=time.monotonic())
    while True:
        time.sleep(args.interval)
        log = read_training_log(path)
        if len(log.rows) <= seen:
            continue
        estimate = tracker.observe_rows(log.rows[seen:], observed_at=time.monotonic())
        columns = choose_columns(log, requested=args.columns, show_all=args.all)
        width = args.width or shutil.get_terminal_size(fallback=(120, 24)).columns
        print()
        print(render_table(TrainingLog(path, log.fieldnames, log.rows[seen:]), columns, max_width=width))
        speed_line = format_speed_estimate(estimate, logged_events_per_second=_latest_logged_events_per_second(log.rows[seen:]))
        if speed_line:
            print(speed_line)
        seen = len(log.rows)


def _to_int(value: object) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _to_float(value: object) -> float | None:
    if value is None or value == "":
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _latest_logged_events_per_second(rows: Sequence[dict[str, str]]) -> float | None:
    for row in reversed(rows):
        for key in ("train/events_per_s", "events_per_s"):
            value = _to_float(row.get(key))
            if value is not None:
                return value
    return None


def _latest_step_point(rows: Sequence[dict[str, str]], observed_at: float) -> _StepPoint | None:
    latest: _StepPoint | None = None
    for row in rows:
        step = _to_int(row.get("step"))
        epoch = _to_int(row.get("epoch"))
        if step is None or epoch is None:
            continue
        if latest is None or step >= latest.step:
            latest = _StepPoint(step=step, epoch=epoch, observed_at=observed_at)
    return latest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Pretty-print or follow a GENIE NUTMEG training_log.csv.")
    parser.add_argument("path", nargs="?", help="training_log.csv path; defaults to the newest artifacts/*/diagnostics log")
    parser.add_argument("-f", "--follow", action="store_true", help="keep watching for appended rows")
    parser.add_argument("-n", "--last", type=int, default=20, help="number of most recent rows to show first; use 0 for all rows")
    parser.add_argument("--all", action="store_true", help="show every CSV column instead of the default training dashboard columns")
    parser.add_argument("--columns", type=parse_columns, help="comma-separated column list to show")
    parser.add_argument("--interval", type=float, default=2.0, help="seconds between checks in --follow mode")
    parser.add_argument("--speed-window", type=int, default=5, help="number of recent log updates to average for speed estimates")
    parser.add_argument("--width", type=int, help="render width; defaults to the current terminal width")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    path = Path(args.path) if args.path else discover_latest_log()
    if args.last < 0:
        parser.error("--last must be non-negative")
    if args.speed_window <= 0:
        parser.error("--speed-window must be positive")
    if args.follow:
        follow(path, args)
    else:
        _print_snapshot(path, args)


if __name__ == "__main__":
    main()
