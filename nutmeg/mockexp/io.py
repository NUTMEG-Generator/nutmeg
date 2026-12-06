from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import yaml


def write_yaml(path: str | Path, payload: Mapping[str, Any]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(yaml.safe_dump(_plain(payload), sort_keys=False, width=120), encoding="utf-8")


def read_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    if not isinstance(payload, Mapping):
        raise ValueError(f"expected YAML mapping: {path}")
    return dict(payload)


def write_npz(path: str | Path, arrays: Mapping[str, np.ndarray]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{key: np.asarray(value) for key, value in arrays.items()})


def write_summary_table(output_dir: str | Path, rows: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    out = Path(output_dir)
    summaries = out / "summaries"
    summaries.mkdir(parents=True, exist_ok=True)
    jsonl_path = summaries / "summary_table.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(_plain(row), sort_keys=True) + "\n")
    csv_path = summaries / "summary_table.csv"
    _write_csv(csv_path, rows)
    paths = {
        "jsonl": "summaries/summary_table.jsonl",
        "csv": "summaries/summary_table.csv",
    }
    parquet_path = summaries / "summary_table.parquet"
    try:
        import pandas as pd

        pd.DataFrame([_plain(row) for row in rows]).to_parquet(parquet_path)
        paths["parquet"] = "summaries/summary_table.parquet"
    except ImportError:
        note = summaries / "summary_table.parquet.unavailable.txt"
        note.write_text("Parquet summary requires optional pandas/pyarrow dependencies.\n", encoding="utf-8")
        paths["parquet_unavailable"] = "summaries/summary_table.parquet.unavailable.txt"
    return paths


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    import csv

    keys = sorted(set().union(*(row.keys() for row in rows))) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_value(row.get(key)) for key in keys})


def _csv_value(value: Any) -> Any:
    value = _plain(value)
    if isinstance(value, (list, dict)):
        return json.dumps(value, sort_keys=True)
    return value


def _plain(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value
