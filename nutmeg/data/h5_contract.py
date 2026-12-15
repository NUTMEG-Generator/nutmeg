from __future__ import annotations

import argparse
import hashlib
import importlib.resources
import json
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

CONTRACT_ATTR_PREFIX = "nutmeg_h5_"
CONTRACT_NAME_ATTR = f"{CONTRACT_ATTR_PREFIX}contract_name"
CONTRACT_VERSION_ATTR = f"{CONTRACT_ATTR_PREFIX}contract_version"
CONTRACT_HASH_ATTR = f"{CONTRACT_ATTR_PREFIX}contract_hash"
CONTRACT_JSON_ATTR = f"{CONTRACT_ATTR_PREFIX}contract_json"
CONTRACT_WRITER_ATTR = f"{CONTRACT_ATTR_PREFIX}writer"
CONTRACT_GIT_COMMIT_ATTR = f"{CONTRACT_ATTR_PREFIX}git_commit"
CONTRACT_CREATED_AT_ATTR = f"{CONTRACT_ATTR_PREFIX}created_at_utc"
CONTRACT_MIGRATION_HISTORY_ATTR = f"{CONTRACT_ATTR_PREFIX}migration_history_json"

STATUS_STAMPED = "stamped"
STATUS_LEGACY_UNSTAMPED = "legacy_unstamped"
STATUS_INVALID_METADATA = "invalid_metadata"

DEFAULT_CONTRACTS_ROOT = importlib.resources.files("nutmeg.data").joinpath("reference", "h5_contracts")


class H5ContractError(ValueError):
    """Raised when an HDF5 file does not satisfy a requested contract check."""


@dataclass(frozen=True)
class H5RateContractSummary:
    root_attrs: dict[str, Any] = field(default_factory=dict)
    split_rate_attrs: dict[str, dict[str, Any]] = field(default_factory=dict)
    group_count: int | None = None
    normalization_count: int | None = None
    group_stats_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "root_attrs": self.root_attrs,
            "split_rate_attrs": self.split_rate_attrs,
            "group_count": self.group_count,
            "normalization_count": self.normalization_count,
            "group_stats_counts": self.group_stats_counts,
        }


@dataclass(frozen=True)
class H5ContractInfo:
    path: str | None
    status: str
    name: str | None
    version: str | None
    contract_hash: str | None
    contract_json_hash: str | None
    root_attrs: dict[str, Any]
    split_groups: list[str]
    rate_contract: H5RateContractSummary | None
    migration_history: list[Any]
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def is_stamped(self) -> bool:
        return self.status == STATUS_STAMPED

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "status": self.status,
            "name": self.name,
            "version": self.version,
            "contract_hash": self.contract_hash,
            "contract_json_hash": self.contract_json_hash,
            "root_attrs": self.root_attrs,
            "split_groups": self.split_groups,
            "rate_contract": self.rate_contract.to_dict() if self.rate_contract is not None else None,
            "migration_history": self.migration_history,
            "warnings": self.warnings,
            "errors": self.errors,
        }


def canonical_contract_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=_json_default)


def contract_hash(payload: Any) -> str:
    digest = hashlib.sha256(canonical_contract_json(payload).encode("utf-8")).hexdigest()
    return f"sha256:{digest}"


def _contract_spec_resource(
    name: str,
    version: str,
    *,
    contracts_root: str | Path | None = None,
) -> Any:
    if contracts_root is not None:
        return Path(contracts_root) / name / f"{version}.yaml"
    return DEFAULT_CONTRACTS_ROOT.joinpath(name, f"{version}.yaml")


def contract_spec_path(
    name: str,
    version: str,
    *,
    contracts_root: str | Path | None = None,
) -> Path:
    resource = _contract_spec_resource(name, version, contracts_root=contracts_root)
    return resource if isinstance(resource, Path) else Path(str(resource))


def load_contract_spec(
    name: str,
    version: str,
    *,
    contracts_root: str | Path | None = None,
) -> dict[str, Any]:
    import yaml

    resource = _contract_spec_resource(name, version, contracts_root=contracts_root)
    text = resource.read_text(encoding="utf-8")
    payload = yaml.safe_load(text) or {}
    if not isinstance(payload, Mapping):
        raise H5ContractError(f"H5 contract spec must be a mapping: {resource}")
    return dict(payload)


def known_contract_hash(
    name: str,
    version: str,
    *,
    contracts_root: str | Path | None = None,
) -> str:
    return contract_hash(load_contract_spec(name, version, contracts_root=contracts_root))


def stamp_h5_contract(
    handle: Any,
    *,
    name: str,
    version: str,
    writer: str,
    git_commit: str | None = None,
    migration_history: Sequence[Mapping[str, Any]] = (),
    contracts_root: str | Path | None = None,
) -> str:
    """Stamp an open H5 root with an immutable checked-in contract spec."""

    payload = load_contract_spec(name, version, contracts_root=contracts_root)
    payload_json = canonical_contract_json(payload)
    payload_hash = contract_hash(payload)
    handle.attrs[CONTRACT_NAME_ATTR] = str(name)
    handle.attrs[CONTRACT_VERSION_ATTR] = str(version)
    handle.attrs[CONTRACT_HASH_ATTR] = payload_hash
    handle.attrs[CONTRACT_JSON_ATTR] = payload_json
    handle.attrs[CONTRACT_WRITER_ATTR] = str(writer)
    handle.attrs[CONTRACT_CREATED_AT_ATTR] = datetime.now(timezone.utc).isoformat()
    handle.attrs[CONTRACT_MIGRATION_HISTORY_ATTR] = canonical_contract_json(list(migration_history))
    if git_commit:
        handle.attrs[CONTRACT_GIT_COMMIT_ATTR] = str(git_commit)
    return payload_hash


def is_known_contract(
    name: str | None,
    version: str | None,
    *,
    contracts_root: str | Path | None = None,
) -> bool:
    if not name or not version:
        return False
    resource = _contract_spec_resource(name, version, contracts_root=contracts_root)
    return bool(resource.is_file())


def read_h5_contract(
    source: str | Path | Any,
    *,
    split: str | None = None,
) -> H5ContractInfo:
    """Read the NUTMEG H5 contract stamp and summarize rate metadata."""

    if _looks_like_h5_handle(source):
        return _read_h5_contract_from_handle(source, path=None, split=split)

    import h5py

    path = Path(source).expanduser()
    with h5py.File(path, "r") as handle:
        return _read_h5_contract_from_handle(handle, path=str(path), split=split)


def validate_h5_contract(
    source: str | Path | Any,
    *,
    expected_name: str | None = None,
    expected_version: str | None = None,
    expected_hash: str | None = None,
    allow_legacy: bool = False,
    require_known: bool = False,
    split: str | None = None,
    contracts_root: str | Path | None = None,
) -> H5ContractInfo:
    info = read_h5_contract(source, split=split)
    errors = list(info.errors)

    if info.status == STATUS_LEGACY_UNSTAMPED and not allow_legacy:
        errors.append("missing NUTMEG H5 contract stamp")
    if expected_name is not None and info.name != expected_name:
        errors.append(f"expected contract name {expected_name!r}, found {info.name!r}")
    if expected_version is not None and info.version != expected_version:
        errors.append(f"expected contract version {expected_version!r}, found {info.version!r}")
    if expected_hash is not None and info.contract_hash != expected_hash:
        errors.append(f"expected contract hash {expected_hash!r}, found {info.contract_hash!r}")
    known = (
        is_known_contract(info.name, info.version, contracts_root=contracts_root)
        if info.status == STATUS_STAMPED
        else False
    )
    if require_known and info.status == STATUS_STAMPED and not known:
        errors.append(f"unknown H5 contract {info.name!r} version {info.version!r}")
    if require_known and info.status == STATUS_STAMPED and known:
        expected_known_hash = known_contract_hash(
            info.name or "", info.version or "", contracts_root=contracts_root
        )
        if info.contract_hash != expected_known_hash:
            errors.append(
                "stamped contract hash does not match checked-out spec: "
                f"expected {expected_known_hash!r}, found {info.contract_hash!r}"
            )

    if errors:
        raise H5ContractError("; ".join(errors))
    return info


def audit_h5_tree(
    root: str | Path,
    *,
    expected_name: str | None = "gst_event_shard",
    expected_version: str | None = "2.0.0",
    require_known: bool = True,
    allow_legacy: bool = False,
) -> dict[str, Any]:
    """Audit all ``*.h5`` / ``*.hdf5`` shards under ``root`` against H5 v2 structural invariants."""
    import h5py

    root_path = Path(root).expanduser()
    shards = sorted(
        p
        for p in (*root_path.rglob("*.h5"), *root_path.rglob("*.hdf5"))
        if p.is_file() and not p.name.startswith(".")
    )
    records: list[dict[str, Any]] = []
    status_counts: Counter[str] = Counter()
    for shard in shards:
        try:
            info = validate_h5_contract(
                shard,
                expected_name=expected_name,
                expected_version=expected_version,
                allow_legacy=allow_legacy,
                require_known=require_known,
            )
            with h5py.File(shard, "r") as handle:
                if info.version and info.version.startswith("2"):
                    if "particle_signatures" not in handle:
                        raise H5ContractError("v2 shard missing /particle_signatures group")
                for split in info.split_groups:
                    grp = handle[split]
                    if not bool(grp.attrs.get("nutmeg_shard_complete", False)):
                        raise H5ContractError(f"split {split!r} missing nutmeg_shard_complete=True")
                    if "initial_pdg" not in grp or "final_pdg" not in grp:
                        raise H5ContractError(f"split {split!r} missing initial_pdg/final_pdg")
            records.append({"path": str(shard), "status": "ok", "contract": info.to_dict()})
            status_counts["ok"] += 1
        except Exception as exc:
            records.append({"path": str(shard), "status": "error", "error": str(exc)})
            status_counts["error"] += 1
    return {
        "root": str(root_path),
        "files": records,
        "summary": {
            "total_files": len(records),
            "status_counts": dict(status_counts),
        },
    }


def _read_h5_contract_from_handle(
    handle: Any,
    *,
    path: str | None,
    split: str | None,
) -> H5ContractInfo:
    import h5py

    root_attrs = _read_attrs(handle.attrs)
    name = _as_optional_str(root_attrs.get(CONTRACT_NAME_ATTR))
    version = _as_optional_str(root_attrs.get(CONTRACT_VERSION_ATTR))
    h5_hash = _as_optional_str(root_attrs.get(CONTRACT_HASH_ATTR))
    contract_json_raw = _as_optional_str(root_attrs.get(CONTRACT_JSON_ATTR))
    migration_history_raw = _as_optional_str(root_attrs.get(CONTRACT_MIGRATION_HISTORY_ATTR))
    warnings: list[str] = []
    errors: list[str] = []

    stamp_fields = [name, version, h5_hash, contract_json_raw]
    if any(value is not None for value in stamp_fields):
        if name and version and h5_hash:
            status = STATUS_STAMPED
        else:
            status = STATUS_INVALID_METADATA
            errors.append(
                "partial NUTMEG H5 contract stamp; expected contract_name, "
                "contract_version, and contract_hash together"
            )
    else:
        status = STATUS_LEGACY_UNSTAMPED

    parsed_contract_json: Any | None = None
    contract_json_hash: str | None = None
    if contract_json_raw:
        try:
            parsed_contract_json = json.loads(contract_json_raw)
            contract_json_hash = contract_hash(parsed_contract_json)
        except json.JSONDecodeError as exc:
            errors.append(f"invalid {CONTRACT_JSON_ATTR}: {exc}")
    if contract_json_hash and h5_hash and contract_json_hash != h5_hash:
        warnings.append(
            f"{CONTRACT_HASH_ATTR} does not match {CONTRACT_JSON_ATTR}: "
            f"{h5_hash!r} != {contract_json_hash!r}"
        )

    migration_history = _parse_json_list(migration_history_raw, CONTRACT_MIGRATION_HISTORY_ATTR, errors)

    split_groups = [
        key
        for key in handle.keys()
        if key not in {"rate", "particle_signatures", "source_files"} and isinstance(handle[key], h5py.Group)
    ]
    if split is not None and split not in split_groups:
        warnings.append(f"requested split {split!r} is not present")

    rate_summary = _read_rate_contract_summary(handle, [split] if split else split_groups)
    return H5ContractInfo(
        path=path,
        status=status,
        name=name,
        version=version,
        contract_hash=h5_hash,
        contract_json_hash=contract_json_hash,
        root_attrs=root_attrs,
        split_groups=split_groups,
        rate_contract=rate_summary,
        migration_history=migration_history,
        warnings=warnings,
        errors=errors,
    )


def _read_rate_contract_summary(handle: Any, split_names: Sequence[str | None]) -> H5RateContractSummary | None:
    import h5py

    if "rate" not in handle or not isinstance(handle["rate"], h5py.Group):
        return None
    root = handle["rate"]
    group_count = _dataset_len(root, "groups/group_id")
    normalization_count = _dataset_len(root, "normalization/norm_group_id")
    group_stats_counts: dict[str, int] = {}
    if "group_stats" in root and isinstance(root["group_stats"], h5py.Group):
        for split in root["group_stats"].keys():
            count = _dataset_len(root["group_stats"], f"{split}/group_id")
            if count is not None:
                group_stats_counts[split] = count

    split_rate_attrs: dict[str, dict[str, Any]] = {}
    for split in split_names:
        if split is None or split not in handle:
            continue
        group = handle[split]
        if "rate" in group and isinstance(group["rate"], h5py.Group):
            split_rate_attrs[split] = _read_attrs(group["rate"].attrs)

    return H5RateContractSummary(
        root_attrs=_read_attrs(root.attrs),
        split_rate_attrs=split_rate_attrs,
        group_count=group_count,
        normalization_count=normalization_count,
        group_stats_counts=group_stats_counts,
    )


def _dataset_len(group: Any, key: str) -> int | None:
    if key not in group:
        return None
    ds = group[key]
    if not getattr(ds, "shape", None):
        return None
    return int(ds.shape[0])


def _read_attrs(attrs: Any) -> dict[str, Any]:
    return {str(key): _h5_value_to_python(value) for key, value in attrs.items()}


def _h5_value_to_python(value: Any) -> Any:
    try:
        import numpy as np
    except Exception:  # pragma: no cover
        np = None

    if isinstance(value, bytes):
        return value.decode("utf-8")
    if np is not None and isinstance(value, np.generic):
        return _h5_value_to_python(value.item())
    if np is not None and isinstance(value, np.ndarray):
        if value.shape == ():
            return _h5_value_to_python(value.item())
        return [_h5_value_to_python(item) for item in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [_h5_value_to_python(item) for item in value]
    return value


def _as_optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value)
    return text if text else None


def _parse_json_list(raw: str | None, attr_name: str, errors: list[str]) -> list[Any]:
    if raw is None:
        return []
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        errors.append(f"invalid {attr_name}: {exc}")
        return []
    if not isinstance(parsed, list):
        errors.append(f"{attr_name} must contain a JSON list")
        return []
    return parsed


def _looks_like_h5_handle(value: Any) -> bool:
    return hasattr(value, "attrs") and hasattr(value, "keys") and not isinstance(value, (str, Path))


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    try:
        import numpy as np
    except Exception:  # pragma: no cover
        np = None
    if np is not None and isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"object of type {type(value).__name__} is not JSON serializable")


def _print_text(info: H5ContractInfo) -> None:
    print(f"path: {info.path or '<open handle>'}")
    print(f"status: {info.status}")
    if info.name or info.version or info.contract_hash:
        print(f"contract: {info.name or '<missing>'} {info.version or '<missing>'}")
        print(f"contract_hash: {info.contract_hash or '<missing>'}")
    if info.contract_json_hash:
        print(f"contract_json_hash: {info.contract_json_hash}")
    print(f"splits: {', '.join(info.split_groups) if info.split_groups else '<none>'}")
    if info.rate_contract is not None:
        root = info.rate_contract.root_attrs
        print("rate_contract:")
        print(f"  contract_version: {root.get('contract_version', '<missing>')}")
        print(f"  rate_supervision: {root.get('rate_supervision', '<missing>')}")
        print(f"  rate_contract_hash: {root.get('rate_contract_hash', '<missing>')}")
        print(f"  groups: {info.rate_contract.group_count}")
        print(f"  normalization_rows: {info.rate_contract.normalization_count}")
        for split, attrs in sorted(info.rate_contract.split_rate_attrs.items()):
            print(f"  {split}.rate_event_weight_kind: {attrs.get('rate_event_weight_kind', '<missing>')}")
    if info.migration_history:
        print(f"migration_history_entries: {len(info.migration_history)}")
    for warning in info.warnings:
        print(f"warning: {warning}")
    for error in info.errors:
        print(f"error: {error}")


def main(argv: Sequence[str] | None = None, *, prog: str | None = None) -> int:
    resolved_prog = prog or (Path(sys.argv[0]).name if sys.argv and sys.argv[0] else "nutmeg h5-contract")
    parser = argparse.ArgumentParser(
        prog=resolved_prog,
        description="Inspect or validate NUTMEG v2 HDF5 contract metadata.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            f"  {resolved_prog} path/to/shard.h5\n"
            f"  {resolved_prog} path/to/shard.h5 --split train --strict --require-known\n"
            f"  {resolved_prog} path/to/shard.h5 --json"
        ),
    )
    parser.add_argument("paths", nargs="+", help="HDF5 file(s) to inspect")
    parser.add_argument("--split", help="Optional split to summarize, such as train or val")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    parser.add_argument("--expected-name", help="Require this H5 contract name")
    parser.add_argument("--expected-version", help="Require this H5 contract version")
    parser.add_argument("--expected-hash", help="Require this exact H5 contract hash")
    parser.add_argument("--strict", action="store_true", help="Fail on legacy_unstamped or invalid metadata")
    parser.add_argument(
        "--require-known",
        action="store_true",
        help="Require a checked-out contract spec and matching hash",
    )
    args = parser.parse_args(argv)

    results: list[dict[str, Any]] = []
    failed = False
    for raw_path in args.paths:
        try:
            path_obj = Path(raw_path)
            if not path_obj.exists():
                raise FileNotFoundError(f"HDF5 file not found: {raw_path}")
            if path_obj.is_dir():
                raise IsADirectoryError(f"Expected an HDF5 file, got directory: {raw_path}")
            if (
                args.strict
                or args.expected_name
                or args.expected_version
                or args.expected_hash
                or args.require_known
            ):
                info = validate_h5_contract(
                    raw_path,
                    expected_name=args.expected_name,
                    expected_version=args.expected_version,
                    expected_hash=args.expected_hash,
                    allow_legacy=not args.strict,
                    require_known=args.require_known,
                    split=args.split,
                )
            else:
                info = read_h5_contract(raw_path, split=args.split)
        except Exception as exc:
            failed = True
            if args.json:
                results.append({"path": raw_path, "error": str(exc)})
            else:
                print(f"{resolved_prog}: error: {exc}", file=sys.stderr)
            continue

        if args.json:
            results.append(info.to_dict())
        else:
            _print_text(info)
            if len(args.paths) > 1:
                print()

    if args.json:
        print(json.dumps(results if len(results) != 1 else results[0], indent=2, sort_keys=True))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
