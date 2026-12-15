from __future__ import annotations

import errno
import os
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence, TypeVar

import h5py
import numpy as np

from .h5_contract import stamp_h5_contract
from .particle_registry import ParticleSignatureTable, build_particle_signature_table
from .remnant import ground_state_nuclear_mass, ion_pdg_code_to_AZ
from .truth_only import TRUTH_ONLY_GROUP, stamp_truth_only_group
from .vocab import (
    DYNAMIC_NUCLEUS,
    OTHER_SPECIES,
    PDG_BY_NAME,
    default_species_table,
    particle_registry_v2_species_table,
)

PROCESS_FLAG_KEYS = ("em", "cc", "nc", "qel", "mec", "res", "dis", "coh")
KINEMATIC_METADATA_KEYS = ("iev", "Q2", "W", "x", "y")
GENERATOR_WEIGHT_METADATA_KEYS = ("wght", "XSec")
DIAGNOSTIC_KEYS = (
    "n_final_raw",
    "n_final_kept",
    "was_truncated",
    "target_recoil_present",
    "target_recoil_pdg",
    "target_recoil_p4",
    "target_recoil_closure_delta",
    "target_recoil_matches_closure",
    "remnant_missing_mass",
    "remnant_missing_mass_minus_ground",
    "remnant_mass_approximated",
)
TARGET_RECOIL_DIAGNOSTIC_KEYS = (
    "target_recoil_present",
    "target_recoil_pdg",
    "target_recoil_p4",
    "target_recoil_closure_delta",
    "target_recoil_matches_closure",
)
TARGET_RECOIL_POLICY = "coherent_exact_initial_target_ion_v1"
TARGET_RECOIL_CLOSURE_ATOL_GEV = 5.0e-5
FINAL_STATE_TRUNCATION_V1 = "lepton_slot0_hadrons_momentum_desc_pre_h5_padding_v1"
FINAL_STATE_TRUNCATION_V2 = "lepton_slot0_ordinary_hadrons_momentum_desc_pre_h5_padding_v2"
# Generator-internal truth lives under a structurally labelled group that no
# training reader picks up (see nutmeg.data.truth_only).
PRE_FSI_GROUP = f"{TRUTH_ONLY_GROUP}/pre_fsi"
STRUCK_NUCLEON_GROUP = f"{TRUTH_ONLY_GROUP}/struck_nucleon"
PRE_FSI_GST_BRANCHES = ("ni", "pdgi", "Ei", "pxi", "pyi", "pzi", "hitnuc", "En", "pxn", "pyn", "pzn")
SOURCE_FILES_GROUP = "source_files"
INPUT_FORMATS = ("gst", "nuisflat")
GST_BRANCHES = (
    "neu",
    "fspl",
    "tgt",
    "Z",
    "A",
    "Ev",
    "pxv",
    "pyv",
    "pzv",
    "El",
    "pxl",
    "pyl",
    "pzl",
    "nf",
    "pdgf",
    "Ef",
    "pxf",
    "pyf",
    "pzf",
    *KINEMATIC_METADATA_KEYS,
    *GENERATOR_WEIGHT_METADATA_KEYS,
    *PROCESS_FLAG_KEYS,
)

_T = TypeVar("_T")
_R = TypeVar("_R")


@dataclass(frozen=True)
class V2DynamicSignatures:
    """Single-pass v2 conversion marker: build per-shard /particle_signatures on close()."""

    overrides: dict[int, dict[str, Any]] | None = None


_WORKER_PARTICLE_SIGNATURES: ParticleSignatureTable | V2DynamicSignatures | None = None


@dataclass(frozen=True)
class ConversionOptions:
    """Input-format and optional-content switches shared by all workers.

    NUISFLAT input (``input_format="nuisflat"``) reads ``FlatTree_VARS``
    through :mod:`nutmeg.data.nuisflat`.  ``target_recoil_policy``
    applies the ``coherent_exact_initial_target_ion_v1`` policy of the v2
    contract; ``None`` (auto) means on for v2 output (a particle-signature
    table is written) and off for legacy v1 reproduction.
    ``include_pre_fsi`` writes the generator-internal truth (pre-FSI
    primary-vertex stack and struck nucleon) under the forbidden-in-training
    group ``truth_only_not_for_training/``.
    """

    input_format: str = "gst"
    target_recoil_policy: bool | None = None
    include_pre_fsi: bool = False
    nuisflat: Any | None = None

    def __post_init__(self) -> None:
        if self.input_format not in INPUT_FORMATS:
            raise ValueError(f"unsupported input_format {self.input_format!r}; use one of {INPUT_FORMATS}")

    def nuisflat_options(self) -> Any:
        from .nuisflat import NuisflatOptions

        if self.nuisflat is None:
            return NuisflatOptions(include_pre_fsi=self.include_pre_fsi)
        return self.nuisflat


DEFAULT_CONVERSION_OPTIONS = ConversionOptions()


def resolve_target_recoil_policy(value: bool | None, *, v2: bool) -> bool:
    """Auto (``None``) = on for the v2 contract, off for legacy v1 output."""

    return bool(v2) if value is None else bool(value)
_WORKER_CONVERSION_OPTIONS: ConversionOptions = DEFAULT_CONVERSION_OPTIONS


@dataclass(frozen=True)
class GstPreprocessConfig:
    input_dir: Path
    train_output: Path
    val_output: Path
    test_output: Path
    audit_output: Path
    max_final_particles: int = 32
    seed: int = 12345
    train_fraction: float = 0.90
    val_fraction: float = 0.05
    rare_particle_min_count: int = 1000
    map_rare_particles_to_other: bool = True
    compression: str | None = "lzf"
    h5_shuffle: bool = True
    progress: bool = True
    progress_every_files: int = 1
    num_workers: int = 1
    allow_missing_generator_weight: bool = False
    particle_contract_version: str = "2.0.0"
    particle_property_overrides: dict[int, dict[str, Any]] | None = None


def gst_files(input_dir: str | Path) -> list[Path]:
    files = sorted(Path(input_dir).glob("*.gst.root"))
    if not files:
        raise FileNotFoundError(f"no *.gst.root files found in {input_dir}")
    return files


def _ensure_directory(path: Path, *, retries: int = 6) -> None:
    """Create an EOS/AFS directory while tolerating concurrent creators."""
    target = Path(path)
    retry_errnos = {errno.ENOENT, errno.EEXIST, getattr(errno, "EPROTO", 71)}
    for attempt in range(max(int(retries), 1)):
        try:
            os.makedirs(target, exist_ok=True)
            if target.is_dir():
                return
        except FileExistsError:
            # EOS can briefly report FileExistsError while stat/is_dir still has
            # a stale negative view of the directory. Wait for the directory to
            # become visible instead of letting the HDF5 open race it.
            if target.is_dir():
                return
        except OSError as exc:
            if target.is_dir():
                return
            if exc.errno not in retry_errnos:
                raise
        if attempt + 1 < max(int(retries), 1):
            time.sleep(0.2 * (attempt + 1))
            continue
        if target.is_dir():
            return
        raise FileNotFoundError(f"directory did not become visible after creation: {target}")


def _tree(path: Path):
    import uproot

    return uproot.open(path)["gst"]


def _available_branches(tree: Any, *, include_pre_fsi: bool = False) -> list[str]:
    keys = set(tree.keys())
    wanted = (*GST_BRANCHES, *PRE_FSI_GST_BRANCHES) if include_pre_fsi else GST_BRANCHES
    return [key for key in wanted if key in keys]


def _count_rows_for_file(args: tuple[str, ConversionOptions]) -> int:
    path_str, options = args
    if options.input_format == "nuisflat":
        from .nuisflat import count_kept_rows

        return count_kept_rows(path_str, options.nuisflat_options())
    return int(_tree(Path(path_str)).num_entries)


def _entry_counts(
    files: Iterable[Path],
    options: ConversionOptions | None = None,
    num_workers: int = 1,
) -> dict[Path, int]:
    """Rows each input file contributes to the output (after any row filter)."""

    paths = [Path(path) for path in files]
    opts = options or DEFAULT_CONVERSION_OPTIONS
    if opts.input_format == "gst":
        return {path: int(_tree(path).num_entries) for path in paths}
    tasks = [(str(path), opts) for path in paths]
    workers = max(int(num_workers), 1)
    if workers == 1 or len(paths) <= 1:
        return {path: _count_rows_for_file(task) for path, task in zip(paths, tasks, strict=True)}
    with ProcessPoolExecutor(max_workers=workers) as executor:
        counts = list(executor.map(_count_rows_for_file, tasks, chunksize=1))
    return dict(zip(paths, counts, strict=True))


def _split_labels(n_events: int, train_fraction: float, val_fraction: float, seed: int) -> np.ndarray:
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be between 0 and 1")
    if not 0.0 <= val_fraction < 1.0:
        raise ValueError("val_fraction must be between 0 and 1")
    if train_fraction + val_fraction >= 1.0:
        raise ValueError("train_fraction + val_fraction must be less than 1")
    perm = np.random.default_rng(seed).permutation(n_events)
    labels = np.full(n_events, 2, dtype=np.uint8)
    n_train = int(round(n_events * train_fraction))
    n_val = int(round(n_events * val_fraction))
    labels[perm[:n_train]] = 0
    labels[perm[n_train : n_train + n_val]] = 1
    return labels


def _target_like_recoil_mask(arrays: Any) -> Any:
    """Select only an explicit coherent recoil with the exact initial-target ion PDG."""
    import awkward as ak

    n = len(arrays["pdgf"])
    required = {"tgt", "A", "Z", "coh", "pdgf"}
    if not required.issubset(set(arrays.fields)):
        counts = np.asarray(ak.to_numpy(ak.num(arrays["pdgf"], axis=1)), dtype=np.int64)
        return ak.unflatten(np.zeros(int(counts.sum()), dtype=np.bool_), counts)

    target_pdg = _numpy_branch(arrays, "tgt", dtype=np.int64)
    target_A = _numpy_branch(arrays, "A", dtype=np.int64)
    target_Z = _numpy_branch(arrays, "Z", dtype=np.int64)
    coherent = _numpy_branch(arrays, "coh", dtype=np.bool_)
    valid_target = np.zeros(n, dtype=np.bool_)
    decoded_cache: dict[tuple[int, int, int], bool] = {}
    for idx, (pdg, A, Z) in enumerate(
        zip(target_pdg.tolist(), target_A.tolist(), target_Z.tolist(), strict=True)
    ):
        key = (int(pdg), int(A), int(Z))
        if key not in decoded_cache:
            decoded_cache[key] = ion_pdg_code_to_AZ(int(pdg)) == (int(A), int(Z))
        valid_target[idx] = decoded_cache[key]
    return (arrays["pdgf"] == target_pdg) & coherent & valid_target


def _count_final_pdgs_for_file(
    path: str | Path, options: ConversionOptions | None = None
) -> dict[int, int]:
    return _count_particle_pdgs_for_file(path, options, ledger_v2=False)[1]


def _count_final_pdgs_task(args: tuple[str, ConversionOptions]) -> dict[int, int]:
    return _count_final_pdgs_for_file(*args)


def count_final_pdgs(
    files: Iterable[Path], num_workers: int = 1, options: ConversionOptions | None = None
) -> dict[int, int]:
    counts: Counter[int] = Counter()
    opts = options or DEFAULT_CONVERSION_OPTIONS
    tasks = [(str(Path(path)), opts) for path in files]
    workers = max(int(num_workers), 1)
    if workers == 1:
        for task in tasks:
            counts.update(_count_final_pdgs_task(task))
        return dict(counts)

    with ProcessPoolExecutor(max_workers=workers) as executor:
        for partial in executor.map(_count_final_pdgs_task, tasks, chunksize=1):
            counts.update(partial)
    return dict(counts)


def _count_particle_pdgs_for_file(
    path: str | Path, options: ConversionOptions | None = None, *, ledger_v2: bool = True
) -> tuple[dict[int, int], dict[int, int]]:
    import awkward as ak

    opts = options or DEFAULT_CONVERSION_OPTIONS
    recoil_policy = resolve_target_recoil_policy(opts.target_recoil_policy, v2=ledger_v2)
    if opts.input_format == "nuisflat":
        from .nuisflat import count_particle_pdgs_for_file

        return count_particle_pdgs_for_file(path, opts.nuisflat_options(), target_recoil_policy=recoil_policy)
    counts: Counter[int] = Counter()
    final_counts: Counter[int] = Counter()
    tree = _tree(Path(path))
    wanted = ("neu", "tgt", "A", "Z", "coh", "fspl", "pdgf") if recoil_policy else ("neu", "tgt", "fspl", "pdgf")
    keys = [key for key in wanted if key in tree.keys()]
    arrays = tree.arrays(keys, library="ak")
    for key in ("neu", "tgt", "fspl"):
        if key in arrays.fields:
            values = [int(value) for value in ak.to_list(arrays[key])]
            counts.update(values)
            if key == "fspl":
                final_counts.update(values)
    if "pdgf" in arrays.fields:
        pdgf = arrays["pdgf"]
        if recoil_policy:
            pdgf = pdgf[~_target_like_recoil_mask(arrays)]
        values = [int(value) for value in ak.to_list(ak.flatten(pdgf))]
        counts.update(values)
        final_counts.update(values)
    return dict(counts), dict(final_counts)


def _count_particle_pdgs_task(
    args: tuple[str, ConversionOptions],
) -> tuple[dict[int, int], dict[int, int]]:
    return _count_particle_pdgs_for_file(*args)


def count_particle_pdgs(
    files: Iterable[Path], num_workers: int = 1, options: ConversionOptions | None = None
) -> dict[int, int]:
    return count_particle_and_final_pdgs(files, num_workers=num_workers, options=options)[0]


def count_particle_and_final_pdgs(
    files: Iterable[Path], num_workers: int = 1, options: ConversionOptions | None = None
) -> tuple[dict[int, int], dict[int, int]]:
    counts: Counter[int] = Counter()
    final_counts: Counter[int] = Counter()
    opts = options or DEFAULT_CONVERSION_OPTIONS
    tasks = [(str(Path(path)), opts) for path in files]
    workers = max(int(num_workers), 1)
    if workers == 1:
        for task in tasks:
            all_partial, final_partial = _count_particle_pdgs_task(task)
            counts.update(all_partial)
            final_counts.update(final_partial)
        return dict(counts), dict(final_counts)
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for all_partial, final_partial in executor.map(
            _count_particle_pdgs_task, tasks, chunksize=1
        ):
            counts.update(all_partial)
            final_counts.update(final_partial)
    return dict(counts), dict(final_counts)


def _initialize_conversion_worker(
    particle_signatures: ParticleSignatureTable | V2DynamicSignatures | None,
    options: ConversionOptions | None = None,
) -> None:
    """Install the immutable dataset signature table once per worker process."""

    global _WORKER_PARTICLE_SIGNATURES, _WORKER_CONVERSION_OPTIONS
    _WORKER_PARTICLE_SIGNATURES = particle_signatures
    _WORKER_CONVERSION_OPTIONS = options or DEFAULT_CONVERSION_OPTIONS


_USE_WORKER_SIGNATURES = "__worker_particle_signatures__"


def read_input_arrays(
    path: str | Path,
    options: ConversionOptions | None = None,
    piece: tuple[int, int] | None = None,
) -> tuple[Any, dict[str, Any] | None]:
    """GST-named awkward record for one input file (or entry range) plus extras."""

    opts = options or DEFAULT_CONVERSION_OPTIONS
    path = Path(path)
    if opts.input_format == "nuisflat":
        from .nuisflat import read_nuisflat_file

        start, stop = piece if piece is not None else (None, None)
        return read_nuisflat_file(path, opts.nuisflat_options(), entry_start=start, entry_stop=stop)
    if piece is not None:
        raise ValueError("entry-range pieces are only supported for nuisflat input")
    tree = _tree(path)
    return tree.arrays(_available_branches(tree, include_pre_fsi=opts.include_pre_fsi), library="ak"), None


def _convert_file_task(
    args: tuple[str, tuple[int, ...], int, bool]
    | tuple[str, tuple[int, ...], int, bool, ParticleSignatureTable | None]
    | tuple[str, tuple[int, ...], int, bool, ParticleSignatureTable | None, ConversionOptions],
) -> tuple[str, dict[str, Any], float]:
    piece = None
    if len(args) == 7:
        path_str, keep_pdgs_tuple, max_final, allow_missing_generator_weight, signatures, options, piece = args
        if isinstance(signatures, str) and signatures == _USE_WORKER_SIGNATURES:
            signatures = _WORKER_PARTICLE_SIGNATURES
        if options is None:
            options = _WORKER_CONVERSION_OPTIONS
    elif len(args) == 6:
        path_str, keep_pdgs_tuple, max_final, allow_missing_generator_weight, signatures, options = args
    elif len(args) == 5:
        path_str, keep_pdgs_tuple, max_final, allow_missing_generator_weight, signatures = args
        options = DEFAULT_CONVERSION_OPTIONS
    else:
        path_str, keep_pdgs_tuple, max_final, allow_missing_generator_weight = args
        signatures = _WORKER_PARTICLE_SIGNATURES
        options = _WORKER_CONVERSION_OPTIONS
    path = Path(path_str)
    start = time.monotonic()
    arrays, extra = read_input_arrays(path, options, piece)
    chunk = _convert_arrays(
        arrays,
        path.name,
        set(keep_pdgs_tuple),
        int(max_final),
        allow_missing_generator_weight=bool(allow_missing_generator_weight),
        particle_signatures=signatures,
        target_recoil_policy=options.target_recoil_policy,
        include_pre_fsi=bool(options.include_pre_fsi),
        extra=extra,
    )
    return path_str, chunk, time.monotonic() - start


def _ordered_executor_map(
    executor: Any,
    func: Callable[[_T], _R],
    items: Sequence[_T],
    *,
    max_buffered: int,
) -> Iterable[_R]:
    total = len(items)
    max_in_flight_or_buffered = max(int(max_buffered), 1)
    pending: dict[Any, int] = {}
    completed: dict[int, _R] = {}
    next_submit = 0
    next_yield = 0

    def submit_until_capacity() -> None:
        nonlocal next_submit
        while next_submit < total and len(pending) + len(completed) < max_in_flight_or_buffered:
            future = executor.submit(func, items[next_submit])
            pending[future] = next_submit
            next_submit += 1

    submit_until_capacity()
    while next_yield < total:
        while next_yield in completed:
            yield completed.pop(next_yield)
            next_yield += 1
            submit_until_capacity()
        if next_yield >= total:
            break
        if not pending:
            submit_until_capacity()
        done, _pending = wait(tuple(pending), return_when=FIRST_COMPLETED)
        for future in done:
            index = pending.pop(future)
            completed[index] = future.result()
        submit_until_capacity()


def _iter_converted_files(
    files: list[Path],
    keep_pdgs: set[int],
    max_final: int,
    num_workers: int,
    allow_missing_generator_weight: bool = False,
    particle_signatures: ParticleSignatureTable | V2DynamicSignatures | None = None,
    options: ConversionOptions | None = None,
) -> Iterable[tuple[Path, dict[str, Any], float]]:
    workers = max(int(num_workers), 1)
    opts = options or DEFAULT_CONVERSION_OPTIONS
    keep_tuple = tuple(sorted(int(pdg) for pdg in keep_pdgs))
    pieces: list[tuple[Path, tuple[int, int] | None]] = [(Path(path), None) for path in files]
    if opts.input_format == "nuisflat" and int(opts.nuisflat_options().piece_entries) > 0:
        from .nuisflat import file_entry_pieces

        step = int(opts.nuisflat_options().piece_entries)
        pieces = [(Path(path), piece) for path in files for piece in file_entry_pieces(path, step)]
    if workers == 1:
        for path, piece in pieces:
            path_str, chunk, elapsed = _convert_file_task(
                (
                    str(path),
                    keep_tuple,
                    int(max_final),
                    bool(allow_missing_generator_weight),
                    particle_signatures,
                    opts,
                    piece,
                )
            )
            yield Path(path_str), chunk, elapsed
        return

    if opts.input_format == "gst":
        tasks: list[tuple[Any, ...]] = [
            (str(path), keep_tuple, int(max_final), bool(allow_missing_generator_weight))
            for path, _piece in pieces
        ]
    else:
        tasks = [
            (
                str(path),
                keep_tuple,
                int(max_final),
                bool(allow_missing_generator_weight),
                _USE_WORKER_SIGNATURES,
                None,
                piece,
            )
            for path, piece in pieces
        ]
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_initialize_conversion_worker,
        initargs=(particle_signatures, opts),
    ) as executor:
        for path_str, chunk, elapsed in _ordered_executor_map(
            executor,
            _convert_file_task,
            tasks,
            max_buffered=workers * 2,
        ):
            yield Path(path_str), chunk, elapsed


def allowed_model_pdgs(
    pdg_counts: dict[int, int],
    rare_particle_min_count: int = 1000,
    map_rare_particles_to_other: bool = True,
) -> set[int]:
    species = default_species_table()
    allowed: set[int] = set()
    for pdg, count in pdg_counts.items():
        if pdg not in species.pdg_to_id:
            continue
        if map_rare_particles_to_other and int(count) < rare_particle_min_count:
            continue
        allowed.add(int(pdg))
    return allowed


def build_v2_particle_signatures(
    pdgs: Iterable[int],
    *,
    overrides: dict[int, dict[str, Any]] | None = None,
) -> ParticleSignatureTable:
    species = particle_registry_v2_species_table()
    named_species_ids = {
        int(record.pdg): int(record.species_id)
        for record in species.records
        if record.name not in {DYNAMIC_NUCLEUS, OTHER_SPECIES}
    }
    return build_particle_signature_table(
        pdgs,
        named_species_ids=named_species_ids,
        dynamic_nucleus_species_id=species.encode_name(DYNAMIC_NUCLEUS),
        other_species_id=species.encode_name(OTHER_SPECIES),
        overrides=overrides,
    )


def _pdg_quantum_numbers(pdg: int) -> tuple[float, float]:
    ion_AZ = ion_pdg_code_to_AZ(pdg)
    if ion_AZ is not None:
        A, Z = ion_AZ
        return float(A), float(Z)
    species = default_species_table()
    sid = species.pdg_to_id.get(int(pdg))
    if sid is not None:
        props = species.properties_for_id(sid)
        return float(props.baryon_number), float(props.charge_e)
    # Common GST particles absent from the compact model vocabulary.
    overrides = {
        3122: (1.0, 0.0),
        3222: (1.0, 1.0),
        3112: (1.0, -1.0),
        3212: (1.0, 0.0),
        -311: (0.0, 0.0),
        130: (0.0, 0.0),
    }
    return overrides.get(int(pdg), (0.0, 0.0))


def _mass_from_table_or_approximation(A: int, Z: int) -> tuple[float, bool]:
    try:
        return ground_state_nuclear_mass(A, Z, allow_approximation=False), False
    except KeyError:
        return ground_state_nuclear_mass(A, Z, allow_approximation=True), True


def _target_mass(A: int, Z: int, target_pdg: int) -> tuple[float, bool]:
    ion_AZ = ion_pdg_code_to_AZ(target_pdg)
    if ion_AZ is not None:
        A, Z = ion_AZ
    try:
        return ground_state_nuclear_mass(A, Z, allow_approximation=False), False
    except KeyError:
        pass
    species = default_species_table()
    sid = species.pdg_to_id.get(int(target_pdg))
    if sid is not None:
        mass = float(species.properties_for_id(sid).mass_GeV)
        if mass > 0.0:
            return mass, True
    return ground_state_nuclear_mass(A, Z, allow_approximation=True), True


def _ground_mass(A: int, Z: int) -> tuple[float, bool]:
    return _mass_from_table_or_approximation(A, Z)


def _empty_chunk(
    n: int,
    max_final: int,
    *,
    include_particle_signatures: bool = False,
    include_target_recoil: bool = False,
) -> dict[str, np.ndarray]:
    output = {
        "initial_pdg": np.zeros((n, 2), dtype=np.int64),
        "initial_p4": np.zeros((n, 2, 4), dtype=np.float32),
        "initial_mask": np.ones((n, 2), dtype=np.bool_),
        "final_pdg": np.zeros((n, max_final), dtype=np.int64),
        "final_p3": np.zeros((n, max_final, 3), dtype=np.float32),
        "final_p4": np.zeros((n, max_final, 4), dtype=np.float32),
        "final_mask": np.zeros((n, max_final), dtype=np.bool_),
        "remnant_present": np.zeros(n, dtype=np.bool_),
        "remnant_A": np.zeros(n, dtype=np.int64),
        "remnant_Z": np.zeros(n, dtype=np.int64),
        "remnant_N": np.zeros(n, dtype=np.int64),
        "remnant_ground_mass": np.zeros(n, dtype=np.float32),
        "remnant_p3": np.zeros((n, 3), dtype=np.float32),
        "remnant_excitation": np.zeros(n, dtype=np.float32),
        "remnant_valid_AZ": np.zeros(n, dtype=np.bool_),
        "remnant_valid_closure": np.zeros(n, dtype=np.bool_),
        "n_final_raw": np.zeros(n, dtype=np.int64),
        "n_final_kept": np.zeros(n, dtype=np.int64),
        "was_truncated": np.zeros(n, dtype=np.bool_),
        "remnant_missing_mass": np.zeros(n, dtype=np.float32),
        "remnant_missing_mass_minus_ground": np.zeros(n, dtype=np.float32),
        "remnant_mass_approximated": np.zeros(n, dtype=np.bool_),
    }
    if include_target_recoil:
        output.update(
            {
                "target_recoil_present": np.zeros(n, dtype=np.bool_),
                "target_recoil_pdg": np.zeros(n, dtype=np.int64),
                "target_recoil_p4": np.zeros((n, 4), dtype=np.float32),
                "target_recoil_closure_delta": np.zeros((n, 4), dtype=np.float32),
                "target_recoil_matches_closure": np.ones(n, dtype=np.bool_),
            }
        )
    if include_particle_signatures:
        output.update(
            {
                "initial_property_signature_id": np.zeros((n, 2), dtype=np.uint32),
                "initial_instance_mass_GeV": np.zeros((n, 2), dtype=np.float32),
                "initial_instance_mass_valid": np.zeros((n, 2), dtype=np.bool_),
                "final_property_signature_id": np.zeros((n, max_final), dtype=np.uint32),
                "final_instance_mass_GeV": np.zeros((n, max_final), dtype=np.float32),
                "final_instance_mass_valid": np.zeros((n, max_final), dtype=np.bool_),
            }
        )
    return output


def _invariant_mass_from_p4(p4: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(p4, dtype=np.float64)
    active = np.asarray(mask, dtype=np.bool_)
    m2 = np.square(values[..., 0]) - np.square(values[..., 1:4]).sum(axis=-1)
    valid = active & (m2 >= -1.0e-5)
    mass = np.sqrt(np.maximum(m2, 0.0))
    return np.where(valid, mass, 0.0).astype(np.float32), valid.astype(np.bool_)


def _numpy_branch(arrays: Any, key: str, dtype: Any | None = None) -> np.ndarray:
    import awkward as ak

    values = ak.to_numpy(arrays[key])
    return np.asarray(values, dtype=dtype) if dtype is not None else np.asarray(values)


def _padded_branch(arrays: Any, key: str, width: int, dtype: Any, fill_value: float | int = 0) -> np.ndarray:
    import awkward as ak

    n = len(arrays[key])
    if width <= 0:
        return np.zeros((n, 0), dtype=dtype)
    padded = ak.pad_none(arrays[key], width, axis=1, clip=True)
    filled = ak.fill_none(padded, fill_value, axis=None)
    return np.asarray(ak.to_numpy(filled), dtype=dtype)


def _padded_jagged(values: Any, width: int, dtype: Any, fill_value: float | int = 0) -> np.ndarray:
    import awkward as ak

    n = len(values)
    if width <= 0:
        return np.zeros((n, 0), dtype=dtype)
    padded = ak.pad_none(values, width, axis=1, clip=True)
    filled = ak.fill_none(padded, fill_value, axis=None)
    return np.asarray(ak.to_numpy(filled), dtype=dtype)


def _momentum_ranked_hadron_branches(
    arrays: Any,
    width: int,
    *,
    select_mask: Any | None = None,
    names: tuple[str, str, str, str, str] = ("pdgf", "Ef", "pxf", "pyf", "pzf"),
) -> tuple[np.ndarray, np.ndarray]:
    import awkward as ak

    pdg_key, e_key, px_key, py_key, pz_key = names
    n = len(arrays[pdg_key])
    if width <= 0:
        return np.zeros((n, 0), dtype=np.int64), np.zeros((n, 0, 4), dtype=np.float32)

    def pick(key: str) -> Any:
        return arrays[key] if select_mask is None else arrays[key][select_mask]

    pdgf, Ef, pxf, pyf, pzf = (pick(key) for key in names)
    momentum2 = pxf * pxf + pyf * pyf + pzf * pzf
    order = ak.argsort(momentum2, axis=1, ascending=False, stable=True)
    ranked = ak.zip(
        {
            "pdg": pdgf[order],
            "E": Ef[order],
            "px": pxf[order],
            "py": pyf[order],
            "pz": pzf[order],
        },
        depth_limit=2,
    )
    padded = ak.pad_none(ranked, width, axis=1, clip=True)
    filled = ak.fill_none(padded, {"pdg": 0, "E": 0.0, "px": 0.0, "py": 0.0, "pz": 0.0}, axis=None)
    pdg_out = np.asarray(ak.to_numpy(filled.pdg), dtype=np.int64)
    p4_out = np.stack(
        [
            np.asarray(ak.to_numpy(filled.E), dtype=np.float32),
            np.asarray(ak.to_numpy(filled.px), dtype=np.float32),
            np.asarray(ak.to_numpy(filled.py), dtype=np.float32),
            np.asarray(ak.to_numpy(filled.pz), dtype=np.float32),
        ],
        axis=2,
    )
    return pdg_out, p4_out


def _lookup_quantum_numbers(pdgs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    unique = np.unique(np.asarray(pdgs, dtype=np.int64))
    if 0 not in unique:
        unique = np.sort(np.concatenate([unique, np.asarray([0], dtype=np.int64)]))
    baryon = np.zeros(unique.shape[0], dtype=np.float64)
    charge = np.zeros(unique.shape[0], dtype=np.float64)
    for idx, pdg in enumerate(unique):
        if int(pdg) == 0:
            continue
        baryon[idx], charge[idx] = _pdg_quantum_numbers(int(pdg))
    lookup = np.searchsorted(unique, pdgs)
    return baryon[lookup], charge[lookup]


def _convert_arrays(
    arrays: Any,
    source_file: str,
    keep_pdgs: set[int],
    max_final: int,
    *,
    allow_missing_generator_weight: bool = False,
    particle_signatures: ParticleSignatureTable | V2DynamicSignatures | None = None,
    target_recoil_policy: bool | None = None,
    include_pre_fsi: bool = False,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert one file's GST-named arrays into H5 row blocks.

    ``target_recoil_policy`` applies ``coherent_exact_initial_target_ion_v1``:
    in coherent events a final ion equal to the validated initial target is
    removed from the ordinary final state and kept in ``diagnostics/`` as an
    equality check on the anonymous remnant.  ``None`` (default) = on whenever
    ``particle_signatures`` is given (v2 contract), off for legacy v1 output.
    ``include_pre_fsi`` adds generator-internal truth under the
    forbidden-in-training group ``truth_only_not_for_training/``: the pre-FSI
    primary hadronic system (GST ``ni/pdgi/Ei/pxi/pyi/pzi``) in ``pre_fsi/``
    and the struck nucleon (GST ``hitnuc``) in ``struck_nucleon/``.  ``extra``
    carries format-specific per-row metadata, truth-only rows
    (``extra["truth_only"]``, keyed relative to the truth-only group) and a
    per-file provenance record.
    """

    import awkward as ak

    is_v2 = particle_signatures is not None
    dynamic_v2 = isinstance(particle_signatures, V2DynamicSignatures)
    target_recoil_policy = resolve_target_recoil_policy(target_recoil_policy, v2=is_v2)
    n = len(arrays["neu"])
    out = _empty_chunk(
        n,
        max_final,
        include_particle_signatures=is_v2,
        include_target_recoil=bool(target_recoil_policy),
    )
    if dynamic_v2:
        del out["initial_property_signature_id"]
        del out["final_property_signature_id"]
    other_pdg = int(PDG_BY_NAME[OTHER_SPECIES])
    source = np.asarray([source_file] * n, dtype=object)
    metadata: dict[str, np.ndarray] = {"source_file": source}
    metadata_attrs: dict[str, str] = {}
    if target_recoil_policy:
        metadata_attrs["target_recoil_policy"] = TARGET_RECOIL_POLICY
    for key in KINEMATIC_METADATA_KEYS:
        if key in arrays.fields:
            metadata[key] = _numpy_branch(arrays, key)
    if "wght" in arrays.fields:
        metadata["wght"] = _numpy_branch(arrays, "wght", dtype=np.float64)
        metadata_attrs["wght_source"] = (extra or {}).get("metadata_attrs", {}).get("wght_source", "gst:wght")
    elif allow_missing_generator_weight:
        metadata["wght"] = np.ones(n, dtype=np.float64)
        metadata_attrs["wght_source"] = "unity_fallback_missing_gst_wght"
    else:
        raise ValueError(
            "GENIE GST conversion requires branch 'wght' so generator event weights are preserved; "
            "pass allow_missing_generator_weight=True only for audited legacy or non-GENIE inputs"
        )
    if "XSec" in arrays.fields:
        metadata["XSec"] = _numpy_branch(arrays, "XSec", dtype=np.float64)
        metadata_attrs["XSec_source"] = "gst:XSec"
    else:
        metadata["XSec"] = np.full(n, np.nan, dtype=np.float64)
        metadata_attrs["XSec_source"] = (extra or {}).get("metadata_attrs", {}).get("XSec_source", "missing_gst_XSec")
    for key in PROCESS_FLAG_KEYS:
        if key in arrays.fields:
            metadata[key] = _numpy_branch(arrays, key, dtype=np.bool_)

    projectile_pdg = _numpy_branch(arrays, "neu", dtype=np.int64)
    scattered_pdg = _numpy_branch(arrays, "fspl", dtype=np.int64)
    target_pdg = _numpy_branch(arrays, "tgt", dtype=np.int64)
    A0 = _numpy_branch(arrays, "A", dtype=np.int64)
    Z0 = _numpy_branch(arrays, "Z", dtype=np.int64)

    projectile_p4 = np.stack(
        [
            _numpy_branch(arrays, "Ev", dtype=np.float32),
            _numpy_branch(arrays, "pxv", dtype=np.float32),
            _numpy_branch(arrays, "pyv", dtype=np.float32),
            _numpy_branch(arrays, "pzv", dtype=np.float32),
        ],
        axis=1,
    )
    lepton_p4 = np.stack(
        [
            _numpy_branch(arrays, "El", dtype=np.float32),
            _numpy_branch(arrays, "pxl", dtype=np.float32),
            _numpy_branch(arrays, "pyl", dtype=np.float32),
            _numpy_branch(arrays, "pzl", dtype=np.float32),
        ],
        axis=1,
    )

    target_mass = np.zeros(n, dtype=np.float32)
    target_mass_approximated = np.zeros(n, dtype=np.bool_)
    if n > 0 and bool(np.all(A0 == A0[0])) and bool(np.all(Z0 == Z0[0])) and bool(np.all(target_pdg == target_pdg[0])):
        mass, approximated = _target_mass(int(A0[0]), int(Z0[0]), int(target_pdg[0]))
        target_mass.fill(mass)
        target_mass_approximated.fill(approximated)
    else:
        target_cache: dict[tuple[int, int, int], tuple[float, bool]] = {}
        for idx, (a, z, pdg) in enumerate(zip(A0.tolist(), Z0.tolist(), target_pdg.tolist(), strict=True)):
            cache_key = (int(a), int(z), int(pdg))
            if cache_key not in target_cache:
                target_cache[cache_key] = _target_mass(*cache_key)
            mass, approximated = target_cache[cache_key]
            target_mass[idx] = mass
            target_mass_approximated[idx] = approximated

    out["initial_pdg"][:, 0] = projectile_pdg
    out["initial_pdg"][:, 1] = target_pdg
    out["initial_p4"][:, 0, :] = projectile_p4
    out["initial_p4"][:, 1, 0] = target_mass
    if is_v2:
        if not dynamic_v2 and isinstance(particle_signatures, ParticleSignatureTable):
            out["initial_property_signature_id"] = particle_signatures.signature_ids(
                out["initial_pdg"], mask=out["initial_mask"]
            )
        projectile_mass, projectile_mass_valid = _invariant_mass_from_p4(
            projectile_p4, np.ones(n, dtype=np.bool_)
        )
        out["initial_instance_mass_GeV"][:, 0] = projectile_mass
        out["initial_instance_mass_valid"][:, 0] = projectile_mass_valid
        out["initial_instance_mass_GeV"][:, 1] = target_mass
        out["initial_instance_mass_valid"][:, 1] = True

    hadron_slots = max(int(max_final) - 1, 0)
    ordinary_hadron_mask = None
    recoil_p4 = np.zeros((n, 4), dtype=np.float32)
    if target_recoil_policy:
        target_recoil_mask = _target_like_recoil_mask(arrays)
        target_recoil_counts = np.asarray(
            ak.to_numpy(ak.sum(target_recoil_mask, axis=1)),
            dtype=np.int64,
        )
        if bool((target_recoil_counts > 1).any()):
            raise ValueError(
                "target-like recoil policy found more than one exact coherent target ion "
                f"in {int((target_recoil_counts > 1).sum())} event(s)"
            )
        ordinary_hadron_mask = ~target_recoil_mask
        hadron_counts = np.asarray(
            ak.to_numpy(ak.sum(ordinary_hadron_mask, axis=1)),
            dtype=np.int64,
        )
        recoil_pdg = np.asarray(
            ak.to_numpy(ak.fill_none(ak.firsts(arrays["pdgf"][target_recoil_mask]), 0)),
            dtype=np.int64,
        )
        recoil_p4 = np.stack(
            [
                np.asarray(
                    ak.to_numpy(ak.sum(arrays[key][target_recoil_mask], axis=1)),
                    dtype=np.float32,
                )
                for key in ("Ef", "pxf", "pyf", "pzf")
            ],
            axis=1,
        )
        out["target_recoil_present"] = target_recoil_counts == 1
        out["target_recoil_pdg"] = recoil_pdg
        out["target_recoil_p4"] = recoil_p4
    else:
        hadron_counts = np.asarray(ak.to_numpy(ak.num(arrays["pdgf"], axis=1)), dtype=np.int64)
    raw_pdgs = np.zeros((n, max_final), dtype=np.int64)
    raw_p4 = np.zeros((n, max_final, 4), dtype=np.float32)
    if max_final > 0:
        raw_pdgs[:, 0] = scattered_pdg
        raw_p4[:, 0, :] = lepton_p4
    if hadron_slots > 0:
        hadron_pdgs, hadron_p4 = _momentum_ranked_hadron_branches(
            arrays, hadron_slots, select_mask=ordinary_hadron_mask
        )
        raw_pdgs[:, 1:] = hadron_pdgs
        raw_p4[:, 1:, :] = hadron_p4

    n_raw = 1 + hadron_counts
    n_keep = np.minimum(n_raw, int(max_final))
    final_mask = np.arange(max_final, dtype=np.int64)[None, :] < n_keep[:, None] if max_final > 0 else out["final_mask"]
    out["n_final_raw"] = n_raw
    out["n_final_kept"] = n_keep
    out["was_truncated"] = n_raw > int(max_final)
    out["final_mask"] = final_mask

    if not is_v2:
        mapped_pdgs = raw_pdgs.copy()
        if keep_pdgs:
            keep_array = np.asarray(sorted(int(pdg) for pdg in keep_pdgs), dtype=np.int64)
            unknown_mask = final_mask & ~np.isin(raw_pdgs, keep_array)
        else:
            unknown_mask = final_mask
        mapped_pdgs[unknown_mask] = other_pdg
        mapped_pdgs[~final_mask] = 0
        out["final_pdg"] = mapped_pdgs
    else:
        raw_pdgs[~final_mask] = 0
        out["final_pdg"] = raw_pdgs
    out["final_p4"] = raw_p4
    out["final_p4"][~final_mask] = 0.0
    out["final_p3"] = out["final_p4"][:, :, 1:4]

    ledger_signatures: ParticleSignatureTable | None
    if dynamic_v2 and isinstance(particle_signatures, V2DynamicSignatures):
        chunk_pdgs: set[int] = set()
        if out["initial_pdg"].size:
            chunk_pdgs.update(
                int(x) for x in np.unique(out["initial_pdg"][out["initial_mask"]]) if int(x) != 0
            )
        if raw_pdgs.size:
            chunk_pdgs.update(int(x) for x in np.unique(raw_pdgs[final_mask]) if int(x) != 0)
        ledger_signatures = build_v2_particle_signatures(
            chunk_pdgs, overrides=particle_signatures.overrides
        )
    elif isinstance(particle_signatures, ParticleSignatureTable):
        ledger_signatures = particle_signatures
    else:
        ledger_signatures = None

    if ledger_signatures is not None:
        if not dynamic_v2:
            out["final_property_signature_id"] = ledger_signatures.signature_ids(
                raw_pdgs, mask=final_mask
            )
        final_mass, final_mass_valid = _invariant_mass_from_p4(raw_p4, final_mask)
        out["final_instance_mass_GeV"] = final_mass
        out["final_instance_mass_valid"] = final_mass_valid
        variable_mass_pdgs = np.asarray(
            [
                signature.raw_pdg
                for signature in ledger_signatures.signatures
                if not signature.valid("mass")
            ],
            dtype=np.int64,
        )
        if variable_mass_pdgs.size:
            bad_initial = (
                out["initial_mask"]
                & np.isin(out["initial_pdg"], variable_mass_pdgs)
                & ~out["initial_instance_mass_valid"]
            )
            bad_final = (
                final_mask
                & np.isin(raw_pdgs, variable_mass_pdgs)
                & ~out["final_instance_mass_valid"]
            )
            if bool(bad_initial.any()) or bool(bad_final.any()):
                bad_pdgs = sorted(
                    {
                        *out["initial_pdg"][bad_initial].astype(np.int64).tolist(),
                        *raw_pdgs[bad_final].astype(np.int64).tolist(),
                    }
                )
                raise ValueError(
                    "variable-mass particle(s) lack a valid per-instance invariant mass: "
                    + ", ".join(str(value) for value in bad_pdgs)
                )

    if ledger_signatures is None:
        baryon_by_slot, charge_by_slot = _lookup_quantum_numbers(raw_pdgs)
        A_emit = (baryon_by_slot * final_mask).sum(axis=1)
        Z_emit = (charge_by_slot * final_mask).sum(axis=1)
        projectile_baryon, projectile_charge = _lookup_quantum_numbers(projectile_pdg)
        remnant_A = np.rint(A0.astype(np.float64) + projectile_baryon - A_emit).astype(np.int64)
        remnant_Z = np.rint(Z0.astype(np.float64) + projectile_charge - Z_emit).astype(np.int64)
        valid_integer_ledger = np.ones(n, dtype=np.bool_)
    else:
        emitted_baryon_3 = (
            ledger_signatures.ledger(raw_pdgs, "baryon_3", mask=final_mask) * final_mask
        ).sum(axis=1)
        emitted_charge_3 = (
            ledger_signatures.ledger(raw_pdgs, "charge_3", mask=final_mask) * final_mask
        ).sum(axis=1)
        projectile_baryon_3 = ledger_signatures.ledger(projectile_pdg, "baryon_3")
        projectile_charge_3 = ledger_signatures.ledger(projectile_pdg, "charge_3")
        remnant_baryon_3 = 3 * A0 + projectile_baryon_3 - emitted_baryon_3
        remnant_charge_3 = 3 * Z0 + projectile_charge_3 - emitted_charge_3
        valid_integer_ledger = (remnant_baryon_3 % 3 == 0) & (remnant_charge_3 % 3 == 0)
        remnant_A = np.rint(remnant_baryon_3.astype(np.float64) / 3.0).astype(np.int64)
        remnant_Z = np.rint(remnant_charge_3.astype(np.float64) / 3.0).astype(np.int64)
    remnant_N = remnant_A - remnant_Z
    valid_az = valid_integer_ledger & (remnant_A >= 0) & (remnant_Z >= 0) & (remnant_Z <= remnant_A)
    present = valid_az & (remnant_A > 0)

    p_in = projectile_p4.astype(np.float64)
    p_in[:, 0] += target_mass.astype(np.float64)
    p_emit = (raw_p4.astype(np.float64) * final_mask[:, :, None]).sum(axis=1)
    p_remnant = p_in - p_emit
    if target_recoil_policy:
        recoil_delta = p_remnant - recoil_p4.astype(np.float64)
        recoil_present = out["target_recoil_present"]
        recoil_matches = (~recoil_present) | np.all(
            np.abs(recoil_delta) <= TARGET_RECOIL_CLOSURE_ATOL_GEV,
            axis=1,
        )
        out["target_recoil_closure_delta"] = np.where(
            recoil_present[:, None],
            recoil_delta,
            0.0,
        ).astype(np.float32)
        out["target_recoil_matches_closure"] = recoil_matches.astype(np.bool_)
        if not bool(recoil_matches.all()):
            bad = recoil_present & ~recoil_matches
            max_delta = float(np.max(np.abs(recoil_delta[bad])))
            raise ValueError(
                "exact coherent target-ion recoil disagrees with ordinary-final "
                f"four-vector closure in {int(bad.sum())} event(s); "
                f"max component delta={max_delta:.9g} GeV exceeds "
                f"{TARGET_RECOIL_CLOSURE_ATOL_GEV:.9g} GeV"
            )
    m2 = p_remnant[:, 0] ** 2 - np.square(p_remnant[:, 1:4]).sum(axis=1)

    ground64 = np.zeros(n, dtype=np.float64)
    remnant_mass_approximated = np.zeros(n, dtype=np.bool_)
    ground_cache: dict[tuple[int, int], tuple[float, bool]] = {}
    for A, Z in sorted({(int(a), int(z)) for a, z in zip(remnant_A[present], remnant_Z[present], strict=True)}):
        if (A, Z) not in ground_cache:
            ground_cache[(A, Z)] = _ground_mass(A, Z)
        mass, approximated = ground_cache[(A, Z)]
        selection = present & (remnant_A == A) & (remnant_Z == Z)
        ground64[selection] = mass
        remnant_mass_approximated[selection] = approximated

    mass = np.zeros(n, dtype=np.float64)
    mass[present] = np.sqrt(np.maximum(m2[present], 0.0))
    missing_minus_ground = np.zeros(n, dtype=np.float64)
    missing_minus_ground[present] = mass[present] - ground64[present]
    valid_closure = present & valid_az & (m2 >= -1.0e-5) & (p_remnant[:, 0] >= -1.0e-5)

    out["remnant_present"] = present.astype(np.bool_)
    out["remnant_A"] = np.maximum(remnant_A, 0)
    out["remnant_Z"] = np.maximum(remnant_Z, 0)
    out["remnant_N"] = np.maximum(remnant_N, 0)
    out["remnant_ground_mass"] = ground64.astype(np.float32)
    out["remnant_p3"] = np.where(present[:, None], p_remnant[:, 1:4], 0.0).astype(np.float32)
    out["remnant_excitation"] = np.zeros(n, dtype=np.float32)
    out["remnant_valid_AZ"] = valid_az.astype(np.bool_)
    out["remnant_valid_closure"] = valid_closure.astype(np.bool_)
    out["remnant_missing_mass"] = mass.astype(np.float32)
    out["remnant_missing_mass_minus_ground"] = missing_minus_ground.astype(np.float32)
    out["remnant_mass_approximated"] = (target_mass_approximated | remnant_mass_approximated).astype(np.bool_)

    if include_pre_fsi and "pdgi" in arrays.fields:
        pre_pdg, pre_p4 = _momentum_ranked_hadron_branches(
            arrays, int(max_final), names=("pdgi", "Ei", "pxi", "pyi", "pzi")
        )
        n_pre = np.asarray(ak.to_numpy(ak.num(arrays["pdgi"], axis=1)), dtype=np.int64)
        pre_mask = np.arange(int(max_final), dtype=np.int64)[None, :] < np.minimum(n_pre, int(max_final))[:, None]
        pre_pdg[~pre_mask] = 0
        pre_p4[~pre_mask] = 0.0
        out[f"{PRE_FSI_GROUP}/pdg"] = pre_pdg
        out[f"{PRE_FSI_GROUP}/p4"] = pre_p4
        out[f"{PRE_FSI_GROUP}/mask"] = pre_mask
        out[f"{PRE_FSI_GROUP}/n_raw"] = n_pre
    truth_rows = dict((extra or {}).get("truth_only", {})) if include_pre_fsi else {}
    if include_pre_fsi and "hitnuc" in arrays.fields and "struck_nucleon/pdg" not in truth_rows:
        hitnuc = _numpy_branch(arrays, "hitnuc", dtype=np.int64)
        hit_abs = np.abs(hitnuc)
        truth_rows["struck_nucleon/pdg"] = hitnuc
        truth_rows["struck_nucleon/count"] = np.where(
            (hit_abs >= 2000000200) & (hit_abs <= 2000000202), 2, np.where(np.isin(hit_abs, (2212, 2112)), 1, 0)
        ).astype(np.int8)
        if {"En", "pxn", "pyn", "pzn"}.issubset(set(arrays.fields)):
            truth_rows["struck_nucleon/p4"] = np.stack(
                [_numpy_branch(arrays, key, dtype=np.float32) for key in ("En", "pxn", "pyn", "pzn")],
                axis=1,
            )
    for key, value in truth_rows.items():
        out[f"{TRUTH_ONLY_GROUP}/{key}"] = np.asarray(value)

    if extra:
        for key, value in extra.get("metadata", {}).items():
            metadata[key] = np.asarray(value)
        for key, value in extra.get("metadata_attrs", {}).items():
            metadata_attrs.setdefault(key, str(value))
        if extra.get("file_record") is not None:
            out["file_record"] = dict(extra["file_record"])
    out["metadata"] = metadata
    out["metadata_attrs"] = metadata_attrs
    return out


def normalize_h5_compression(compression: str | None) -> str | None:
    if compression is None:
        return None
    text = str(compression).strip().lower()
    if text in {"", "0", "false", "none", "null", "off", "uncompressed"}:
        return None
    if text not in {"gzip", "lzf"}:
        raise ValueError(f"unsupported HDF5 compression {compression!r}; use 'lzf', 'gzip', or 'none'")
    return text


def _row_chunks(shape: tuple[int, ...], dtype: Any, *, target_bytes: int = 1 << 20) -> tuple[int, ...] | None:
    if not shape or int(shape[0]) <= 0:
        return None
    trailing = int(np.prod(shape[1:], dtype=np.int64)) if len(shape) > 1 else 1
    row_bytes = max(int(np.dtype(dtype).itemsize) * max(trailing, 1), 1)
    rows = max(1, min(int(shape[0]), 16_384, max(1, int(target_bytes) // row_bytes)))
    return (rows, *tuple(int(dim) for dim in shape[1:]))


def _create_h5_dataset(
    group: h5py.Group,
    name: str,
    *,
    shape: tuple[int, ...],
    dtype: Any,
    compression: str | None,
    shuffle: bool = True,
) -> h5py.Dataset:
    kwargs: dict[str, Any] = {}
    codec = normalize_h5_compression(compression)
    if codec is not None and shape and all(int(dim) > 0 for dim in shape):
        kwargs["compression"] = codec
        chunks = _row_chunks(tuple(int(dim) for dim in shape), dtype)
        if chunks is not None:
            kwargs["chunks"] = chunks
        if shuffle and np.dtype(dtype).kind in {"b", "i", "u", "f"}:
            kwargs["shuffle"] = True
    return group.create_dataset(name, shape=shape, dtype=dtype, **kwargs)


def _metadata_default(meta_key: str, n: int, dtype: np.dtype) -> np.ndarray:
    if meta_key == "source_file":
        return np.asarray([""] * n, dtype=object)
    if dtype.kind == "b":
        return np.zeros(n, dtype=np.bool_)
    if dtype.kind in {"i", "u", "f"}:
        return np.zeros(n, dtype=dtype)
    return np.asarray([""] * n, dtype=object)


def _record_value_kind(value: Any) -> str:
    if isinstance(value, np.ndarray) and value.ndim >= 1:
        return "array"
    if isinstance(value, (bool, np.bool_)):
        return "bool"
    if isinstance(value, (int, np.integer)):
        return "int"
    if isinstance(value, (float, np.floating)):
        return "float"
    return "str"


CONTRACT_EXTENSIONS_ATTR = "contract_extensions"


def update_contract_extensions(handle: h5py.File) -> list[str]:
    """Stamp the optional, backward-compatible additions present in a 2.0.0 file.

    The ``gst_event_shard`` stamp stays ``2.0.0`` (readers require it); this
    root attribute (a JSON list) names the additions so readers can test for
    them: ``source_files_v1``, ``truth_only_not_for_training_v1`` and
    ``nuisance_fscale_rate_v1``.
    """

    import json

    extensions: list[str] = []
    if SOURCE_FILES_GROUP in handle:
        extensions.append("source_files_v1")
    if any(isinstance(item, h5py.Group) and TRUTH_ONLY_GROUP in item for item in handle.values()):
        extensions.append("truth_only_not_for_training_v1")
    if "rate" in handle:
        kinds = []
        for item in handle.values():
            if isinstance(item, h5py.Group) and "rate" in item and item.name != "/rate":
                kinds.append(str(item["rate"].attrs.get("rate_event_weight_kinds_json", "")))
        if any("nuisance_fscale_wght" in kind for kind in kinds):
            extensions.append("nuisance_fscale_rate_v1")
    if extensions:
        handle.attrs[CONTRACT_EXTENSIONS_ATTR] = json.dumps(extensions)
    elif CONTRACT_EXTENSIONS_ATTR in handle.attrs:
        del handle.attrs[CONTRACT_EXTENSIONS_ATTR]
    return extensions


def write_source_file_records(group: h5py.Group, records: Sequence[dict[str, Any]]) -> None:
    """Write per-source-file provenance rows as a column table under ``group``.

    The writer places this table at the file root (``/source_files``), outside
    the split group, so every dataset under ``<split>/`` stays row-aligned.

    Scalars become length-F datasets; 1-D arrays (e.g. flux histograms) become
    zero-padded ``[F, L]`` float64 datasets with a ``<name>_len`` column.
    """

    if not records:
        return
    keys: list[str] = []
    for record in records:
        for key in record:
            if key not in keys:
                keys.append(key)
    group.attrs["n_files"] = len(records)
    for key in keys:
        values = [record.get(key) for record in records]
        present = [value for value in values if value is not None]
        kind = _record_value_kind(present[0]) if present else "str"
        if kind == "array":
            arrays = [np.asarray(value if value is not None else np.zeros(0), dtype=np.float64).reshape(-1) for value in values]
            width = max((array.size for array in arrays), default=0)
            table = np.zeros((len(arrays), max(width, 1)), dtype=np.float64)
            for row, array in enumerate(arrays):
                table[row, : array.size] = array
            group.create_dataset(key, data=table)
            group.create_dataset(f"{key}_len", data=np.asarray([array.size for array in arrays], dtype=np.int64))
        elif kind == "bool":
            group.create_dataset(key, data=np.asarray([bool(value) for value in values], dtype=np.bool_))
        elif kind == "int":
            group.create_dataset(key, data=np.asarray([int(value) if value is not None else -1 for value in values], dtype=np.int64))
        elif kind == "float":
            group.create_dataset(
                key, data=np.asarray([float(value) if value is not None else np.nan for value in values], dtype=np.float64)
            )
        else:
            group.create_dataset(
                key,
                data=np.asarray(["" if value is None else str(value) for value in values], dtype=object),
                dtype=h5py.string_dtype("utf-8"),
            )


_SOURCE_FORMAT_TRUNCATION_SOURCE = {
    "gst": "gst:pdgf/Ef/pxf/pyf/pzf",
    "nuisflat": "nuisflat:pdg/E/px/py/pz minus primary lepton and GENIE pseudo-particles",
}


class _SplitWriter:
    def __init__(
        self,
        path: Path,
        group_name: str,
        n_events: int,
        max_final: int,
        compression: str | None,
        h5_shuffle: bool = True,
        particle_signatures: ParticleSignatureTable | V2DynamicSignatures | None = None,
        *,
        source_format: str = "gst",
        target_recoil_policy: bool | None = None,
        group_attrs: dict[str, Any] | None = None,
    ) -> None:
        self.path = Path(path)
        self.group_name = group_name
        self.n_events = int(n_events)
        self.offset = 0
        self.compression = normalize_h5_compression(compression)
        self.h5_shuffle = bool(h5_shuffle)
        self._dynamic_v2 = isinstance(particle_signatures, V2DynamicSignatures)
        self._dynamic_v2_overrides = (
            particle_signatures.overrides if isinstance(particle_signatures, V2DynamicSignatures) else None
        )
        self.v2 = particle_signatures is not None
        self.particle_signatures: ParticleSignatureTable | None = (
            particle_signatures if isinstance(particle_signatures, ParticleSignatureTable) else None
        )
        self.observed_pdgs: set[int] = set()
        self.observed_final_pdgs: set[int] = set()
        self.source_format = str(source_format)
        self.target_recoil_policy = resolve_target_recoil_policy(
            target_recoil_policy, v2=self.v2
        )
        self.file_records: list[dict[str, Any]] = []
        _ensure_directory(self.path.parent)
        if self.path.exists():
            self.path.unlink()
        self.handle = h5py.File(self.path, "w")
        if self.particle_signatures is not None:
            self.particle_signatures.write_h5(self.handle)
            stamp_h5_contract(
                self.handle,
                name="gst_event_shard",
                version="2.0.0",
                writer="nutmeg.data.gst._SplitWriter",
            )
        if self.source_format != "gst":
            self.handle.attrs["nutmeg_source_format"] = self.source_format
        self.group = self.handle.create_group(group_name)
        template = _empty_chunk(
            self.n_events,
            max_final,
            include_particle_signatures=self.v2,
            include_target_recoil=self.target_recoil_policy,
        )
        for key, value in template.items():
            if key in DIAGNOSTIC_KEYS:
                continue
            self._create_dataset(self.group, key, shape=value.shape, dtype=value.dtype)
        meta = self.group.create_group("metadata")
        self._create_dataset(meta, "source_file", shape=(self.n_events,), dtype=h5py.string_dtype("utf-8"))
        for key in KINEMATIC_METADATA_KEYS:
            dtype = np.int64 if key == "iev" else np.float32
            self._create_dataset(meta, key, shape=(self.n_events,), dtype=dtype)
        self._create_dataset(meta, "wght", shape=(self.n_events,), dtype=np.float64)
        self._create_dataset(meta, "XSec", shape=(self.n_events,), dtype=np.float64)
        for key in PROCESS_FLAG_KEYS:
            self._create_dataset(meta, key, shape=(self.n_events,), dtype=np.bool_)
        diag = self.group.create_group("diagnostics")
        self._create_dataset(diag, "n_final_raw", shape=(self.n_events,), dtype=np.int64)
        self._create_dataset(diag, "n_final_kept", shape=(self.n_events,), dtype=np.int64)
        self._create_dataset(diag, "was_truncated", shape=(self.n_events,), dtype=np.bool_)
        if self.target_recoil_policy:
            self._create_dataset(diag, "target_recoil_present", shape=(self.n_events,), dtype=np.bool_)
            self._create_dataset(diag, "target_recoil_pdg", shape=(self.n_events,), dtype=np.int64)
            self._create_dataset(diag, "target_recoil_p4", shape=(self.n_events, 4), dtype=np.float32)
            self._create_dataset(diag, "target_recoil_closure_delta", shape=(self.n_events, 4), dtype=np.float32)
            self._create_dataset(diag, "target_recoil_matches_closure", shape=(self.n_events,), dtype=np.bool_)
        self._create_dataset(diag, "remnant_missing_mass", shape=(self.n_events,), dtype=np.float32)
        self._create_dataset(
            diag,
            "remnant_missing_mass_minus_ground",
            shape=(self.n_events,),
            dtype=np.float32,
        )
        self._create_dataset(diag, "remnant_mass_approximated", shape=(self.n_events,), dtype=np.bool_)
        self.group.attrs["nuclear_mass_table"] = "AME2020"
        self.group.attrs["remnant_valid_closure_semantics"] = (
            "GENIE remnant bookkeeping accepted; no ground-state mass-shell veto is applied"
        )
        self.group.attrs["final_state_truncation"] = (
            FINAL_STATE_TRUNCATION_V2 if self.target_recoil_policy else FINAL_STATE_TRUNCATION_V1
        )
        self.group.attrs["final_state_truncation_source"] = _SOURCE_FORMAT_TRUNCATION_SOURCE.get(
            self.source_format, self.source_format
        )
        if self.target_recoil_policy:
            self.group.attrs["target_recoil_policy"] = TARGET_RECOIL_POLICY
        if self.source_format != "gst":
            self.group.attrs["nutmeg_source_format"] = self.source_format
        for key, value in (group_attrs or {}).items():
            self.group.attrs[key] = value

    def _create_dataset(self, group: h5py.Group, name: str, *, shape: tuple[int, ...], dtype: Any) -> h5py.Dataset:
        return _create_h5_dataset(
            group,
            name,
            shape=shape,
            dtype=dtype,
            compression=self.compression,
            shuffle=self.h5_shuffle,
        )

    def _row_dataset(self, key: str, value: np.ndarray) -> h5py.Dataset:
        """Existing split dataset for ``key`` or a lazily created optional one."""

        if key in DIAGNOSTIC_KEYS:
            parent, name = self.group["diagnostics"], key
        elif "/" in key:
            group_path, name = key.rsplit("/", 1)
            parent = self.group.require_group(group_path)
            parts = group_path.split("/")
            if parts[0] == TRUTH_ONLY_GROUP:
                stamp_truth_only_group(self.group[TRUTH_ONLY_GROUP])
                for depth in range(1, len(parts)):
                    stamp_truth_only_group(self.group["/".join(parts[: depth + 1])], subgroup=parts[depth])
        else:
            parent, name = self.group, key
        if name in parent:
            return parent[name]
        value = np.asarray(value)
        return self._create_dataset(parent, name, shape=(self.n_events, *value.shape[1:]), dtype=value.dtype)

    def _metadata_dataset(self, key: str, value: np.ndarray) -> h5py.Dataset:
        meta = self.group["metadata"]
        if key in meta:
            return meta[key]
        value = np.asarray(value)
        if value.dtype.kind in {"U", "S", "O"}:
            return self._create_dataset(meta, key, shape=(self.n_events,), dtype=h5py.string_dtype("utf-8"))
        return self._create_dataset(meta, key, shape=(self.n_events, *value.shape[1:]), dtype=value.dtype)

    def _register_file_record(
        self, chunk: dict[str, Any], n_rows_in_split: int, weight_sum_in_split: float | None = None
    ) -> int | None:
        """Assign a source-file index; consecutive pieces of one file share it.

        ``n_rows_this_split`` / ``sum_weight_this_split`` accumulate the rows
        (and their ``metadata/wght``) this split receives from the file; the
        full-file fields of the record are kept unchanged.
        """

        record = chunk.get("file_record")
        if record is None or int(n_rows_in_split) <= 0:
            return None
        weight_sum = float(weight_sum_in_split) if weight_sum_in_split is not None else float("nan")
        if self.file_records and self.file_records[-1].get("path") == record.get("path"):
            from .nuisflat import RECORD_ADDITIVE_KEYS

            last = self.file_records[-1]
            last["n_rows_this_split"] = int(last["n_rows_this_split"]) + int(n_rows_in_split)
            last["sum_weight_this_split"] = float(last["sum_weight_this_split"]) + weight_sum
            last["n_pieces"] = int(last.get("n_pieces", 1)) + 1
            for key in RECORD_ADDITIVE_KEYS:
                if key in record and key in last and int(record[key]) >= 0:
                    last[key] = int(last[key]) + int(record[key])
            return len(self.file_records) - 1
        index = len(self.file_records)
        self.file_records.append(
            {**record, "n_rows_this_split": int(n_rows_in_split), "sum_weight_this_split": weight_sum, "n_pieces": 1}
        )
        return index

    @staticmethod
    def _chunk_weight_sum(chunk: dict[str, Any], mask: np.ndarray | None = None) -> float | None:
        weights = chunk.get("metadata", {}).get("wght")
        if weights is None:
            return None
        weights = np.asarray(weights, dtype=np.float64)
        return float(weights.sum() if mask is None else weights[np.asarray(mask, dtype=np.bool_)].sum())

    @staticmethod
    def _rows_in_chunk(chunk: dict[str, Any]) -> int:
        return int(np.asarray(chunk["initial_pdg"]).shape[0])

    def _write_source_file_blocks(
        self,
        dataset: h5py.Dataset,
        chunks: Sequence[dict[str, Any]],
        row_counts: Sequence[int],
        start: int,
    ) -> None:
        offset = int(start)
        for chunk, row_count in zip(chunks, row_counts, strict=True):
            sub_sl = slice(offset, offset + int(row_count))
            values = np.asarray(chunk.get("metadata", {}).get("source_file", [""] * int(row_count)))
            if values.size:
                flat = values.reshape(-1)
                first = flat[0]
                if flat.size == 1 or bool(np.all(flat == first)):
                    dataset[sub_sl] = str(first).encode("utf-8")
                else:
                    dataset[sub_sl] = values
            else:
                dataset[sub_sl] = b""
            offset += int(row_count)

    def _record_observed_pdgs(
        self,
        initial_pdg: np.ndarray,
        initial_mask: np.ndarray,
        final_pdg: np.ndarray,
        final_mask: np.ndarray,
    ) -> None:
        if initial_pdg.size:
            init_vals = np.unique(initial_pdg[initial_mask])
            self.observed_pdgs.update(int(v) for v in init_vals if int(v) != 0)
        if final_pdg.size:
            fin_vals = np.unique(final_pdg[final_mask])
            fin_nonzero = [int(v) for v in fin_vals if int(v) != 0]
            self.observed_pdgs.update(fin_nonzero)
            self.observed_final_pdgs.update(fin_nonzero)

    def write_batch(self, chunks: Sequence[dict[str, Any]]) -> None:
        chunks = [chunk for chunk in chunks if self._rows_in_chunk(chunk) > 0]
        if not chunks:
            return
        if len(chunks) == 1:
            chunk = chunks[0]
            self.write(chunk, np.ones(self._rows_in_chunk(chunk), dtype=np.bool_))
            return

        row_counts = [self._rows_in_chunk(chunk) for chunk in chunks]
        n = int(sum(row_counts))
        sl = slice(self.offset, self.offset + n)
        first = chunks[0]
        record_indices = [
            self._register_file_record(chunk, rows, self._chunk_weight_sum(chunk))
            for chunk, rows in zip(chunks, row_counts, strict=True)
        ]
        if any(index is not None for index in record_indices):
            if any(index is None for index in record_indices):
                raise ValueError("cannot mix chunks with and without source-file records in one write batch")
            chunks = [
                {
                    **chunk,
                    "metadata": {
                        **chunk.get("metadata", {}),
                        "source_file_index": np.full(rows, int(index), dtype=np.int32),
                    },
                }
                for chunk, rows, index in zip(chunks, row_counts, record_indices, strict=True)
            ]
            first = chunks[0]

        for key in first:
            if key in {"metadata", "metadata_attrs", "file_record"}:
                continue
            value = np.concatenate([np.asarray(chunk[key]) for chunk in chunks], axis=0)
            self._row_dataset(key, value)[sl] = value
        if self.v2:
            init_pdg = np.concatenate([np.asarray(chunk["initial_pdg"]) for chunk in chunks], axis=0)
            init_mask = np.concatenate([np.asarray(chunk["initial_mask"], dtype=np.bool_) for chunk in chunks], axis=0)
            fin_pdg = np.concatenate([np.asarray(chunk["final_pdg"]) for chunk in chunks], axis=0)
            fin_mask = np.concatenate([np.asarray(chunk["final_mask"], dtype=np.bool_) for chunk in chunks], axis=0)
            self._record_observed_pdgs(init_pdg, init_mask, fin_pdg, fin_mask)

        metadata_keys = sorted({meta_key for chunk in chunks for meta_key in chunk.get("metadata", {})})
        meta = self.group["metadata"]
        for meta_key in metadata_keys:
            if meta_key == "source_file":
                self._write_source_file_blocks(meta["source_file"], chunks, row_counts, self.offset)
                continue
            present = [np.asarray(chunk["metadata"][meta_key]) for chunk in chunks if meta_key in chunk.get("metadata", {})]
            dtype = np.asarray(present[0]).dtype if present else np.dtype(np.float32)
            parts = [
                np.asarray(chunk["metadata"][meta_key])
                if meta_key in chunk.get("metadata", {})
                else _metadata_default(meta_key, row_count, dtype)
                for chunk, row_count in zip(chunks, row_counts, strict=True)
            ]
            value = np.concatenate(parts, axis=0)
            self._metadata_dataset(meta_key, value)[sl] = value

        attr_keys = sorted({attr_key for chunk in chunks for attr_key in chunk.get("metadata_attrs", {})})
        for attr_key in attr_keys:
            values = [str(chunk.get("metadata_attrs", {}).get(attr_key, "")) for chunk in chunks]
            nonempty = [value for value in values if value]
            attr_value = nonempty[0] if nonempty and all(value == nonempty[0] for value in nonempty) else "mixed"
            existing = meta.attrs.get(attr_key)
            if existing is None:
                meta.attrs[attr_key] = attr_value
            elif str(existing) != str(attr_value):
                meta.attrs[attr_key] = "mixed"

        self.offset += n

    def write(self, chunk: dict[str, Any], mask: np.ndarray) -> None:
        mask_array = np.asarray(mask, dtype=np.bool_)
        mask_all = bool(mask_array.ndim == 1 and mask_array.size > 0 and mask_array.all())
        n = int(mask_array.shape[0]) if mask_all else int(mask_array.sum())
        if n == 0:
            return
        record_index = self._register_file_record(
            chunk, n, self._chunk_weight_sum(chunk, None if mask_all else mask_array)
        )
        if record_index is not None:
            chunk = {
                **chunk,
                "metadata": {
                    **chunk.get("metadata", {}),
                    "source_file_index": np.full(mask_array.shape[0], int(record_index), dtype=np.int32),
                },
            }
        sl = slice(self.offset, self.offset + n)
        for key, value in chunk.items():
            if key == "file_record":
                continue
            if key == "metadata":
                for meta_key, meta_value in value.items():
                    value_array = np.asarray(meta_value)
                    dataset = self._metadata_dataset(meta_key, value_array)
                    if mask_all:
                        if meta_key == "source_file" and value_array.size:
                            first = value_array.reshape(-1)[0]
                            if value_array.size == 1 or bool(np.all(value_array == first)):
                                dataset[sl] = str(first).encode("utf-8")
                                continue
                        dataset[sl] = value_array
                    else:
                        dataset[sl] = value_array[mask_array]
            elif key == "metadata_attrs":
                meta = self.group["metadata"]
                for attr_key, attr_value in value.items():
                    existing = meta.attrs.get(attr_key)
                    if existing is None:
                        meta.attrs[attr_key] = str(attr_value)
                    elif str(existing) != str(attr_value):
                        meta.attrs[attr_key] = "mixed"
            else:
                value_array = np.asarray(value)
                self._row_dataset(key, value_array)[sl] = value_array if mask_all else value_array[mask_array]
        if self.v2:
            init_pdg = np.asarray(chunk["initial_pdg"])
            init_mask = np.asarray(chunk["initial_mask"], dtype=np.bool_)
            fin_pdg = np.asarray(chunk["final_pdg"])
            fin_mask = np.asarray(chunk["final_mask"], dtype=np.bool_)
            if not mask_all:
                init_pdg = init_pdg[mask_array]
                init_mask = init_mask[mask_array]
                fin_pdg = fin_pdg[mask_array]
                fin_mask = fin_mask[mask_array]
            self._record_observed_pdgs(init_pdg, init_mask, fin_pdg, fin_mask)
        self.offset += n

    def close(self) -> None:
        import json

        if self.offset != self.n_events:
            self.handle.close()
            raise RuntimeError(f"{self.path} expected {self.n_events} events but wrote {self.offset}")
        if self._dynamic_v2 and self.particle_signatures is None:
            self.particle_signatures = build_v2_particle_signatures(
                self.observed_pdgs,
                overrides=self._dynamic_v2_overrides,
            )
            self.particle_signatures.write_h5(self.handle)
            stamp_h5_contract(
                self.handle,
                name="gst_event_shard",
                version="2.0.0",
                writer="nutmeg.data.gst._SplitWriter",
            )
            init_sig_ds = self.group["initial_property_signature_id"]
            fin_sig_ds = self.group["final_property_signature_id"]
            init_pdg_ds = self.group["initial_pdg"]
            init_mask_ds = self.group["initial_mask"]
            fin_pdg_ds = self.group["final_pdg"]
            fin_mask_ds = self.group["final_mask"]
            step = 65_536
            for start_idx in range(0, self.n_events, step):
                stop_idx = min(start_idx + step, self.n_events)
                sl = slice(start_idx, stop_idx)
                init_sig_ds[sl] = self.particle_signatures.signature_ids(
                    init_pdg_ds[sl], mask=init_mask_ds[sl]
                )
                fin_sig_ds[sl] = self.particle_signatures.signature_ids(
                    fin_pdg_ds[sl], mask=fin_mask_ds[sl]
                )
        if self.v2:
            self.group.attrs["observed_final_pdgs_json"] = json.dumps(sorted(self.observed_final_pdgs))
        if self.file_records:
            table = self.handle.require_group(SOURCE_FILES_GROUP)
            write_source_file_records(table, self.file_records)
            table.attrs["split"] = self.group_name
            table.attrs["row_index_dataset"] = f"{self.group_name}/metadata/source_file_index"
            table.attrs["split_fields"] = "n_rows_this_split,sum_weight_this_split"
        update_contract_extensions(self.handle)
        self.group.attrs["nutmeg_shard_complete"] = True
        self.group.attrs["nutmeg_shard_events"] = self.n_events
        self.handle.close()

    def abort(self) -> None:
        try:
            self.handle.close()
        finally:
            self.path.unlink(missing_ok=True)


def write_gst_hdf5_splits(config: GstPreprocessConfig) -> dict[str, Any]:
    start_time = time.monotonic()

    def log(message: str) -> None:
        if config.progress:
            elapsed = time.monotonic() - start_time
            print(f"[preprocess {elapsed:8.1f}s] {message}", flush=True)

    files = gst_files(config.input_dir)
    log(f"found {len(files)} GST ROOT files under {config.input_dir}")
    workers = max(int(config.num_workers), 1)
    if workers > 1:
        log(f"using {workers} worker processes for ROOT reads/conversion; HDF5 writes remain serialized")
    log("counting input entries")
    counts = _entry_counts(files)
    n_total = sum(counts.values())
    log(f"counted {n_total} total events")
    labels = _split_labels(n_total, config.train_fraction, config.val_fraction, config.seed)
    split_sizes = {
        "train": int((labels == 0).sum()),
        "val": int((labels == 1).sum()),
        "test": int((labels == 2).sum()),
        "audit": int((labels == 2).sum()),
    }
    log(
        "split sizes "
        + " ".join(f"{name}={size}" for name, size in split_sizes.items())
        + f" seed={config.seed}"
    )
    use_v2 = str(config.particle_contract_version).startswith("2")
    particle_signatures: ParticleSignatureTable | V2DynamicSignatures | None = None
    pdg_counts: dict[int, int] = {}
    if use_v2:
        log("single-pass v2 conversion enabled; per-shard /particle_signatures will be built on write")
        particle_signatures = V2DynamicSignatures(overrides=config.particle_property_overrides)
        keep_pdgs: set[int] = set()
    else:
        log("counting final-state PDGs for legacy rare-particle mapping")
        pdg_counts = count_final_pdgs(files, num_workers=workers)
        keep_pdgs = allowed_model_pdgs(
            pdg_counts,
            rare_particle_min_count=config.rare_particle_min_count,
            map_rare_particles_to_other=config.map_rare_particles_to_other,
        )
        mapped_count = sum(int(count) for pdg, count in pdg_counts.items() if int(pdg) not in keep_pdgs)
        log(f"kept {len(keep_pdgs)} PDGs; mapped {mapped_count} final particles to OTHER")
    writers = {
        "train": _SplitWriter(
            config.train_output,
            "train",
            split_sizes["train"],
            config.max_final_particles,
            config.compression,
            config.h5_shuffle,
            particle_signatures,
        ),
        "val": _SplitWriter(
            config.val_output,
            "val",
            split_sizes["val"],
            config.max_final_particles,
            config.compression,
            config.h5_shuffle,
            particle_signatures,
        ),
        "test": _SplitWriter(
            config.test_output,
            "test",
            split_sizes["test"],
            config.max_final_particles,
            config.compression,
            config.h5_shuffle,
            particle_signatures,
        ),
        "audit": _SplitWriter(
            config.audit_output,
            "audit",
            split_sizes["audit"],
            config.max_final_particles,
            config.compression,
            config.h5_shuffle,
            particle_signatures,
        ),
    }
    trunc_raw = 0
    offset = 0
    try:
        for file_index, (path, chunk, convert_elapsed) in enumerate(
            _iter_converted_files(
                files,
                keep_pdgs,
                config.max_final_particles,
                workers,
                allow_missing_generator_weight=bool(config.allow_missing_generator_weight),
                particle_signatures=particle_signatures,
            ),
            start=1,
        ):
            write_start = time.monotonic()
            n = counts[path]
            file_labels = labels[offset : offset + n]
            writers["train"].write(chunk, file_labels == 0)
            writers["val"].write(chunk, file_labels == 1)
            writers["test"].write(chunk, file_labels == 2)
            writers["audit"].write(chunk, file_labels == 2)
            trunc_raw += int(chunk["was_truncated"].sum())
            offset += n
            zero_final = int((chunk["n_final_raw"] == 0).sum())
            should_log = (
                file_index == 1
                or file_index == len(files)
                or file_index % max(int(config.progress_every_files), 1) == 0
                or zero_final > 0
            )
            if should_log:
                split_progress = " ".join(
                    f"{name}={writer.offset}/{writer.n_events}" for name, writer in writers.items()
                )
                log(
                    f"file {file_index}/{len(files)} {path.name} "
                    f"events={n} converted={convert_elapsed:.1f}s wrote={time.monotonic() - write_start:.1f}s "
                    f"zero_final={zero_final} truncated={int(chunk['was_truncated'].sum())} "
                    f"{split_progress}"
                )
    finally:
        for writer in writers.values():
            writer.close()
    log("closed all split files")

    if use_v2:
        keep_pdgs = set().union(*(w.observed_final_pdgs for w in writers.values()))
        mapped_to_other: dict[int, int] = {}
        train_sigs = writers["train"].particle_signatures
        registry_hash = train_sigs.registry_hash if train_sigs is not None else None
    else:
        mapped_to_other = {
            int(pdg): int(count) for pdg, count in pdg_counts.items() if int(pdg) not in keep_pdgs
        }
        registry_hash = None
    summary = {
        "input_dir": str(config.input_dir),
        "n_files": len(files),
        "n_events": n_total,
        "splits": split_sizes,
        "max_final_particles": config.max_final_particles,
        "particle_contract_version": config.particle_contract_version,
        "particle_registry_hash": registry_hash,
        "truncated_events": trunc_raw,
        "truncated_fraction": float(trunc_raw / max(n_total, 1)),
        "kept_pdgs": sorted(int(pdg) for pdg in keep_pdgs),
        "mapped_to_other": dict(sorted(mapped_to_other.items(), key=lambda item: item[0])),
        "outputs": {
            "train": str(config.train_output),
            "val": str(config.val_output),
            "test": str(config.test_output),
            "audit": str(config.audit_output),
        },
    }
    log(
        f"completed preprocessing in {time.monotonic() - start_time:.1f}s "
        f"truncated_events={trunc_raw} truncated_fraction={summary['truncated_fraction']:.6g}"
    )
    return summary
