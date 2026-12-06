"""NUISANCE flat-tree (``NUISFLAT``) input adapter for the GST -> H5 converter.

The adapter reads ``FlatTree_VARS`` (plus the ``FlatTree_FLUX``/``FlatTree_EVT``
normalisation histograms) and translates every file into the GST-named
awkward record that :func:`nutmeg.data.gst._convert_arrays` consumes.
Everything downstream (worker pool, sharding, split assignment, the v2 property
ledger and the batched H5 writer) is the existing GST path; this module only
changes the input format.

Field mapping (NUISFLAT -> GST name), all energies/momenta in GeV:

* ``PDGnu`` -> ``neu``; the beam four-vector is the first initial-state entry
  (``E_init/px_init/...[0]``), which NUISANCE fills from the generator's probe.
* target: ``tgta``/``tgtz`` -> ``A``/``Z`` and the GENIE ion code
  ``10LZZZAAAI`` -> ``tgt``.  The ``tgt`` branch itself is not trusted: GiBUU
  writes 0 and NUISANCE's NEUT reader writes 1000010010 for NC coherent events.
* primary lepton: NUISFLAT keeps the scattered lepton inside the final-state
  stack (``pdg/E/px/py/pz``).  It is separated by flavour, not by NUISANCE's
  ``PDGLep`` (that branch is the highest-momentum lepton of any flavour).  The
  first final-state entry equal to the charged partner of the probe is chosen
  for CC-labelled events and the first entry equal to the probe for NC-labelled
  ones, then the other choice, then any lepton.  ``cc``/``nc`` are re-derived
  from the chosen lepton (charged => CC), which repairs NuWro's NC MEC events
  that NUISANCE labels with the CC mode code 2.
* final hadrons: the remaining final-state entries, after dropping GENIE
  pseudo-particles (``2000000001..2000099999``, e.g. the hA "bindino"), exactly
  as ``gntpc -f gst`` does.
* process flags: derived from the NEUT-convention ``Mode`` (sign = antineutrino)
  with :func:`nuisance_mode_flags`; ``Mode`` itself is kept as
  ``metadata/nuis_mode``.
* ``Q2``/``W``/``x``/``y``: recomputed from the beam and lepton four-vectors with
  the definitions ``gntpc`` uses for the GST ``Q2``/``W``/``x``/``y`` branches
  (struck nucleon at rest, ``M = (m_p + m_n)/2``; ``x, y, W = -1`` when there is
  no struck nucleon and the event is not coherent).  NUISANCE's own ``W`` branch
  uses the proton mass and is therefore not copied.
* weights: ``Weight`` (= ``InputWeight * RWWeight``) -> ``wght``.  ``XSec`` is
  not available per event in NUISFLAT and is written as NaN.
* pre-FSI primary-vertex stack: ``*_vert`` minus its leading initial-state
  block, minus the primary lepton and pseudo-particles -> ``ni/pdgi/Ei/...``.
  For GENIE MEC, NUISANCE files the two nucleons emitted by the decayed
  cluster as initial-state particles; they are moved back to the pre-FSI list.
* struck nucleon: first non-ion, non-cluster initial-state nucleon (or the GENIE
  MEC cluster); two nucleons (NEUT/NuWro 2p2h) are combined into the GENIE
  cluster code (nn 2000000200, np 2000000201, pp 2000000202) -> ``hitnuc``.
* the pre-FSI stack and the struck nucleon are generator-internal truth: the
  writer stores them under ``<split>/truth_only_not_for_training/{pre_fsi,
  struck_nucleon}`` (``training_use = "forbidden"``), never in ``metadata/``.

Rows without any final-state lepton (NEUT Pauli-blocked events, which NUISANCE
writes with an empty final state) are dropped and counted per file.  No energy
region is dropped by default; rows outside an explicitly requested projectile
energy window are dropped and counted per file.  NUISANCE's normalisation is
``sigma = fScaleFactor * sum(Weight)`` (cm^2 per target nucleon) over the
selected rows; ``fScaleFactor`` and both histograms are kept per source file so
sigma(E) per generator can be recovered from the written rows.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

NUISFLAT_TREE = "FlatTree_VARS"
NUISFLAT_FLUX_HIST = "FlatTree_FLUX"
NUISFLAT_EVT_HIST = "FlatTree_EVT"
NUISFLAT_ADAPTER_VERSION = "1"
NUISFLAT_FILE_SUFFIX = "_NUISFLAT.root"
NUISFLAT_FILE_SUFFIXES = ("_NUISFLAT.root", ".flat.root", "_flat.root")

SCALAR_BRANCHES = (
    "Mode",
    "cc",
    "PDGnu",
    "Enu_true",
    "tgt",
    "tgta",
    "tgtz",
    "PDGLep",
    "Weight",
    "InputWeight",
    "RWWeight",
    "fScaleFactor",
)
FINAL_BRANCHES = ("pdg", "E", "px", "py", "pz")
INIT_BRANCHES = ("pdg_init", "E_init", "px_init", "py_init", "pz_init")
VERT_BRANCHES = ("pdg_vert", "E_vert", "px_vert", "py_vert", "pz_vert")
COUNT_BRANCHES = ("Mode", "cc", "PDGnu", "Enu_true", "tgt", "tgta", "tgtz", "PDGLep", "pdg")
ROW_MASK_BRANCHES = ("Enu_true", "PDGLep")

# GENIE constants used by gntpc for the GST "calculated" kinematics.
GENIE_PROTON_MASS_GEV = 9.38272081e-01
GENIE_NEUTRON_MASS_GEV = 9.39565413e-01
GENIE_NUCLEON_MASS_GEV = 0.5 * (GENIE_PROTON_MASS_GEV + GENIE_NEUTRON_MASS_GEV)

GENIE_COMPOUND_CLUSTER_PDG = 2000000300  # hA "nucleon cluster before phase decay"
GENIE_NN_CLUSTER_PDG = 2000000200
GENIE_NP_CLUSTER_PDG = 2000000201
GENIE_PP_CLUSTER_PDG = 2000000202
LEPTON_ABS_PDGS = (11, 12, 13, 14, 15, 16)
PRE_FSI_UNAVAILABLE_GENERATORS = frozenset({"GiBUU"})
CHARGED_LEPTON_ABS_PDGS = (11, 13, 15)

# Stable integer ids for the NUISANCE IoP-review configurations (and the public
# tutorial samples).  Ids are append-only: never renumber an existing entry.
NUISANCE_CONFIGS: dict[str, dict[str, Any]] = {
    "GENIEv3_G18_10a_00_000": {"id": 1, "generator": "GENIE", "generator_version": "3.2.0", "tune": "G18_10a_00_000"},
    "GENIEv3_G18_10b_00_000": {"id": 2, "generator": "GENIE", "generator_version": "3.2.0", "tune": "G18_10b_00_000"},
    "GENIEv3_G18_10c_00_000": {"id": 3, "generator": "GENIE", "generator_version": "3.2.0", "tune": "G18_10c_00_000"},
    "GENIEv3_CRPA21_04a_00_000": {"id": 4, "generator": "GENIE", "generator_version": "3.2.0", "tune": "CRPA21_04a_00_000"},
    "NEUT580": {"id": 5, "generator": "NEUT", "generator_version": "5.8.0", "tune": "default"},
    "NEUTDCC": {"id": 6, "generator": "NEUT", "generator_version": "5.8.0", "tune": "DCC"},
    "NUWRO_LFGRPA": {"id": 7, "generator": "NuWro", "generator_version": "19.02.2", "tune": "LFG+RPA"},
    "NUWROv25.3.1": {"id": 8, "generator": "NuWro", "generator_version": "25.3.1", "tune": "default"},
    "GiBUU": {"id": 9, "generator": "GiBUU", "generator_version": "2025p1", "tune": "default"},
    # Public NUISANCE tutorial samples (MINERvA LE FHC numu on CH).
    "GENIEv3_AR23": {"id": 101, "generator": "GENIE", "generator_version": "3 (AR23 tutorial)", "tune": "AR23_20i_00_000"},
    "NEUT592": {"id": 102, "generator": "NEUT", "generator_version": "5.9.2", "tune": "default"},
    "NUWROv25.11.1": {"id": 103, "generator": "NuWro", "generator_version": "25.11.1", "tune": "default"},
    # T2K_NC1piplus_samples & Pittsburgh_Tensions2019 NUISANCE archive tunes (append-only IDs 201..211).
    "GENIEv3_AR23_20i_00_000": {"id": 201, "generator": "GENIE", "generator_version": "3.4.0", "tune": "AR23_20i_00_000"},
    "GENIEv3_G21_11a_00_000": {"id": 202, "generator": "GENIE", "generator_version": "3.4.0", "tune": "G21_11a_00_000"},
    "NUWRO_SF": {"id": 203, "generator": "NuWro", "generator_version": "19.02.2", "tune": "SF"},
    "NEUT562": {"id": 204, "generator": "NEUT", "generator_version": "5.6.2", "tune": "default"},
    "GENIEv3_G18_10d_00_000": {"id": 205, "generator": "GENIE", "generator_version": "3.2.0", "tune": "G18_10d_00_000"},
    "GENIEv3_G18_10X_00_000": {"id": 206, "generator": "GENIE", "generator_version": "3.2.0", "tune": "G18_10X_00_000"},
    "GENIEv3_G18_02a_02_11a": {"id": 207, "generator": "GENIE", "generator_version": "3.0.6", "tune": "G18_02a_02_11a"},
    "GENIEv3_G18_10a_02_11a": {"id": 208, "generator": "GENIE", "generator_version": "3.0.6", "tune": "G18_10a_02_11a"},
    "GENIEv3_G18_10b_02_11a": {"id": 209, "generator": "GENIE", "generator_version": "3.0.6", "tune": "G18_10b_02_11a"},
    "NEUT_Pittsburgh2019": {"id": 210, "generator": "NEUT", "generator_version": "5.4.0", "tune": "Pittsburgh2019"},
    "NUWRO_Pittsburgh2019": {"id": 211, "generator": "NuWro", "generator_version": "19.02.1", "tune": "Pittsburgh2019"},
}
UNKNOWN_CONFIG = {"id": 0, "generator": "unknown", "generator_version": "unknown", "tune": "unknown"}

# Allowed per-event (A, Z) for each filename target token.  Compound targets are
# per-event mixtures of their nuclei.
TARGET_TOKEN_AZ: dict[str, frozenset[tuple[int, int]]] = {
    "Ar40": frozenset({(40, 18)}),
    "O16": frozenset({(16, 8)}),
    "C12": frozenset({(12, 6)}),
    "H1": frozenset({(1, 1)}),
    "proton": frozenset({(1, 1)}),
    "neutron": frozenset({(1, 0)}),
    "CH": frozenset({(12, 6), (1, 1)}),
    "CH2": frozenset({(12, 6), (1, 1)}),
    "C8H8": frozenset({(12, 6), (1, 1)}),
    "H2O": frozenset({(16, 8), (1, 1)}),
    "Fe56": frozenset({(56, 26)}),
    "Pb208": frozenset({(208, 82)}),
}
_TARGET_TOKENS_RE = "|".join(sorted((re.escape(token) for token in TARGET_TOKEN_AZ), key=len, reverse=True))
_MONO_RE = re.compile(
    r"^MONOENSEMBLE_(?P<nu>-?\d+)_(?P<target>[A-Za-z]+\d*)_(?P<energy>\d+(?:\.\d+)?)GeV_"
    r"(?P<config>.+)_(?P<nev>\d+[kM])_(?P<rep>\d+)_NUISFLAT\.root$"
)
_EXP_RE = re.compile(
    rf"^(?P<flux>.+?)_(?P<target>{_TARGET_TOKENS_RE})_(?P<config>.+)_(?P<nev>\d+[kM])_(?P<rep>\d+)(?:_REGULAR)?_NUISFLAT\.root$"
)
_TUTORIAL_RE = re.compile(r"^(?P<config>GENIEv3_AR23|NEUT592|NUWROv25\.11\.1|GiBUU)_(?P<flux>.+?)(?:_(?P<nev>\d+[kM]))?_NUISFLAT\.root$")
_PITT_GENIE_RE = re.compile(
    r"^tensions-2019-(?P<exp>MicroBooNE|MINERvA|T2K-ND280)-(?P<flavor>nuebar|numubar|nue|numu)-"
    r"(?P<tune>[A-Za-z0-9_]+)-NUISANCE\.flat\.root$"
)
_PITT_NEUT_RE = re.compile(
    r"^neut_(?P<exp>microboone|minerva|T2K)_(?P<flavor>nuebar|numubar|nue|numu)_(?P<horn>fhc|rhc)_flat\.root$",
    re.IGNORECASE,
)
_PITT_NUWRO_RE = re.compile(
    r"^nuwro_(?P<exp>microboone|minerva|t2k)_(?P<flavor>anumu|numubar|numu|anue|nuebar|nue)_"
    r"(?P<target>Ar40|Ar|CH|C12|H2O|O16)_(?P<nev>\d+mega|\d+[kM])(?:_v(?P<ver>\d+))?_NUISPREP_flat\.root$",
    re.IGNORECASE,
)
_PITT_EXP_MAP = {
    "microboone": ("MicroBooNE", "Ar40"),
    "minerva": ("MINERvA", "CH"),
    "t2k-nd280": ("T2KND280", "CH"),
    "t2k": ("T2K", "CH"),
}
_PITT_FLAVOR_MAP = {
    "anumu": "numubar",
    "numubar": "numubar",
    "numu": "numu",
    "anue": "nuebar",
    "nuebar": "nuebar",
    "nue": "nue",
}
_PITT_TARGET_MAP = {
    "ar": "Ar40",
    "ar40": "Ar40",
    "ch": "CH",
    "c12": "C12",
    "h2o": "H2O",
    "o16": "O16",
}
_FLUX_NU_RE = re.compile(r"(?:^|_)(nuebar|numubar|nutaubar|nue|numu|nutau)(?:_|$)")
_FLUX_NU_PDG = {"nue": 12, "nuebar": -12, "numu": 14, "numubar": -14, "nutau": 16, "nutaubar": -16}


@dataclass(frozen=True)
class NuisflatOptions:
    """Conversion options that only matter for NUISFLAT input."""

    # No energy region is dropped unless the caller names it explicitly: a
    # region is discarded only once it is proven pathological.
    exclude_energy_ranges_GeV: tuple[tuple[float, float], ...] = ()
    include_energy_ranges_GeV: tuple[tuple[float, float], ...] = ()
    include_pre_fsi: bool = True
    config_override: str | None = None
    require_target_match: bool = True
    # Files are translated in entry ranges of this size so a worker's peak
    # memory (~9-10 kB per entry) stays bounded for 1M-entry experiment files.
    # 0 disables piecing.
    piece_entries: int = 250_000


# Per-file record fields that are counted per entry range and summed when the
# writer merges the pieces of one file; every other field is file-level.
RECORD_ADDITIVE_KEYS = (
    "n_target_token_mismatch",
    "n_nu_pdg_file_mismatch",
    "n_tgt_branch_disagrees",
    "n_leptonic_target",
    "n_cc_label_disagrees_lepton",
    "n_pdglep_not_primary",
    "n_beam_from_enu_fallback",
    "n_pre_fsi_invalid",
    "n_struck_nucleons_ge3",
)
WHOLE_FILE_SCALAR_BRANCHES = ("Enu_true", "PDGLep", "Weight", "RWWeight", "fScaleFactor")


def file_entry_pieces(path: str | Path, piece_entries: int) -> list[tuple[int, int]]:
    """Entry ranges [start, stop) covering one file."""

    n = int(_open_tree(Path(path)).num_entries)
    step = int(piece_entries)
    if step <= 0 or n <= step:
        return [(0, n)]
    return [(start, min(start + step, n)) for start in range(0, n, step)]


def is_nuisflat_path(path: str | Path) -> bool:
    name = Path(path).name
    return any(name.endswith(sfx) for sfx in NUISFLAT_FILE_SUFFIXES)


def nuisflat_files(input_dir: str | Path, *, recursive: bool = True) -> list[Path]:
    root = Path(input_dir)
    seen: set[Path] = set()
    for sfx in NUISFLAT_FILE_SUFFIXES:
        pattern = f"**/*{sfx}" if recursive else f"*{sfx}"
        for path in root.glob(pattern):
            if not path.name.startswith(".sys.v#."):
                seen.add(path)
    files = sorted(seen)
    if not files:
        raise FileNotFoundError(f"no {NUISFLAT_FILE_SUFFIXES} files found in {input_dir}")
    return files


def _config_record(config: str | None) -> dict[str, Any]:
    if config is not None and config in NUISANCE_CONFIGS:
        return {"config": config, **NUISANCE_CONFIGS[config]}
    return {"config": config or "unknown", **UNKNOWN_CONFIG}


def parse_nuisflat_filename(path: str | Path, *, config_override: str | None = None) -> dict[str, Any]:
    """Return provenance parsed from IoP-review, T2K_NC1piplus, Pittsburgh_Tensions2019, or tutorial NUISFLAT paths."""

    path = Path(path)
    name = path.name
    info: dict[str, Any] = {
        "basename": name,
        "kind": "unknown",
        "flux": "",
        "target_token": "",
        "nu_pdg_file": 0,
        "energy_nominal_GeV": float("nan"),
        "replica": -1,
        "nominal_events": "",
    }
    config: str | None = None
    match = _MONO_RE.match(name)
    if match:
        info.update(
            kind="monoenergetic",
            flux=f"mono_{match.group('energy')}GeV",
            target_token=match.group("target"),
            nu_pdg_file=int(match.group("nu")),
            energy_nominal_GeV=float(match.group("energy")),
            replica=int(match.group("rep")),
            nominal_events=match.group("nev"),
        )
        config = match.group("config")
    else:
        match = _EXP_RE.match(name)
        if match:
            info.update(
                kind="experiment",
                flux=match.group("flux"),
                target_token=match.group("target"),
                replica=int(match.group("rep")),
                nominal_events=match.group("nev"),
            )
            config = match.group("config")
        else:
            match = _TUTORIAL_RE.match(name)
            if match:
                flux_str = match.group("flux")
                tgt_tok = "CH" if "minerva" in flux_str.lower() else ""
                info.update(
                    kind="tutorial",
                    flux=flux_str,
                    target_token=tgt_tok,
                    nominal_events=match.group("nev") or "",
                )
                config = match.group("config")
            else:
                match = _PITT_GENIE_RE.match(name)
                if match:
                    exp_canon, tgt_tok = _PITT_EXP_MAP[match.group("exp").lower()]
                    flavor = match.group("flavor").lower()
                    tune = match.group("tune")
                    info.update(
                        kind="experiment",
                        flux=f"{exp_canon}_{flavor}",
                        target_token=tgt_tok,
                        replica=0,
                        nominal_events="2M",
                    )
                    config = f"GENIEv3_{tune}" if not tune.startswith("GENIE") else tune
                else:
                    match = _PITT_NEUT_RE.match(name)
                    if match:
                        exp_canon, tgt_tok = _PITT_EXP_MAP[match.group("exp").lower()]
                        flavor = match.group("flavor").lower()
                        horn = match.group("horn").upper()
                        info.update(
                            kind="experiment",
                            flux=f"{exp_canon}_{horn}_{flavor}",
                            target_token=tgt_tok,
                            replica=0,
                            nominal_events="2M",
                        )
                        config = "NEUT_Pittsburgh2019"
                    else:
                        match = _PITT_NUWRO_RE.match(name)
                        if match:
                            exp_canon, _ = _PITT_EXP_MAP[match.group("exp").lower()]
                            flavor = _PITT_FLAVOR_MAP[match.group("flavor").lower()]
                            tgt_tok = _PITT_TARGET_MAP[match.group("target").lower()]
                            ver = match.group("ver")
                            info.update(
                                kind="experiment",
                                flux=f"{exp_canon}_{flavor}",
                                target_token=tgt_tok,
                                replica=int(ver) if ver else 0,
                                nominal_events=match.group("nev"),
                            )
                            config = "NUWRO_Pittsburgh2019"
    if info["kind"] in {"experiment", "tutorial"}:
        nu_match = _FLUX_NU_RE.search(info["flux"])
        if nu_match:
            info["nu_pdg_file"] = _FLUX_NU_PDG[nu_match.group(1)]
    parent = path.parent.name
    if config_override:
        config = config_override
    elif config not in NUISANCE_CONFIGS and parent in NUISANCE_CONFIGS:
        config = parent
    info.update(_config_record(config))
    info["config_dir"] = parent
    return info


def nuisflat_natural_key(path: Path) -> tuple[Any, ...]:
    info = parse_nuisflat_filename(path)
    energy = info["energy_nominal_GeV"]
    return (
        str(info["config"]),
        str(info["kind"]),
        str(info["flux"]) if info["kind"] != "monoenergetic" else "",
        int(info["nu_pdg_file"]),
        str(info["target_token"]),
        float(energy) if np.isfinite(energy) else -1.0,
        int(info["replica"]),
        path.name,
    )


def ion_pdg(A: np.ndarray, Z: np.ndarray) -> np.ndarray:
    A = np.asarray(A, dtype=np.int64)
    Z = np.asarray(Z, dtype=np.int64)
    return 1_000_000_000 + Z * 10_000 + A * 10


def resolve_target(tgta: np.ndarray, tgtz: np.ndarray, tgt_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-event (A, Z, target PDG, leptonic-target flag) from NUISFLAT branches.

    ``tgta``/``tgtz`` are authoritative for nuclei.  NUISANCE's GENIE reader
    writes A=0, Z=1 for a free neutron without a GENIE target ion; that is
    mapped to the GENIE neutron code.  GENIE IMD and nu-e elastic events on an
    atomic electron have ``tgt == 11`` and A = Z = 0; they keep the electron as
    the target, exactly like the GST ``tgt``/``A``/``Z`` branches.  Free
    nucleon targets (A = 1) use the bare nucleon code (2212/2112), which is what
    ``gntpc`` writes to the GST ``tgt`` branch for GENIE hydrogen events; the
    same convention is applied to every generator.
    """

    tgta = np.asarray(tgta, dtype=np.int64)
    tgtz = np.asarray(tgtz, dtype=np.int64)
    tgt_raw = np.asarray(tgt_raw, dtype=np.int64)
    free_neutron_bug = (tgta == 0) & (tgtz == 1)
    tgta = np.where(free_neutron_bug, 1, tgta)
    tgtz = np.where(free_neutron_bug, 0, tgtz)
    leptonic = (tgta <= 0) & (tgtz <= 0) & (tgt_raw != 0) & ~_is_ion(tgt_raw)
    target_pdg = np.where(leptonic, tgt_raw, ion_pdg(np.maximum(tgta, 0), np.maximum(tgtz, 0)))
    free_nucleon = (tgta == 1) & ~leptonic
    target_pdg = np.where(free_nucleon, np.where(tgtz == 1, 2212, 2112), target_pdg)
    return np.where(leptonic, 0, tgta), np.where(leptonic, 0, tgtz), target_pdg, leptonic


def _is_ion(pdg: Any) -> Any:
    return (pdg > 1_000_000_000) & (pdg < 2_000_000_000)


def _is_genie_pseudo(pdg: Any) -> Any:
    return (pdg > 2_000_000_000) & (pdg < 2_000_100_000)


def _is_lepton(pdg: Any) -> Any:
    abs_pdg = abs(pdg)
    return (abs_pdg >= 11) & (abs_pdg <= 16)


def _is_nucleon(pdg: Any) -> Any:
    return (pdg == 2212) | (pdg == 2112)


def _is_genie_mec_cluster(pdg: Any) -> Any:
    return (pdg >= GENIE_NN_CLUSTER_PDG) & (pdg <= GENIE_PP_CLUSTER_PDG)


def nuisance_mode_flags(mode: np.ndarray, generator: str) -> dict[str, np.ndarray]:
    """Map NEUT-convention NUISANCE ``Mode`` codes to the GST process flags.

    ``|Mode|``: 1 CCQE, 51/52 NC elastic -> qel; 2 CC 2p2h, 53 NC 2p2h (GENIE)
    -> mec; 16/36 coherent pi -> coh; single-pion/eta/kaon/gamma resonance
    region codes (11-13, 17, 22, 23, 31-34, 38, 39, 42-45) and GiBUU's
    non-resonant 1pi background (10, 30) -> res; multi-pi and DIS (21, 26, 41,
    46) -> dis.  Diffractive (15, 35), nu-e elastic (54) and IMD (55) set no
    hadronic flag, like GST.  GiBUU writes NC 2p2h as 42, which is NC eta in
    NEUT's table, so 42 is mec for GiBUU only.  NUISANCE's GENIE mode is GENIE's
    own ``NeutReactionCode``, which assigns RES and W < 2 GeV DIS events by
    their primary hadron content, so res/dis do not reproduce GENIE's process
    labels event by event.
    """

    abs_mode = np.abs(np.asarray(mode, dtype=np.int64))
    gibuu = str(generator) == "GiBUU"
    qel = np.isin(abs_mode, (1, 51, 52))
    mec = np.isin(abs_mode, (2, 53))
    res_codes = (10, 11, 12, 13, 17, 22, 23, 30, 31, 32, 33, 34, 38, 39, 42, 43, 44, 45)
    res = np.isin(abs_mode, res_codes)
    if gibuu:
        gibuu_nc_mec = abs_mode == 42
        mec = mec | gibuu_nc_mec
        res = res & ~gibuu_nc_mec
    dis = np.isin(abs_mode, (21, 26, 41, 46))
    coh = np.isin(abs_mode, (16, 36))
    return {"qel": qel, "mec": mec, "res": res, "dis": dis, "coh": coh}


def _energy_mask(energy: np.ndarray, ranges: Sequence[tuple[float, float]]) -> np.ndarray:
    mask = np.zeros(np.asarray(energy).shape, dtype=np.bool_)
    for lo, hi in ranges:
        mask |= (energy >= float(lo)) & (energy <= float(hi))
    return mask


def row_keep_mask(enu: np.ndarray, pdglep: np.ndarray, options: NuisflatOptions) -> tuple[np.ndarray, dict[str, int]]:
    """Rows kept by the converter and the per-reason drop counts.

    Energy ranges are closed intervals, matching
    ``training.dataset_filter.exclude_projectile_energy_ranges_GeV``.
    """

    enu = np.asarray(enu, dtype=np.float64)
    has_lepton = np.asarray(pdglep, dtype=np.int64) != 0
    energy_ok = np.ones(enu.shape, dtype=np.bool_)
    if options.include_energy_ranges_GeV:
        energy_ok &= _energy_mask(enu, options.include_energy_ranges_GeV)
    if options.exclude_energy_ranges_GeV:
        energy_ok &= ~_energy_mask(enu, options.exclude_energy_ranges_GeV)
    keep = has_lepton & energy_ok
    counts = {
        "n_dropped_no_final_lepton": int((~has_lepton).sum()),
        "n_dropped_energy_window": int((has_lepton & ~energy_ok).sum()),
    }
    return keep, counts


def _open_tree(path: Path) -> Any:
    import uproot

    return uproot.open(path)[NUISFLAT_TREE]


SPLIT_NAMES = ("train", "val", "test")
SPLIT_MODES = ("event", "file")


def file_split_seed(seed: int, basename: str) -> int:
    """Deterministic per-file seed for event-level splits (independent of file order)."""

    import hashlib

    digest = hashlib.sha256(f"{int(seed)}:{basename}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


def event_split_labels(
    n_entries: int, basename: str, *, seed: int, train_fraction: float, val_fraction: float
) -> np.ndarray:
    """Event-level split label (0 train, 1 val, 2 test) for every tree entry of one file.

    The labels come from :func:`nutmeg.data.gst._split_labels` (the GST
    path's mechanism) with a per-file seed, and are indexed by the original
    entry number (``metadata/iev``), so row filters and entry-range pieces do
    not change any event's split.
    """

    from .gst import _split_labels

    return _split_labels(int(n_entries), float(train_fraction), float(val_fraction), file_split_seed(seed, basename))


def count_kept_rows(path: str | Path, options: NuisflatOptions) -> int:
    tree = _open_tree(Path(path))
    arrays = tree.arrays(list(ROW_MASK_BRANCHES), library="np")
    keep, _ = row_keep_mask(arrays["Enu_true"], arrays["PDGLep"], options)
    return int(keep.sum())


def _first_index(mask: Any) -> np.ndarray:
    """Per-row index of the first True entry, or -1."""

    import awkward as ak

    has = np.asarray(ak.to_numpy(ak.any(mask, axis=1)), dtype=np.bool_)
    first = ak.fill_none(ak.argmax(mask, axis=1), -1)
    first = np.asarray(ak.to_numpy(first), dtype=np.int64)
    return np.where(has, first, -1)


def _select_primary_lepton(
    fs_pdg: Any, nu_pdg: np.ndarray, cc_label: np.ndarray, mode: np.ndarray
) -> np.ndarray:
    partner = np.sign(nu_pdg) * (np.abs(nu_pdg) - 1)
    first_choice = np.where(cc_label, partner, nu_pdg)
    second_choice = np.where(cc_label, nu_pdg, partner)
    # GENIE's FinalStatePrimaryLepton for nu-e elastic (NUISANCE Mode 54) is the
    # recoil electron, and for IMD (55) the charged lepton.
    nu_e_elastic = np.abs(mode) == 54
    first_choice = np.where(nu_e_elastic, 11, first_choice)
    second_choice = np.where(nu_e_elastic, nu_pdg, second_choice)
    imd = np.abs(mode) == 55
    first_choice = np.where(imd, partner, first_choice)
    idx1 = _first_index(fs_pdg == first_choice)
    idx2 = _first_index(fs_pdg == second_choice)
    idx3 = _first_index(_is_lepton(fs_pdg))
    return np.where(idx1 >= 0, idx1, np.where(idx2 >= 0, idx2, idx3))


def _gather(values: Any, index: np.ndarray, fill: float = 0.0) -> np.ndarray:
    """values[i, index[i]] for jagged values; ``fill`` where index < 0."""

    import awkward as ak

    safe = np.where(index >= 0, index, 0)
    counts = np.asarray(ak.to_numpy(ak.num(values, axis=1)), dtype=np.int64)
    valid = (index >= 0) & (safe < counts)
    flat = np.asarray(ak.to_numpy(ak.flatten(values)), dtype=np.float64)
    offsets = np.concatenate([[0], np.cumsum(counts)])[:-1]
    out = np.full(index.shape, fill, dtype=np.float64)
    if flat.size:
        out[valid] = flat[(offsets + safe)[valid]]
    return out


def _hit_nucleon(init: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """GST-style hitnuc PDG, its four-vector and the struck-nucleon count.

    Candidates are initial-state entries after the probe that are nucleons or a
    GENIE MEC cluster (ions and GENIE hA compound clusters are skipped).  A
    leading GENIE cluster is the hit "nucleon" (as in GST, count 2).  Otherwise
    all struck nucleons are summed: one nucleon keeps its own code, two
    (NEUT/NuWro 2p2h) get the GENIE cluster code (nn 2000000200, np 2000000201,
    pp 2000000202), and three or more (NuWro 25 3-nucleon MEC) get code 0
    because GENIE has no such cluster code; ``hitnuc_count`` disambiguates.
    """

    import awkward as ak

    pdg = init["pdg"]
    local = ak.local_index(pdg)
    candidate = (local >= 1) & ~_is_ion(pdg) & (pdg != GENIE_COMPOUND_CLUSTER_PDG) & (
        _is_nucleon(pdg) | _is_genie_mec_cluster(pdg)
    )
    first = _first_index(candidate)
    first_pdg = _gather(pdg, first).astype(np.int64)
    cluster = _is_genie_mec_cluster(first_pdg)
    nucleon = candidate & _is_nucleon(pdg)
    n_nucleons = np.asarray(ak.to_numpy(ak.sum(nucleon, axis=1)), dtype=np.int64)
    n_protons = np.asarray(ak.to_numpy(ak.sum(nucleon & (pdg == 2212), axis=1)), dtype=np.int64)
    p4 = np.zeros((len(first), 4), dtype=np.float64)
    for col, key in enumerate(("E", "px", "py", "pz")):
        summed = np.asarray(ak.to_numpy(ak.sum(ak.where(nucleon, init[key], 0.0), axis=1)), dtype=np.float64)
        p4[:, col] = np.where(cluster, _gather(init[key], first), summed)
    pair_code = np.asarray([GENIE_NN_CLUSTER_PDG, GENIE_NP_CLUSTER_PDG, GENIE_PP_CLUSTER_PDG], dtype=np.int64)[
        np.clip(n_protons, 0, 2)
    ]
    hitnuc = np.where(
        cluster,
        first_pdg,
        np.where(n_nucleons == 1, first_pdg, np.where(n_nucleons == 2, pair_code, 0)),
    )
    count = np.where(cluster, 2, n_nucleons)
    return hitnuc.astype(np.int64), p4.astype(np.float32), count.astype(np.int8)


def _pre_fsi_lists(init: Any, vert: Any, fspl: np.ndarray) -> tuple[Any, np.ndarray]:
    """Outgoing primary-vertex particles (GST ``pdgi`` analogue) and a validity flag."""

    import awkward as ak

    init_keep = init["pdg"] != GENIE_COMPOUND_CLUSTER_PDG
    n_block = np.asarray(ak.to_numpy(ak.sum(init_keep, axis=1)), dtype=np.int64)
    n_vert = np.asarray(ak.to_numpy(ak.num(vert["pdg"], axis=1)), dtype=np.int64)
    local = ak.local_index(vert["pdg"])
    in_block = local < n_block
    kept_init_pdg = init["pdg"][init_keep]
    kept_init_E = init["E"][init_keep]
    block_pdg = vert["pdg"][in_block]
    block_E = vert["E"][in_block]
    lengths_ok = n_vert >= n_block
    same_len = np.asarray(ak.to_numpy(ak.num(block_pdg, axis=1)), dtype=np.int64) == n_block
    ok = lengths_ok & same_len
    valid = np.zeros(len(n_block), dtype=np.bool_)
    if ok.any():
        idx = np.flatnonzero(ok)
        eq = (block_pdg[idx] == kept_init_pdg[idx]) & (block_E[idx] == kept_init_E[idx])
        valid[idx] = np.asarray(ak.to_numpy(ak.all(eq, axis=1)), dtype=np.bool_)
    # GENIE MEC: nucleons after the cluster inside the initial block are the
    # cluster's decay products (status 14), i.e. pre-FSI outgoing particles.
    cluster_pos = _first_index(in_block & _is_genie_mec_cluster(vert["pdg"]))
    cluster_pos = np.where(cluster_pos >= 0, cluster_pos, np.iinfo(np.int64).max)
    mec_out = in_block & (local > cluster_pos) & _is_nucleon(vert["pdg"])
    outgoing = (~in_block) | mec_out
    outgoing = outgoing & ~_is_genie_pseudo(vert["pdg"])
    lepton_pos = _first_index(outgoing & (vert["pdg"] == fspl))
    outgoing = outgoing & (local != lepton_pos)
    selected = vert[outgoing]
    return selected, valid


def _flux_hist_record(handle: Any, name: str) -> dict[str, Any]:
    if name not in handle:
        return {"edges": np.zeros(0), "values": np.zeros(0), "integral": float("nan"), "axis_title": ""}
    hist = handle[name]
    values, edges = hist.to_numpy()
    title = ""
    try:
        title = str(hist.member("fXaxis").member("fTitle"))
    except Exception:  # pragma: no cover - histogram without axis metadata
        title = ""
    return {
        "edges": np.asarray(edges, dtype=np.float64),
        "values": np.asarray(values, dtype=np.float64),
        "integral": float(np.asarray(values, dtype=np.float64).sum()),
        "axis_title": title,
    }


def read_nuisflat_file(
    path: str | Path,
    options: NuisflatOptions,
    *,
    entry_start: int | None = None,
    entry_stop: int | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Read and translate one NUISFLAT file, or the entry range [start, stop).

    Returns ``(arrays, extra)`` where ``arrays`` is the GST-named awkward record
    for the kept rows and ``extra`` carries extra per-row metadata
    (``extra["metadata"]``) and the per-file provenance/normalisation record
    (``extra["file_record"]``).  File-level record fields (entry and drop
    counts, weight sums, sigma, histograms) always describe the whole file;
    the fields in :data:`RECORD_ADDITIVE_KEYS` describe the entry range.
    """

    import awkward as ak
    import uproot

    path = Path(path)
    info = parse_nuisflat_filename(path, config_override=options.config_override)
    handle = uproot.open(path)
    tree = handle[NUISFLAT_TREE]
    available = set(tree.keys())
    branches = [*SCALAR_BRANCHES, *FINAL_BRANCHES, *INIT_BRANCHES]
    if options.include_pre_fsi:
        branches.extend(VERT_BRANCHES)
    missing = [key for key in branches if key not in available]
    if missing:
        raise ValueError(f"{path.name}: NUISFLAT tree lacks required branches {missing}")
    n_entries = int(tree.num_entries)
    start = 0 if entry_start is None else max(int(entry_start), 0)
    stop = n_entries if entry_stop is None else min(int(entry_stop), n_entries)
    whole = tree.arrays(list(WHOLE_FILE_SCALAR_BRANCHES), library="np")
    enu_all = np.asarray(whole["Enu_true"], dtype=np.float64)
    pdglep_all = np.asarray(whole["PDGLep"], dtype=np.int64)
    weight_all = np.asarray(whole["Weight"], dtype=np.float64)
    rw_all = np.asarray(whole["RWWeight"], dtype=np.float64)
    scale_all = np.asarray(whole["fScaleFactor"], dtype=np.float64)
    keep, drop_counts = row_keep_mask(enu_all, pdglep_all, options)
    raw = tree.arrays(branches, library="ak", entry_start=start, entry_stop=stop)
    piece_keep = keep[start:stop]
    entry_index = (start + np.flatnonzero(piece_keep)).astype(np.int64)
    raw = raw[piece_keep]
    n = len(raw)

    nu_pdg = np.asarray(ak.to_numpy(raw["PDGnu"]), dtype=np.int64)
    mode = np.asarray(ak.to_numpy(raw["Mode"]), dtype=np.int64)
    cc_label = np.asarray(ak.to_numpy(raw["cc"]), dtype=np.int64) != 0
    tgt_raw = np.asarray(ak.to_numpy(raw["tgt"]), dtype=np.int64)
    tgta, tgtz, target_pdg, leptonic_target = resolve_target(
        np.asarray(ak.to_numpy(raw["tgta"])), np.asarray(ak.to_numpy(raw["tgtz"])), tgt_raw
    )
    if bool(((tgta <= 0) & ~leptonic_target).any()):
        raise ValueError(
            f"{path.name}: {int(((tgta <= 0) & ~leptonic_target).sum())} kept rows have neither a target nucleus nor a leptonic target"
        )
    token = str(info["target_token"])
    target_mismatch = 0
    if token in TARGET_TOKEN_AZ:
        allowed = TARGET_TOKEN_AZ[token]
        ok = leptonic_target | np.fromiter(
            ((int(a), int(z)) in allowed for a, z in zip(tgta, tgtz)), dtype=np.bool_, count=n
        )
        target_mismatch = int((~ok).sum())
        if target_mismatch and options.require_target_match:
            raise ValueError(
                f"{path.name}: {target_mismatch} rows have target (A,Z) outside {sorted(allowed)} "
                f"implied by the file-name token {token!r}"
            )
    nu_file = int(info["nu_pdg_file"])
    nu_mismatch = int((nu_pdg != nu_file).sum()) if nu_file else 0

    fs = ak.zip({key: raw[key] for key in FINAL_BRANCHES}, depth_limit=2)
    fs = fs[~_is_genie_pseudo(fs["pdg"])]
    init = ak.zip(
        {
            "pdg": raw["pdg_init"],
            "E": raw["E_init"],
            "px": raw["px_init"],
            "py": raw["py_init"],
            "pz": raw["pz_init"],
        },
        depth_limit=2,
    )

    lepton_index = _select_primary_lepton(fs["pdg"], nu_pdg, cc_label, mode)
    if bool((lepton_index < 0).any()):
        raise ValueError(f"{path.name}: {int((lepton_index < 0).sum())} kept rows have no final-state lepton")
    fspl = _gather(fs["pdg"], lepton_index).astype(np.int64)
    lepton = {key: _gather(fs[key], lepton_index) for key in ("E", "px", "py", "pz")}
    local = ak.local_index(fs["pdg"])
    hadrons = fs[local != lepton_index]

    beam_is_nu = _gather(init["pdg"], np.zeros(n, dtype=np.int64)).astype(np.int64) == nu_pdg
    beam = {key: _gather(init[key], np.zeros(n, dtype=np.int64)) for key in ("E", "px", "py", "pz")}
    enu = np.asarray(ak.to_numpy(raw["Enu_true"]), dtype=np.float64)
    # Fall back to a z-directed beam when the initial stack is unusable.
    bad_beam = ~beam_is_nu
    if bad_beam.any():
        beam["E"] = np.where(bad_beam, enu, beam["E"])
        beam["px"] = np.where(bad_beam, 0.0, beam["px"])
        beam["py"] = np.where(bad_beam, 0.0, beam["py"])
        beam["pz"] = np.where(bad_beam, enu, beam["pz"])

    charged = np.isin(np.abs(fspl), CHARGED_LEPTON_ABS_PDGS)
    # nu-e elastic is a neutral-current-like process in GST (cc = False).
    charged = charged & (np.abs(mode) != 54)
    flags = nuisance_mode_flags(mode, str(info["generator"]))
    hitnuc, hitnuc_p4, hitnuc_count = _hit_nucleon(init)

    M = GENIE_NUCLEON_MASS_GEV
    qE = beam["E"] - lepton["E"]
    qx = beam["px"] - lepton["px"]
    qy = beam["py"] - lepton["py"]
    qz = beam["pz"] - lepton["pz"]
    Q2 = -(qE * qE - qx * qx - qy * qy - qz * qz)
    defined = (hitnuc != 0) | flags["coh"]
    with np.errstate(divide="ignore", invalid="ignore"):
        x = np.where(defined, 0.5 * Q2 / (M * qE), -1.0)
        y = np.where(defined, qE / beam["E"], -1.0)
        W2 = M * M + 2.0 * M * qE - Q2
        W = np.where(defined, np.sqrt(W2), -1.0)

    columns: dict[str, Any] = {
        "neu": nu_pdg,
        "fspl": fspl,
        "tgt": target_pdg,
        "Z": tgtz,
        "A": tgta,
        "Ev": beam["E"],
        "pxv": beam["px"],
        "pyv": beam["py"],
        "pzv": beam["pz"],
        "El": lepton["E"],
        "pxl": lepton["px"],
        "pyl": lepton["py"],
        "pzl": lepton["pz"],
        "nf": np.asarray(ak.to_numpy(ak.num(hadrons["pdg"], axis=1)), dtype=np.int64),
        "pdgf": ak.values_astype(hadrons["pdg"], np.int64),
        "Ef": ak.values_astype(hadrons["E"], np.float64),
        "pxf": ak.values_astype(hadrons["px"], np.float64),
        "pyf": ak.values_astype(hadrons["py"], np.float64),
        "pzf": ak.values_astype(hadrons["pz"], np.float64),
        "iev": entry_index,
        "Q2": Q2,
        "W": W,
        "x": x,
        "y": y,
        "wght": np.asarray(ak.to_numpy(raw["Weight"]), dtype=np.float64),
        "em": np.abs(nu_pdg) == 11,
        "cc": charged,
        "nc": ~charged,
        **flags,
        "hitnuc": hitnuc,
    }
    pre_fsi_valid = np.zeros(n, dtype=np.bool_)
    # NUISANCE's GiBUU reader never sets (or resets) the primary-vertex flag, so
    # GiBUU ``*_vert`` stacks carry stale flags rather than pre-FSI particles.
    pre_fsi_available = str(info["generator"]) not in PRE_FSI_UNAVAILABLE_GENERATORS
    if options.include_pre_fsi and not pre_fsi_available:
        empty_i = ak.unflatten(np.zeros(0, dtype=np.int64), np.zeros(n, dtype=np.int64))
        empty_f = ak.unflatten(np.zeros(0, dtype=np.float64), np.zeros(n, dtype=np.int64))
        columns.update({"ni": np.zeros(n, dtype=np.int64), "pdgi": empty_i, "Ei": empty_f, "pxi": empty_f, "pyi": empty_f, "pzi": empty_f})
    if options.include_pre_fsi and pre_fsi_available:
        vert = ak.zip(
            {
                "pdg": raw["pdg_vert"],
                "E": raw["E_vert"],
                "px": raw["px_vert"],
                "py": raw["py_vert"],
                "pz": raw["pz_vert"],
            },
            depth_limit=2,
        )
        primary, pre_fsi_valid = _pre_fsi_lists(init, vert, fspl)
        columns.update(
            {
                "ni": np.asarray(ak.to_numpy(ak.num(primary["pdg"], axis=1)), dtype=np.int64),
                "pdgi": ak.values_astype(primary["pdg"], np.int64),
                "Ei": ak.values_astype(primary["E"], np.float64),
                "pxi": ak.values_astype(primary["px"], np.float64),
                "pyi": ak.values_astype(primary["py"], np.float64),
                "pzi": ak.values_astype(primary["pz"], np.float64),
            }
        )
    arrays = ak.Array(columns)

    flux = _flux_hist_record(handle, NUISFLAT_FLUX_HIST)
    evt = _flux_hist_record(handle, NUISFLAT_EVT_HIST)
    kept_weight = weight_all[keep]
    scale_unique = np.unique(scale_all) if scale_all.size else np.zeros(0)
    fscale = float(scale_unique[0]) if scale_unique.size else float("nan")
    record: dict[str, Any] = {
        "path": str(path),
        **{key: info[key] for key in (
            "basename",
            "kind",
            "config",
            "config_dir",
            "generator",
            "generator_version",
            "tune",
            "flux",
            "target_token",
            "nu_pdg_file",
            "energy_nominal_GeV",
            "replica",
            "nominal_events",
        )},
        "config_id": int(info["id"]),
        "n_entries_file": int(n_entries),
        "n_rows_kept": int(keep.sum()),
        **drop_counts,
        "n_target_token_mismatch": int(target_mismatch),
        "n_nu_pdg_file_mismatch": int(nu_mismatch),
        "n_tgt_branch_disagrees": int((tgt_raw != target_pdg).sum()),
        "n_leptonic_target": int(leptonic_target.sum()),
        "n_cc_label_disagrees_lepton": int((cc_label != charged).sum()),
        "n_pdglep_not_primary": int((np.asarray(ak.to_numpy(raw["PDGLep"]), dtype=np.int64) != fspl).sum()),
        "n_beam_from_enu_fallback": int(bad_beam.sum()),
        "pre_fsi_available": bool(pre_fsi_available),
        "n_pre_fsi_invalid": int((~pre_fsi_valid).sum()) if options.include_pre_fsi else -1,
        "n_struck_nucleons_ge3": int((hitnuc_count >= 3).sum()),
        "fScaleFactor": fscale,
        "n_fScaleFactor_values": int(scale_unique.size),
        "sum_weight_all": float(weight_all.sum()),
        "sum_weight_kept": float(kept_weight.sum()),
        "weight_min_kept": float(kept_weight.min()) if kept_weight.size else float("nan"),
        "weight_max_kept": float(kept_weight.max()) if kept_weight.size else float("nan"),
        "rwweight_max_abs_dev": float(np.abs(rw_all - 1.0).max()) if rw_all.size else 0.0,
        "sigma_kept_cm2_per_nucleon": float(fscale * kept_weight.sum()),
        "enu_min_kept_GeV": float(enu_all[keep].min()) if keep.any() else float("nan"),
        "enu_max_kept_GeV": float(enu_all[keep].max()) if keep.any() else float("nan"),
        "flux_hist_integral": flux["integral"],
        "evt_hist_integral": evt["integral"],
        "flux_hist_axis_title": flux["axis_title"],
        "evt_hist_axis_title": evt["axis_title"],
        "flux_hist_edges": flux["edges"],
        "flux_hist_values": flux["values"],
        "evt_hist_edges": evt["edges"],
        "evt_hist_values": evt["values"],
        "nuisance_branch_signature": ",".join(sorted(available - {"pmiss", "pmiss_preFSI"})),
    }
    metadata = {
        "nuis_mode": mode.astype(np.int16),
        "nuis_cc_label": cc_label,
        "nuis_config_id": np.full(n, int(info["id"]), dtype=np.int16),
    }
    # Generator-internal truth: written under truth_only_not_for_training/
    # (keys relative to that group), never into metadata/.
    truth_only: dict[str, np.ndarray] = {}
    if options.include_pre_fsi:
        truth_only = {
            "struck_nucleon/pdg": hitnuc,
            "struck_nucleon/p4": hitnuc_p4,
            "struck_nucleon/count": hitnuc_count,
            "pre_fsi/valid": pre_fsi_valid,
        }
    extra = {
        "metadata": metadata,
        "truth_only": truth_only,
        "metadata_attrs": {
            "wght_source": "nuisflat:Weight(=InputWeight*RWWeight)",
            "XSec_source": "missing_nuisflat_per_event_xsec",
            "kinematics_source": "recomputed_gntpc_gst_calc_definitions_from_nuisflat_four_vectors",
            "process_flags_source": "nuisance_neut_mode_codes",
            "cc_nc_source": "primary_lepton_charge",
            "nuis_config_ids_json": _config_ids_json(),
        },
        "file_record": record,
    }
    return arrays, extra


def _config_ids_json() -> str:
    import json

    return json.dumps(
        {name: {k: v for k, v in rec.items()} for name, rec in sorted(NUISANCE_CONFIGS.items(), key=lambda kv: kv[1]["id"])},
        sort_keys=True,
    )


def count_particle_pdgs_for_file(
    path: str | Path,
    options: NuisflatOptions,
    *,
    target_recoil_policy: bool = True,
) -> tuple[dict[int, int], dict[int, int]]:
    """Signed-PDG counts for the v2 property ledger, mirroring the GST counter.

    Returns ``(all_counts, final_counts)`` over projectile, target and the
    ordinary final state (primary lepton included, GENIE pseudo-particles and an
    exact coherent target-ion recoil excluded) of the kept rows.
    """

    from collections import Counter

    import awkward as ak

    tree = _open_tree(Path(path))
    raw = tree.arrays(list(COUNT_BRANCHES), library="ak")
    keep, _ = row_keep_mask(
        np.asarray(ak.to_numpy(raw["Enu_true"])), np.asarray(ak.to_numpy(raw["PDGLep"])), options
    )
    raw = raw[keep]
    _, _, target, _ = resolve_target(
        np.asarray(ak.to_numpy(raw["tgta"])),
        np.asarray(ak.to_numpy(raw["tgtz"])),
        np.asarray(ak.to_numpy(raw["tgt"])),
    )
    pdg = raw["pdg"]
    ordinary = ~_is_genie_pseudo(pdg)
    if target_recoil_policy:
        coh = np.isin(np.abs(np.asarray(ak.to_numpy(raw["Mode"]), dtype=np.int64)), (16, 36))
        ordinary = ordinary & ~((pdg == target) & coh)
    final_values = np.asarray(ak.to_numpy(ak.flatten(pdg[ordinary])), dtype=np.int64)
    final_counts = Counter(final_values.tolist())
    counts = Counter(final_counts)
    counts.update(np.asarray(ak.to_numpy(raw["PDGnu"]), dtype=np.int64).tolist())
    counts.update(target.tolist())
    return dict(counts), dict(final_counts)


def summarize_records(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-file records (used by the CLI log and tests)."""

    rows = list(records)
    totals: dict[str, Any] = {"n_files": len(rows)}
    for key in (
        "n_entries_file",
        "n_rows_kept",
        "n_dropped_no_final_lepton",
        "n_dropped_energy_window",
        "n_cc_label_disagrees_lepton",
        "n_pdglep_not_primary",
    ):
        totals[key] = int(sum(int(row.get(key, 0)) for row in rows))
    return totals
