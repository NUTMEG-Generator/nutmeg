"""True-OOD Held-Out Generator Evaluator & Track 4 Baseline Comparator.

Evaluates strictly held-out unseen neutrino event generators against base and adapted
(``expanded_v2`` LoRA W10, spherical ``z'_BMA``, full-weight, and Stream A) ``m2_multichan``
models and ``UQReleaseBundle`` artifacts:

  1. ``G18_10a_hf_qel`` on ``nu14_Ar40`` (v2 H5 shards under
     ``/srv/data/numu_Ar40/G18_10a_hf_qel/200to10000MeV_uniformE_uniform_0p2to10GeV/h5_shards_1M_50M_v2_coherent_recoil_fix_ratecorrected_20260724/``,
     strictly excluding all ``9-10 GeV`` rows per repository energy-support contract).
  2. ``NEUT 5.9.2`` and ``NuWro 25.11.1`` on MINERvA LE FHC ``CH`` (reads either NUISFLAT ROOT
     files directly via ``nutmeg/data/nuisflat.py`` or converted v2 H5 shards staged under
     ``/srv/data/ood_holdouts_20261204/`` from ``portal.nersc.gov/project/nuisance/tutorial/``).

Core guarantees:
  - **Strict OOD Provenance Leakage Guard** (``assert_ood_generators_strictly_held_out``):
    Fails loud with ``OODLeakageError`` if ANY of the 3 canonical OOD generators appears as an
    active/trained world in checkpoint ``world_names``, ``worlds.json``, Fisher bundles, or
    ``UQReleaseBundle`` metadata (fail-closed if zero world names are supplied).
  - **Strict 9-10 GeV Exclusion** (``filter_energy_support_strict``):
    Rejects any ``e_hi > 9.0 GeV`` configuration and verifies ``max(E_kept) < 9.0 GeV`` with
    explicit excluded-row telemetry.
  - **Exposure-Invariant Track 3 OOD Gate Sweep** (``evaluate_exposure_invariant_ood_gate_sweep``):
    Evaluates ``run_exposure_invariant_v25_ood_gate`` across ``0.1x..100x`` exposure scaling,
    verifying ``< 1e-12`` ``P_prof`` drift, ``delta_eff > 0`` firing rate on true OOD, and
    matched null FAR ``<= 4%``.
  - **Honest Frequentist ``68% / 90%`` ``T1 x T2`` Coverage**
    (``evaluate_ood_t1xt2_scorecard_and_coverage`` & ``evaluate_ood_against_uq_release_bundle``):
    Computes ``GL(d)``-invariant pseudo-data ``chi2/DoF``, whitened Gaussian ``NLL``, and
    frequentist canonical / marginal / joint Mahalanobis ``68%/90%`` coverage across
    ``exp_only``, ``t2_only``, ``t1xt2_raw``, ``t1xt2_fixed``, and promoted Track 3
    ``t1xt2_rank_aware_neff`` for BOTH Mode A (Standalone) and Mode B (Beamline-Calibrated).
"""
from __future__ import annotations

import glob
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import h5py
import numpy as np
from scipy.stats import chi2 as chi2_dist

from nutmeg.data.nuisflat import (
    NuisflatOptions,
    file_entry_pieces,
    is_nuisflat_path,
    read_nuisflat_file,
)
from nutmeg.uq.external_ch_experiments import (
    MINERVA_STV_HEADLINE_OBSERVABLES,
    MINERVA_STV_OBSERVABLES,
    MODEL_E_MAX_GEV,
    MODEL_E_MIN_GEV,
    ExternalObservableData,
    MINERvALESTVEvaluator,
    select_minerva_le_stv,
    whitened_quad_nll_and_coverage,
)
from nutmeg.uq.jvp_release import UQReleaseBundle
from nutmeg.uq.microboone_2402_19216 import (
    ALL_14_BLOCKS,
    ALL_BLOCKS,
    NON_REDUNDANT_1D_BLOCKS,
    SIGMA_1E38_TO_1E36,
    MicroBooNE240219216Evaluator,
)
from nutmeg.uq.microboone_2609_40237 import (
    N_GLOBAL_BINS,
    BNBFluxSpectrum,
    MicroBooNE260940237Operator,
)
from nutmeg.uq.rate_flux import (
    _build_equilibrated_whitener,
    compute_same_beamline_transfer_cov,
)
from nutmeg.uq.t1_bounds import (
    DEFAULT_T1_FIXED_ETA1,
    DEFAULT_T1_FIXED_TAU0,
    DEFAULT_T1_SHRINKAGE_MODE,
    DEFAULT_T1XT2_V25_GATE_QUANTILE,
    DEFAULT_T1XT2_V25_SINGLE_BLOCK_WEIGHT,
    DEFAULT_T1XT2_V25_TOP_K,
    compute_invariant_v25_t1_cov,
    evaluate_v25_ood_gate,
    run_exposure_invariant_v25_ood_gate,
)

# ---------------------------------------------------------------------------
# Physical Constants & Canonical OOD Benchmark Registry
# ---------------------------------------------------------------------------
_CM2_PER_GEV_MINUS2: float = 0.3893793721e-27
GEV2_TO_1E38: float = _CM2_PER_GEV_MINUS2 / 1.0e-38  # 3.893793721e10
NUMU_PDG: int = 14
AR40_PDG: int = 1000180400
C12_PDG: int = 1000060120
PROTON_PDG: int = 2212

Z_68: float = 1.0
Z_90: float = 1.6448536269514722

DEFAULT_EXPOSURE_SCALES: Tuple[float, ...] = (0.1, 1.0, 10.0, 100.0)
DEFAULT_EPNU_HF_QEL_DIR: str = (
    "/srv/data/numu_Ar40/G18_10a_hf_qel/"
    "200to10000MeV_uniformE_uniform_0p2to10GeV/"
    "h5_shards_1M_50M_v2_coherent_recoil_fix_ratecorrected_20260724"
)
DEFAULT_EPNU_CH_OOD_DIR: str = "/srv/data/ood_holdouts_20261204"

CANONICAL_OOD_BENCHMARKS: Tuple[str, ...] = (
    "g18_10a_hf_qel_ar40",
    "neut_592_minerva_ch",
    "nuwro_25111_minerva_ch",
)

OOD_BENCHMARK_SPECS: Dict[str, Dict[str, Any]] = {
    "g18_10a_hf_qel_ar40": {
        "benchmark_id": "g18_10a_hf_qel_ar40",
        "display_name": "GENIE G18_10a_hf_qel (nu_mu Ar40)",
        "short_name": "G18_10a hf_qel (Ar40)",
        "generator": "GENIE",
        "version": "3.x",
        "tune": "G18_10a_hf_qel",
        "channel": "nu14_Ar40",
        "target": "Ar40",
        "experiment_suite": "microboone_ar40",
        "default_epnu_path": DEFAULT_EPNU_HF_QEL_DIR,
        "file_patterns": ("*hf_qel*.h5", "*.h5"),
        "leakage_regexes": (
            r"(?:^|[^a-z0-9])g18_10a_hf_qel(?:$|[^a-z0-9])",
            r"(?:^|[^a-z0-9])hf_qel(?:$|[^a-z0-9])",
            r"(?:^|[^a-z0-9])hfqel(?:$|[^a-z0-9])",
        ),
    },
    "neut_592_minerva_ch": {
        "benchmark_id": "neut_592_minerva_ch",
        "display_name": "NEUT 5.9.2 (MINERvA LE FHC CH)",
        "short_name": "NEUT 5.9.2 (CH)",
        "generator": "NEUT",
        "version": "5.9.2",
        "tune": "default",
        "channel": "nu14_C12",
        "target": "CH",
        "experiment_suite": "minerva_le_ch",
        "default_epnu_path": DEFAULT_EPNU_CH_OOD_DIR,
        "file_patterns": (
            "h5v2_neut592/**/*.h5",
            "*NEUT592*.h5",
            "*neut*592*.h5",
            "*NEUT592*NUISFLAT.root",
            "*NEUT592*.root",
            "*neut*592*.root",
            "*neut*5.9.2*.root",
        ),
        "leakage_regexes": (
            r"(?:^|[^a-z0-9])neut[-_ ]?v?5\.?9\.?2(?:$|[^a-z0-9])",
            r"(?:^|[^a-z0-9])5\.9\.2(?:$|[^a-z0-9])",
        ),
    },
    "nuwro_25111_minerva_ch": {
        "benchmark_id": "nuwro_25111_minerva_ch",
        "display_name": "NuWro 25.11.1 (MINERvA LE FHC CH)",
        "short_name": "NuWro 25.11.1 (CH)",
        "generator": "NuWro",
        "version": "25.11.1",
        "tune": "default",
        "channel": "nu14_C12",
        "target": "CH",
        "experiment_suite": "minerva_le_ch",
        "default_epnu_path": DEFAULT_EPNU_CH_OOD_DIR,
        "file_patterns": (
            "h5v2_nuwro2511/**/*.h5",
            "h5v2_nuwro25111/**/*.h5",
            "*NUWROv25.11.1*.h5",
            "*nuwro*25*11*1*.h5",
            "*NUWROv25.11.1*NUISFLAT.root",
            "*NUWROv25.11.1*.root",
            "*nuwro*25.11.1*.root",
            "*nuwro*25_11_1*.root",
        ),
        "leakage_regexes": (
            r"(?:^|[^a-z0-9])nuwro[-_ ]?v?25[._]11[._]1(?:$|[^a-z0-9])",
            r"(?:^|[^a-z0-9])25\.11\.1(?:$|[^a-z0-9])",
        ),
    },
}

_COMPILED_OOD_REGEXES: Dict[str, Tuple[re.Pattern[str], ...]] = {
    bid: tuple(re.compile(pat, re.IGNORECASE) for pat in spec["leakage_regexes"])
    for bid, spec in OOD_BENCHMARK_SPECS.items()
}


# ---------------------------------------------------------------------------
# 1. Strict OOD Provenance Leakage Guard (Fail-Loud, Fail-Closed)
# ---------------------------------------------------------------------------
class OODLeakageError(RuntimeError):
    """Raised whenever a strictly held-out OOD generator leaks into training worlds."""


@dataclass(frozen=True)
class OODProvenanceAudit:
    """Machine-readable audit proving none of the OOD generators appeared in training worlds."""

    passed: bool
    ood_benchmarks_checked: Tuple[str, ...]
    sources_checked: Tuple[str, ...]
    n_trained_worlds_checked: int
    trained_world_names: Tuple[str, ...]
    explicitly_held_out_worlds: Tuple[str, ...]
    leaked_matches: Tuple[Dict[str, str], ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": bool(self.passed),
            "ood_benchmarks_checked": list(self.ood_benchmarks_checked),
            "sources_checked": list(self.sources_checked),
            "n_trained_worlds_checked": int(self.n_trained_worlds_checked),
            "trained_world_names": list(self.trained_world_names),
            "explicitly_held_out_worlds": list(self.explicitly_held_out_worlds),
            "leaked_matches": [dict(m) for m in self.leaked_matches],
        }


def match_ood_benchmarks(
    world_label: str,
    ood_benchmarks: Sequence[str] = CANONICAL_OOD_BENCHMARKS,
) -> List[str]:
    """Return every canonical OOD benchmark ID matched by ``world_label``."""
    text = str(world_label or "").strip()
    if not text:
        return []
    hits: List[str] = []
    for bid in ood_benchmarks:
        if bid not in _COMPILED_OOD_REGEXES:
            raise ValueError(f"Unknown OOD benchmark id {bid!r}; expected one of {CANONICAL_OOD_BENCHMARKS}")
        if any(rx.search(text) is not None for rx in _COMPILED_OOD_REGEXES[bid]):
            hits.append(bid)
    return hits


def _extract_worlds_from_registry(
    reg: Mapping[str, Any],
    *,
    source_label: str,
    allow_explicit_held_out: bool,
) -> Tuple[List[Tuple[str, str]], List[str]]:
    """Return ``(active_pairs[(source, label)], explicitly_held_out_labels)`` from a ``worlds.json`` mapping."""
    active: List[Tuple[str, str]] = []
    held_out_list: List[str] = []

    worlds = reg.get("worlds")
    if isinstance(worlds, Sequence) and not isinstance(worlds, (str, bytes)):
        for idx, w in enumerate(worlds):
            if isinstance(w, Mapping):
                parts = [
                    str(w.get("tag") or "").strip(),
                    f"{w.get('name', '')} / {w.get('release', '')} / {w.get('tune', '')}".strip(" /"),
                    str(w.get("tune") or "").strip(),
                    str(w.get("release") or "").strip(),
                ]
                combined = " | ".join(p for p in parts if p)
                is_held = bool(w.get("held_out", False))
                share_raw = w.get("share", 0.0 if is_held else 1.0)
                share_val = 0.0 if share_raw is None else float(share_raw)
                # Strictly held out ONLY if BOTH held_out=True AND share == 0.0
                if allow_explicit_held_out and is_held and share_val <= 0.0:
                    held_out_list.append(combined or f"world_{idx}")
                else:
                    active.append((f"{source_label}.worlds[{idx}]", combined or f"world_{idx}"))
            elif isinstance(w, str):
                active.append((f"{source_label}.worlds[{idx}]", w))

    channels = reg.get("channels")
    if isinstance(channels, Mapping):
        for ch_name, ch_info in channels.items():
            if not isinstance(ch_info, Mapping):
                continue
            act_w = ch_info.get("active_worlds")
            if isinstance(act_w, Sequence) and not isinstance(act_w, (str, bytes)):
                for tag in act_w:
                    active.append((f"{source_label}.channels.{ch_name}.active_worlds", str(tag)))

    return active, held_out_list


def _extract_worlds_from_ckpt(
    ckpt: Mapping[str, Any],
    *,
    source_label: str,
    allow_explicit_held_out: bool,
) -> Tuple[List[Tuple[str, str]], List[str]]:
    """Extract all world-name provenance fields from a loaded checkpoint dictionary."""
    active: List[Tuple[str, str]] = []
    held_out: List[str] = []

    def _add_seq(sub_label: str, seq: Any, flags: Any = None) -> None:
        if not isinstance(seq, Sequence) or isinstance(seq, (str, bytes)):
            return
        flag_list: Optional[List[bool]] = None
        if isinstance(flags, (Sequence, np.ndarray)) and not isinstance(flags, (str, bytes)):
            flag_list = [bool(x) for x in flags]
            if len(flag_list) != len(seq):
                flag_list = None
        for i, item in enumerate(seq):
            lbl = str(item)
            if allow_explicit_held_out and flag_list is not None and flag_list[i]:
                held_out.append(lbl)
            else:
                active.append((f"{sub_label}[{i}]", lbl))

    _add_seq(f"{source_label}.world_names", ckpt.get("world_names"), ckpt.get("held_out_flags"))
    for container_key in ("contract", "meta", "metadata"):
        sub = ckpt.get(container_key)
        if isinstance(sub, Mapping):
            _add_seq(f"{source_label}.{container_key}.world_names", sub.get("world_names"), sub.get("held_out_flags"))
            _add_seq(f"{source_label}.{container_key}.trained_world_names", sub.get("trained_world_names"))
            _add_seq(f"{source_label}.{container_key}.labels", sub.get("labels"), sub.get("held_out"))

    if isinstance(ckpt.get("registry"), Mapping):
        a2, h2 = _extract_worlds_from_registry(
            ckpt["registry"],
            source_label=f"{source_label}.registry",
            allow_explicit_held_out=allow_explicit_held_out,
        )
        active.extend(a2)
        held_out.extend(h2)
    elif isinstance(ckpt.get("worlds"), Sequence) and not isinstance(ckpt.get("worlds"), (str, bytes)):
        a2, h2 = _extract_worlds_from_registry(
            {"worlds": ckpt["worlds"]},
            source_label=source_label,
            allow_explicit_held_out=allow_explicit_held_out,
        )
        active.extend(a2)
        held_out.extend(h2)

    return active, held_out


def assert_ood_generators_strictly_held_out(
    *,
    world_names: Optional[Sequence[str]] = None,
    held_out_flags: Optional[Sequence[bool]] = None,
    registry: Optional[Mapping[str, Any] | str | Path] = None,
    ckpt: Optional[Mapping[str, Any]] = None,
    fisher_npz: Optional[Mapping[str, Any] | str | Path] = None,
    uq_bundle: Optional[UQReleaseBundle | Mapping[str, Any]] = None,
    ood_benchmarks: Sequence[str] = CANONICAL_OOD_BENCHMARKS,
    allow_explicit_held_out_in_registry: bool = True,
) -> OODProvenanceAudit:
    """Strictly verify that NONE of the OOD benchmarks appear in active/trained world names.

    Fail-closed: raises ``ValueError`` if zero world names are available across all inputs.
    Fail-loud: raises ``OODLeakageError`` naming every offending source, world, and benchmark.
    """
    ood_ids = tuple(str(b) for b in ood_benchmarks)
    for bid in ood_ids:
        if bid not in OOD_BENCHMARK_SPECS:
            raise ValueError(f"Unknown OOD benchmark id {bid!r}; expected subset of {CANONICAL_OOD_BENCHMARKS}")

    active_pairs: List[Tuple[str, str]] = []
    held_out_worlds: List[str] = []
    sources: List[str] = []

    if world_names is not None:
        sources.append("world_names")
        wn_list = [str(x) for x in world_names]
        if held_out_flags is not None:
            ho_list = [bool(x) for x in held_out_flags]
            if len(ho_list) != len(wn_list):
                raise ValueError(
                    f"held_out_flags length ({len(ho_list)}) != world_names length ({len(wn_list)})"
                )
            for idx, (lbl, is_ho) in enumerate(zip(wn_list, ho_list)):
                if allow_explicit_held_out_in_registry and is_ho:
                    held_out_worlds.append(lbl)
                else:
                    active_pairs.append((f"world_names[{idx}]", lbl))
        else:
            for idx, lbl in enumerate(wn_list):
                active_pairs.append((f"world_names[{idx}]", lbl))

    if registry is not None:
        if isinstance(registry, (str, Path)):
            reg_path = Path(registry)
            if not reg_path.exists():
                raise FileNotFoundError(f"worlds.json registry not found: {reg_path}")
            reg_obj = json.loads(reg_path.read_text(encoding="utf-8"))
            src_lbl = f"registry({reg_path.name})"
        else:
            reg_obj = registry
            src_lbl = "registry"
        sources.append(src_lbl)
        a_reg, h_reg = _extract_worlds_from_registry(
            reg_obj,
            source_label=src_lbl,
            allow_explicit_held_out=allow_explicit_held_out_in_registry,
        )
        active_pairs.extend(a_reg)
        held_out_worlds.extend(h_reg)

    if ckpt is not None:
        sources.append("ckpt")
        a_ck, h_ck = _extract_worlds_from_ckpt(
            ckpt,
            source_label="ckpt",
            allow_explicit_held_out=allow_explicit_held_out_in_registry,
        )
        active_pairs.extend(a_ck)
        held_out_worlds.extend(h_ck)

    if fisher_npz is not None:
        if isinstance(fisher_npz, (str, Path)):
            fp = Path(fisher_npz)
            if not fp.exists():
                raise FileNotFoundError(f"Fisher NPZ not found: {fp}")
            with np.load(fp, allow_pickle=True) as zf:
                fb_dict: Dict[str, Any] = {k: zf[k] for k in zf.files}
            src_fb = f"fisher_npz({fp.name})"
        else:
            fb_dict = dict(fisher_npz)
            src_fb = "fisher_npz"
        sources.append(src_fb)
        if "labels" in fb_dict:
            labels_fb = [str(x) for x in np.asarray(fb_dict["labels"]).reshape(-1)]
            ho_fb = (
                [bool(x) for x in np.asarray(fb_dict["held_out"]).reshape(-1)]
                if "held_out" in fb_dict
                else [False] * len(labels_fb)
            )
            if len(ho_fb) != len(labels_fb):
                ho_fb = [False] * len(labels_fb)
            for idx, (lbl, is_ho) in enumerate(zip(labels_fb, ho_fb)):
                if allow_explicit_held_out_in_registry and is_ho:
                    held_out_worlds.append(lbl)
                else:
                    active_pairs.append((f"{src_fb}.labels[{idx}]", lbl))

    if uq_bundle is not None:
        sources.append("uq_bundle")
        meta = uq_bundle.metadata if isinstance(uq_bundle, UQReleaseBundle) else dict(uq_bundle.get("metadata") or {})
        if isinstance(meta, Mapping):
            for key in ("world_names", "trained_world_names", "labels"):
                seq = meta.get(key)
                if isinstance(seq, Sequence) and not isinstance(seq, (str, bytes)):
                    for idx, lbl in enumerate(seq):
                        active_pairs.append((f"uq_bundle.metadata.{key}[{idx}]", str(lbl)))

    if not active_pairs:
        raise ValueError(
            "OOD provenance guard failed closed: zero active world names found across provided sources "
            f"{sources!r}. Supply non-empty world_names, registry, ckpt, fisher_npz, or uq_bundle metadata."
        )

    leaks: List[Dict[str, str]] = []
    for src, lbl in active_pairs:
        hits = match_ood_benchmarks(lbl, ood_ids)
        for bid in hits:
            leaks.append({"source": src, "world_name": lbl, "matched_benchmark": bid})

    unique_trained = tuple(dict.fromkeys(lbl for _, lbl in active_pairs))
    unique_held = tuple(dict.fromkeys(held_out_worlds))
    audit = OODProvenanceAudit(
        passed=(len(leaks) == 0),
        ood_benchmarks_checked=ood_ids,
        sources_checked=tuple(sources),
        n_trained_worlds_checked=len(unique_trained),
        trained_world_names=unique_trained,
        explicitly_held_out_worlds=unique_held,
        leaked_matches=tuple(leaks),
    )
    if leaks:
        detail = "; ".join(
            f"{m['matched_benchmark']} matched in {m['source']}={m['world_name']!r}" for m in leaks[:8]
        )
        raise OODLeakageError(
            f"STRICT OOD LEAKAGE DETECTED ({len(leaks)} match(es)): {detail}. "
            "Refusing to evaluate leaked generator as true OOD."
        )
    return audit


# ---------------------------------------------------------------------------
# 2. Strict Energy-Support Filter (9-10 GeV Exclusion Contract)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class EnergySupportAudit:
    """Explicit row-level audit verifying strict ``[e_lo, e_hi)`` support with ``e_hi <= 9.0 GeV``."""

    e_lo_gev: float
    e_hi_gev: float
    n_raw_rows: int
    n_nonfinite: int
    n_excluded_lt_elo: int
    n_excluded_9_to_10_gev: int
    n_excluded_ge_ehi: int
    n_kept_rows: int
    e_min_kept_gev: float
    e_max_kept_gev: float
    strictly_excludes_9_10_gev: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "e_lo_gev": float(self.e_lo_gev),
            "e_hi_gev": float(self.e_hi_gev),
            "n_raw_rows": int(self.n_raw_rows),
            "n_nonfinite": int(self.n_nonfinite),
            "n_excluded_lt_elo": int(self.n_excluded_lt_elo),
            "n_excluded_9_to_10_gev": int(self.n_excluded_9_to_10_gev),
            "n_excluded_ge_ehi": int(self.n_excluded_ge_ehi),
            "n_kept_rows": int(self.n_kept_rows),
            "e_min_kept_gev": float(self.e_min_kept_gev),
            "e_max_kept_gev": float(self.e_max_kept_gev),
            "strictly_excludes_9_10_gev": bool(self.strictly_excludes_9_10_gev),
        }


def filter_energy_support_strict(
    e_nu_gev: np.ndarray,
    *,
    e_lo: float = MODEL_E_MIN_GEV,
    e_hi: float = MODEL_E_MAX_GEV,
) -> Tuple[np.ndarray, EnergySupportAudit]:
    """Return boolean keep mask and audit strictly enforcing ``[e_lo, e_hi)`` with ``e_hi <= 9.0 GeV``."""
    emin = float(e_lo)
    emax = float(e_hi)
    if not (math.isfinite(emin) and math.isfinite(emax)) or emin <= 0.0 or emin >= emax:
        raise ValueError(f"Invalid energy support [{e_lo}, {e_hi}) GeV")
    if emax > MODEL_E_MAX_GEV + 1e-12:
        raise ValueError(
            f"Upper energy bound e_hi={emax} GeV violates strict 9-10 GeV exclusion contract "
            f"(maximum allowed e_hi={MODEL_E_MAX_GEV} GeV)."
        )

    e = np.asarray(e_nu_gev, dtype=np.float64).reshape(-1)
    finite = np.isfinite(e)
    n_raw = int(e.size)
    n_nonfin = int(np.sum(~finite))
    lt_elo = finite & (e < emin)
    ge_ehi = finite & (e >= emax)
    in_9_10 = finite & (e >= 9.0) & (e <= 10.0)
    keep = finite & (e >= emin) & (e < emax)
    n_kept = int(np.sum(keep))
    if n_kept > 0:
        e_min_k = float(np.min(e[keep]))
        e_max_k = float(np.max(e[keep]))
        no_9_10 = bool(e_max_k < 9.0)
    else:
        e_min_k = float("nan")
        e_max_k = float("nan")
        no_9_10 = True

    if not no_9_10:  # pragma: no cover - defensive mathematical invariant
        raise AssertionError(f"Energy filter invariant violated: e_max_kept={e_max_k} >= 9.0 GeV")

    audit = EnergySupportAudit(
        e_lo_gev=emin,
        e_hi_gev=emax,
        n_raw_rows=n_raw,
        n_nonfinite=n_nonfin,
        n_excluded_lt_elo=int(np.sum(lt_elo)),
        n_excluded_9_to_10_gev=int(np.sum(in_9_10)),
        n_excluded_ge_ehi=int(np.sum(ge_ehi)),
        n_kept_rows=n_kept,
        e_min_kept_gev=e_min_k,
        e_max_kept_gev=e_max_k,
        strictly_excludes_9_10_gev=no_9_10,
    )
    return keep, audit


def _merge_energy_audits(audits: Sequence[EnergySupportAudit], e_lo: float, e_hi: float) -> EnergySupportAudit:
    if not audits:
        return EnergySupportAudit(
            e_lo_gev=float(e_lo),
            e_hi_gev=float(e_hi),
            n_raw_rows=0,
            n_nonfinite=0,
            n_excluded_lt_elo=0,
            n_excluded_9_to_10_gev=0,
            n_excluded_ge_ehi=0,
            n_kept_rows=0,
            e_min_kept_gev=float("nan"),
            e_max_kept_gev=float("nan"),
            strictly_excludes_9_10_gev=True,
        )
    mins = [a.e_min_kept_gev for a in audits if a.n_kept_rows > 0 and math.isfinite(a.e_min_kept_gev)]
    maxs = [a.e_max_kept_gev for a in audits if a.n_kept_rows > 0 and math.isfinite(a.e_max_kept_gev)]
    e_min_k = min(mins) if mins else float("nan")
    e_max_k = max(maxs) if maxs else float("nan")
    return EnergySupportAudit(
        e_lo_gev=float(e_lo),
        e_hi_gev=float(e_hi),
        n_raw_rows=int(sum(a.n_raw_rows for a in audits)),
        n_nonfinite=int(sum(a.n_nonfinite for a in audits)),
        n_excluded_lt_elo=int(sum(a.n_excluded_lt_elo for a in audits)),
        n_excluded_9_to_10_gev=int(sum(a.n_excluded_9_to_10_gev for a in audits)),
        n_excluded_ge_ehi=int(sum(a.n_excluded_ge_ehi for a in audits)),
        n_kept_rows=int(sum(a.n_kept_rows for a in audits)),
        e_min_kept_gev=e_min_k,
        e_max_kept_gev=e_max_k,
        strictly_excludes_9_10_gev=bool(all(a.strictly_excludes_9_10_gev for a in audits) and (not maxs or e_max_k < 9.0)),
    )


# ---------------------------------------------------------------------------
# 3. OOD Pseudo-Data Loaders: (1) G18_10a_hf_qel Ar40, (2) NEUT 5.9.2 / NuWro 25.11.1 CH
# ---------------------------------------------------------------------------
def _resolve_h5_shard_files(
    source: str | Path | Sequence[str | Path],
    *,
    preferred_splits: Sequence[str] = ("val", "test", "train"),
    patterns: Sequence[str] = ("*.h5",),
) -> List[Path]:
    """Resolve one or more H5 shard paths from a file, directory, glob, or sequence."""
    items: List[str | Path] = [source] if isinstance(source, (str, Path)) else list(source)
    out: List[Path] = []
    for item in items:
        s = str(item)
        if any(ch in s for ch in ("*", "?", "[")):
            out.extend(Path(p) for p in sorted(glob.glob(s)))
            continue
        p = Path(s)
        if p.is_file():
            out.append(p)
        elif p.is_dir():
            found_dir: List[Path] = []
            for split_name in preferred_splits:
                sub = p / split_name
                if sub.is_dir():
                    for pat in patterns:
                        found_dir.extend(sorted(sub.glob(pat)))
                    if found_dir:
                        break
            if not found_dir:
                for pat in patterns:
                    found_dir.extend(sorted(p.glob(pat)))
            if not found_dir:
                for pat in patterns:
                    found_dir.extend(sorted(p.rglob(pat)))
            out.extend(found_dir)
    # Deduplicate preserving order
    unique = list(dict.fromkeys(p for p in out if p.exists()))
    if not unique:
        raise FileNotFoundError(f"No H5 shard files found for source={source!r}")
    return unique


def _resolve_minerva_ood_files(
    source: str | Path | Sequence[str | Path],
    *,
    benchmark_id: str,
    input_format: str = "auto",
) -> Tuple[List[Path], str]:
    """Resolve MINERvA CH OOD files and detect format ('nuisflat' vs 'h5v2')."""
    fmt = str(input_format).strip().lower()
    if fmt not in ("auto", "nuisflat", "h5v2"):
        raise ValueError(f"Unsupported input_format={input_format!r}; expected 'auto', 'nuisflat', or 'h5v2'")

    spec = OOD_BENCHMARK_SPECS.get(benchmark_id)
    patterns = spec["file_patterns"] if spec is not None else ("*.h5", "*NUISFLAT.root", "*.root")

    items: List[str | Path] = [source] if isinstance(source, (str, Path)) else list(source)
    candidates: List[Path] = []
    for item in items:
        s = str(item)
        if any(ch in s for ch in ("*", "?", "[")):
            candidates.extend(Path(p) for p in sorted(glob.glob(s)))
            continue
        p = Path(s)
        if p.is_file():
            candidates.append(p)
        elif p.is_dir():
            matched_specific: List[Path] = []
            for pat in patterns:
                matched = sorted(p.glob(pat)) if "**" in pat else sorted(p.rglob(pat))
                if matched:
                    matched_specific.extend(matched)
            if matched_specific:
                candidates.extend(matched_specific)
            else:
                # Dedicated benchmark directory (e.g. .../h5v2_neut592/ containing train/val/test/*.h5)
                candidates.extend(sorted(p.rglob("*.h5")))
                candidates.extend(sorted(p.rglob("*.root")))

    unique = list(dict.fromkeys(p for p in candidates if p.exists()))
    if fmt == "h5v2":
        h5s = [p for p in unique if p.suffix.lower() in (".h5", ".hdf5")]
        if not h5s:
            raise FileNotFoundError(f"No v2 H5 files found for {benchmark_id} under {source!r}")
        return h5s, "h5v2"
    if fmt == "nuisflat":
        roots = [p for p in unique if p.suffix.lower() == ".root" or is_nuisflat_path(p)]
        if not roots:
            raise FileNotFoundError(f"No NUISFLAT ROOT files found for {benchmark_id} under {source!r}")
        return roots, "nuisflat"

    # auto: prefer converted v2 H5 if present, else direct NUISFLAT ROOT
    h5s = [p for p in unique if p.suffix.lower() in (".h5", ".hdf5")]
    roots = [p for p in unique if p.suffix.lower() == ".root" or is_nuisflat_path(p)]
    if h5s:
        return h5s, "h5v2"
    if roots:
        return roots, "nuisflat"
    raise FileNotFoundError(f"No H5 or NUISFLAT ROOT files found for {benchmark_id} under {source!r}")


def project_2609_truth_xsec(z_target: Mapping[str, Any], sigma_true_183: np.ndarray) -> np.ndarray:
    """Apply exact ``T @ A_C`` projection from 183 unfolded truth cross sections (``1e-38 cm^2/Ar``)."""
    s = np.asarray(sigma_true_183, dtype=np.float64).reshape(-1)
    idx = np.asarray(z_target["bin_indices"], dtype=np.int64)
    s_sub = s[idx] if (s.shape[0] == N_GLOBAL_BINS and idx.size != N_GLOBAL_BINS) else s
    return np.asarray(z_target["t_map"], dtype=np.float64) @ (
        np.asarray(z_target["ac_sub"], dtype=np.float64) @ s_sub
    )


def project_2609_truth_cov(z_target: Mapping[str, Any], cov_183: np.ndarray) -> np.ndarray:
    """Propagate ``(183, 183)`` truth cross-section covariance into ``2609`` target space."""
    idx = np.asarray(z_target["bin_indices"], dtype=np.int64)
    j_lin = np.asarray(z_target["t_map"], dtype=np.float64) @ np.asarray(z_target["ac_sub"], dtype=np.float64)
    c_sub = np.asarray(cov_183, dtype=np.float64)[np.ix_(idx, idx)]
    c_proj = j_lin @ c_sub @ j_lin.T
    return 0.5 * (c_proj + c_proj.T)


def load_hf_qel_ar40_pseudodata(
    h5_source: str | Path | Sequence[str | Path],
    *,
    op_2609: MicroBooNE260940237Operator,
    flux_bnb: BNBFluxSpectrum,
    targets_2609: Optional[Mapping[str, Mapping[str, Any]]] = None,
    ev_2402: Optional[MicroBooNE240219216Evaluator] = None,
    e_lo: float = MODEL_E_MIN_GEV,
    e_hi: float = MODEL_E_MAX_GEV,
    preferred_splits: Sequence[str] = ("val", "test", "train"),
    h5_split_groups: Sequence[str] = ("val", "test", "train"),
    max_events: Optional[int] = None,
    mean_sigma_tot_1e38_override: Optional[float] = None,
    chunk_size: int = 131072,
) -> Dict[str, Any]:
    """Stream ``G18_10a_hf_qel`` v2 H5 shards into BNB-folded MicroBooNE 2609 & 2402 pseudo-data.

    Strictly enforces ``e_hi <= 9.0 GeV`` (zero 9-10 GeV rows kept or binned) and computes
    exact BNB-folded absolute cross sections (``10^-38 cm^2 / Ar40`` for 2609, ``10^-36 cm^2 / Ar40``
    for 2402) together with exact streaming Kish MC covariances.
    """
    if float(e_hi) > MODEL_E_MAX_GEV + 1e-12:
        raise ValueError(
            f"G18_10a_hf_qel loader refuses e_hi={e_hi} GeV > {MODEL_E_MAX_GEV} GeV (strict 9-10 GeV exclusion)."
        )

    files = _resolve_h5_shard_files(h5_source, preferred_splits=preferred_splits)
    max_ev = None if max_events is None or int(max_events) <= 0 else int(max_events)

    # Exact streaming sufficient statistics for 2609 (183 bins) and 2402 (14 blocks / 704 bins)
    counts_183 = np.zeros(N_GLOBAL_BINS, dtype=np.float64)
    gram_183 = np.zeros((N_GLOBAL_BINS, N_GLOBAL_BINS), dtype=np.float64)
    w2_mean_183 = np.zeros(N_GLOBAL_BINS, dtype=np.float64)

    n_2402_bins = 704
    counts_2402_704 = np.zeros(n_2402_bins, dtype=np.float64)
    # Exact 95-bin shared-event Kish accumulator for NON_REDUNDANT_1D_BLOCKS
    nr_slices: List[Tuple[str, int, int, int]] = []
    off95 = 0
    for bname in NON_REDUNDANT_1D_BLOCKS:
        lo_b, hi_b = ALL_BLOCKS[bname]
        nb = hi_b - lo_b
        nr_slices.append((bname, lo_b, hi_b, off95))
        off95 += nb
    counts_2402_95 = np.zeros(off95, dtype=np.float64)
    gram_2402_95 = np.zeros((off95, off95), dtype=np.float64)
    w2_mean_2402_95 = np.zeros(off95, dtype=np.float64)

    w_bank_all_channel = 0.0  # denominator for /rate/normalization/integral_target
    w_bnb_inc_tot = 0.0
    w2_bnb_inc_tot = 0.0
    w_bnb_sig_tot = 0.0
    n_kept_tot = 0
    n_sig_2609_tot = 0
    e_min_bank_obs = float("inf")
    e_max_bank_obs = float("-inf")
    bank_span_meta_vals: List[float] = []
    int_target_gev2_vals: List[float] = []
    sf_sigma_per_nuc_vals: List[float] = []
    audits: List[EnergySupportAudit] = []
    files_read: List[str] = []

    for fp in files:
        if max_ev is not None and n_kept_tot >= max_ev:
            break
        with h5py.File(fp, "r") as h:
            grp = None
            for sp_name in h5_split_groups:
                if sp_name in h and isinstance(h[sp_name], h5py.Group) and "final_pdg" in h[sp_name]:
                    grp = h[sp_name]
                    break
            if grp is None and "final_pdg" in h:
                grp = h
            if grp is None:
                continue

            n_grp = int(grp["final_pdg"].shape[0])
            if n_grp == 0:
                continue
            files_read.append(str(fp))

            if (
                "rate" in h
                and isinstance(h["rate"], h5py.Group)
                and "normalization" in h["rate"]
                and "integral_target" in h["rate"]["normalization"]
            ):
                val = float(h["rate"]["normalization"]["integral_target"][0])
                if math.isfinite(val) and val > 0.0:
                    int_target_gev2_vals.append(val)
            elif "source_files" in h and "sigma_kept_cm2_per_nucleon" in h["source_files"]:
                sk = np.asarray(h["source_files"]["sigma_kept_cm2_per_nucleon"][:], dtype=np.float64)
                sk = sk[np.isfinite(sk) & (sk > 0.0)]
                if sk.size > 0:
                    sf_sigma_per_nuc_vals.append(float(np.mean(sk)))
                for lo_k, hi_k in (("e_min_GeV", "e_max_GeV"), ("energy_min_GeV", "energy_max_GeV"), ("e_lo", "e_hi")):
                    if lo_k in h.attrs and hi_k in h.attrs:
                        span_v = float(h.attrs[hi_k]) - float(h.attrs[lo_k])
                        if math.isfinite(span_v) and span_v > 0.0:
                            bank_span_meta_vals.append(span_v)
                            break

            has_init_pdg = "initial_pdg" in grp
            has_init_p4 = "initial_p4" in grp
            has_final_mask = "final_mask" in grp
            has_rate_w = "rate" in grp and isinstance(grp["rate"], h5py.Group) and "rate_event_weight" in grp["rate"]
            has_meta_w = "metadata" in grp and isinstance(grp["metadata"], h5py.Group) and "wght" in grp["metadata"]
            has_meta_ev = "metadata" in grp and isinstance(grp["metadata"], h5py.Group) and "Ev" in grp["metadata"]

            step = max(int(chunk_size), 1)
            for lo in range(0, n_grp, step):
                if max_ev is not None and n_kept_tot >= max_ev:
                    break
                hi = min(lo + step, n_grp)

                if has_init_p4:
                    e_raw = np.asarray(grp["initial_p4"][lo:hi, 0, 0], dtype=np.float64)
                elif has_meta_ev:
                    e_raw = np.asarray(grp["metadata"]["Ev"][lo:hi], dtype=np.float64)
                else:
                    raise KeyError(f"Cannot locate incoming neutrino energy in {fp}")

                if has_rate_w:
                    w_raw = np.asarray(grp["rate"]["rate_event_weight"][lo:hi], dtype=np.float64)
                elif has_meta_w:
                    w_raw = np.asarray(grp["metadata"]["wght"][lo:hi], dtype=np.float64)
                else:
                    w_raw = np.ones(hi - lo, dtype=np.float64)

                ch_mask = np.isfinite(w_raw) & (w_raw > 0.0)
                if has_init_pdg:
                    ipdg = np.asarray(grp["initial_pdg"][lo:hi], dtype=np.int64)
                    ch_mask &= (ipdg[:, 0] == NUMU_PDG) & (ipdg[:, 1] == AR40_PDG)

                e_ch = e_raw[ch_mask]
                w_ch = w_raw[ch_mask]
                if e_ch.size == 0:
                    continue

                keep_e, aud = filter_energy_support_strict(e_ch, e_lo=e_lo, e_hi=e_hi)
                # Respect max_events while keeping w_bank_all_channel proportional to rows inspected!
                if max_ev is not None:
                    rem = max_ev - n_kept_tot
                    n_k_chunk = int(np.sum(keep_e))
                    if n_k_chunk > rem:
                        kept_pos = np.flatnonzero(keep_e)
                        cut_idx = int(kept_pos[rem])
                        e_ch = e_ch[:cut_idx]
                        w_ch = w_ch[:cut_idx]
                        keep_e, aud = filter_energy_support_strict(e_ch, e_lo=e_lo, e_hi=e_hi)
                        # Also restrict raw row indices in [lo, hi)
                        ch_pos = np.flatnonzero(ch_mask)[:cut_idx]
                    else:
                        ch_pos = np.flatnonzero(ch_mask)
                else:
                    ch_pos = np.flatnonzero(ch_mask)

                audits.append(aud)
                w_bank_all_channel += float(np.sum(w_ch))
                fin_e = e_ch[np.isfinite(e_ch) & (e_ch > 0.0)]
                if fin_e.size > 0:
                    e_min_bank_obs = min(e_min_bank_obs, float(np.min(fin_e)))
                    e_max_bank_obs = max(e_max_bank_obs, float(np.max(fin_e)))
                if aud.n_kept_rows == 0:
                    continue

                kept_rel = ch_pos[keep_e]
                e_k = e_ch[keep_e]
                w_k = w_ch[keep_e]
                w_bnb = w_k * flux_bnb.density_at(e_k)
                pos_bnb = w_bnb > 0.0
                if not np.any(pos_bnb):
                    continue

                kept_rel = kept_rel[pos_bnb]
                e_k = e_k[pos_bnb]
                w_bnb = w_bnb[pos_bnb]

                pdg_chunk = np.asarray(grp["final_pdg"][lo:hi], dtype=np.int64)[kept_rel]
                p4_chunk = np.asarray(grp["final_p4"][lo:hi], dtype=np.float64)[kept_rel]
                mask_chunk = (
                    np.asarray(grp["final_mask"][lo:hi], dtype=bool)[kept_rel]
                    if has_final_mask
                    else (pdg_chunk != 0)
                )

                n_kept_tot += int(e_k.size)
                w_bnb_inc_tot += float(np.sum(w_bnb))
                w2_bnb_inc_tot += float(np.sum(w_bnb * w_bnb))

                ev2609 = op_2609.evaluate_events(pdg_chunk, p4_chunk, mask_chunk, weights=w_bnb)
                counts_183 += ev2609.counts_183
                n_sig_2609_tot += int(ev2609.n_signal)
                w_bnb_sig_tot += float(ev2609.signal_weight_sum)
                if ev2609.n_signal > 0:
                    ind_sp = ev2609.sparse_indicator()
                    w2_sig = ev2609.signal_weights * ev2609.signal_weights
                    ind_w2 = ind_sp.multiply(w2_sig[:, None])
                    gram_183 += (ind_sp.T @ ind_w2).toarray()
                    w2_mean_183 += np.asarray(ind_w2.sum(axis=0)).reshape(-1)

                if ev_2402 is not None:
                    inds_2402 = ev_2402.event_inclusive_bin_indicators(
                        pdg_chunk,
                        p4_chunk,
                        mask_chunk,
                        initial_e_nu_gev=e_k,
                        block_names=ALL_14_BLOCKS,
                    )
                    for bname in ALL_14_BLOCKS:
                        lo_b, hi_b = ALL_BLOCKS[bname]
                        ind_b = np.asarray(inds_2402[bname]["indicator"], dtype=np.float64)
                        counts_2402_704[lo_b:hi_b] += w_bnb @ ind_b
                    ind_95 = np.hstack(
                        [np.asarray(inds_2402[bname]["indicator"], dtype=np.float64) for bname in NON_REDUNDANT_1D_BLOCKS]
                    )
                    w2_bnb = w_bnb * w_bnb
                    counts_2402_95 += w_bnb @ ind_95
                    w2_mean_2402_95 += w2_bnb @ ind_95
                    gram_2402_95 += (ind_95.T * w2_bnb[None, :]) @ ind_95

    merged_audit = _merge_energy_audits(audits, e_lo=e_lo, e_hi=e_hi)
    if n_kept_tot == 0 or w_bnb_inc_tot <= 0.0:
        raise RuntimeError(
            f"Zero kept nu14_Ar40 events in [{e_lo}, {e_hi}) GeV with positive BNB flux from {h5_source!r}"
        )

    # Resolve absolute BNB flux-averaged cross section <sigma_tot>_{BNB, [e_lo, e_hi)} in 10^-38 cm^2/Ar40
    if mean_sigma_tot_1e38_override is not None:
        mean_sigma_tot_1e38 = float(mean_sigma_tot_1e38_override)
        sigma_source = "explicit_override"
    elif int_target_gev2_vals and w_bank_all_channel > 0.0:
        int_target_gev2 = float(np.mean(int_target_gev2_vals))
        mean_sigma_tot_1e38 = int_target_gev2 * GEV2_TO_1E38 * (w_bnb_inc_tot / w_bank_all_channel)
        sigma_source = "h5_rate_normalization_integral_target"
    elif sf_sigma_per_nuc_vals and w_bank_all_channel > 0.0:
        # Flat-flux bank average <sigma>_flat -> BNB-folded <sigma>_{BNB, [e_lo, e_hi)} via exact importance identity:
        #   int_{E_min_bank}^{E_max_bank} sigma_Ar40(E) dE = (E_max_bank - E_min_bank) * <sigma>_flat_per_Ar40
        #   <sigma>_{BNB} = [int sigma_Ar40(E) dE] * (sum_{kept} w_k phi_BNB(E_k)) / (sum_{all bank} w_j)
        if bank_span_meta_vals:
            bank_span_gev = float(np.mean(bank_span_meta_vals))
        elif math.isfinite(e_min_bank_obs) and math.isfinite(e_max_bank_obs) and e_max_bank_obs > e_min_bank_obs:
            bank_span_gev = float(e_max_bank_obs - e_min_bank_obs)
        else:
            raise ValueError(
                "Cannot determine bank energy span [E_min_bank, E_max_bank] for flat-to-BNB conversion "
                "from source_files/sigma_kept_cm2_per_nucleon."
            )
        mean_sigma_tot_1e38 = (
            float(np.mean(sf_sigma_per_nuc_vals))
            * (40.0 / 1.0e-38)
            * bank_span_gev
            * (w_bnb_inc_tot / w_bank_all_channel)
        )
        sigma_source = "h5_source_files_sigma_kept_flat_to_bnb"
    else:
        raise ValueError(
            "Unable to determine absolute cross section <sigma_tot> for G18_10a_hf_qel H5 shards: "
            "neither /rate/normalization/integral_target, source_files/sigma_kept_cm2_per_nucleon, "
            "nor mean_sigma_tot_1e38_override was provided."
        )

    f_inc_183 = counts_183 / w_bnb_inc_tot
    sigma_true_183 = mean_sigma_tot_1e38 * f_inc_183
    p_true_183 = counts_183 / max(w_bnb_sig_tot, 1e-300)
    cov_f_183 = (
        gram_183
        - np.outer(w2_mean_183, f_inc_183)
        - np.outer(f_inc_183, w2_mean_183)
        + w2_bnb_inc_tot * np.outer(f_inc_183, f_inc_183)
    ) / (w_bnb_inc_tot * w_bnb_inc_tot)
    cov_kish_183 = (mean_sigma_tot_1e38 * mean_sigma_tot_1e38) * (0.5 * (cov_f_183 + cov_f_183.T))
    cov_kish_183 = 0.5 * (cov_kish_183 + cov_kish_183.T)

    y_by_split: Dict[str, np.ndarray] = {}
    c_bank_by_split: Dict[str, np.ndarray] = {}
    if targets_2609 is not None:
        for sname, z_tgt in targets_2609.items():
            y_by_split[sname] = project_2609_truth_xsec(z_tgt, sigma_true_183)
            c_bank_by_split[sname] = project_2609_truth_cov(z_tgt, cov_kish_183)

    out: Dict[str, Any] = {
        "benchmark_id": "g18_10a_hf_qel_ar40",
        "display_name": OOD_BENCHMARK_SPECS["g18_10a_hf_qel_ar40"]["display_name"],
        "channel": "nu14_Ar40",
        "files_read": files_read,
        "energy_audit": merged_audit.to_dict(),
        "n_events_kept": int(n_kept_tot),
        "n_signal_2609": int(n_sig_2609_tot),
        "signal_fraction_2609_weighted": float(w_bnb_sig_tot / w_bnb_inc_tot),
        "bnb_ess": float((w_bnb_inc_tot * w_bnb_inc_tot) / max(w2_bnb_inc_tot, 1e-300)),
        "mean_sigma_tot_1e38": float(mean_sigma_tot_1e38),
        "sigma_source": sigma_source,
        "p_true_183": p_true_183,
        "sigma_true_183": sigma_true_183,
        "cov_kish_183": cov_kish_183,
        "y_by_split": y_by_split,
        "c_bank_by_split": c_bank_by_split,
    }

    if ev_2402 is not None:
        sig_36 = SIGMA_1E38_TO_1E36 * mean_sigma_tot_1e38
        r_inc_704 = counts_2402_704 / w_bnb_inc_tot
        p_diff_704 = np.zeros(n_2402_bins, dtype=np.float64)
        by_block: Dict[str, Dict[str, Any]] = {}
        for bname in ALL_14_BLOCKS:
            lo_b, hi_b = ALL_BLOCKS[bname]
            op_b = ev_2402.block_rate_shape_operator(bname)
            p_b = sig_36 * (np.asarray(op_b["m_diff_from_inc_prob"], dtype=np.float64) @ r_inc_704[lo_b:hi_b])
            p_diff_704[lo_b:hi_b] = p_b
            by_block[bname] = {"p_diff": p_b, "r_inc": r_inc_704[lo_b:hi_b]}

        r_inc_95 = counts_2402_95 / w_bnb_inc_tot
        cov_r_95 = (
            gram_2402_95
            - np.outer(w2_mean_2402_95, r_inc_95)
            - np.outer(r_inc_95, w2_mean_2402_95)
            + w2_bnb_inc_tot * np.outer(r_inc_95, r_inc_95)
        ) / (w_bnb_inc_tot * w_bnb_inc_tot)
        cov_r_95 = 0.5 * (cov_r_95 + cov_r_95.T)

        jop_2402 = ev_2402.joint_rate_shape_operator(NON_REDUNDANT_1D_BLOCKS)
        m_diff_95 = np.asarray(jop_2402["m_diff_from_inc_prob_joint"], dtype=np.float64)
        q_93 = np.asarray(jop_2402["q_joint"], dtype=np.float64)
        p_diff_95 = sig_36 * (m_diff_95 @ r_inc_95)
        y_2402_1d_q = q_93.T @ p_diff_95
        c_bank_95 = (sig_36 * sig_36) * (m_diff_95 @ cov_r_95 @ m_diff_95.T)
        c_bank_95 = 0.5 * (c_bank_95 + c_bank_95.T)
        c_bank_1d_q = 0.5 * ((q_93.T @ c_bank_95 @ q_93) + (q_93.T @ c_bank_95 @ q_93).T)

        out["ext_2402"] = {
            "p_diff_704": p_diff_704,
            "r_inc_704": r_inc_704,
            "p_diff_1d_95": p_diff_95,
            "y_2402_1d_q": y_2402_1d_q,
            "c_bank_1d_95": c_bank_95,
            "c_bank_1d_q": c_bank_1d_q,
            "blocks": by_block,
        }

    return out


def _nuisflat_arrays_to_final_state_padded(
    arrays: Any,
    *,
    max_slots: int = 64,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack NUISFLAT awkward record (primary lepton + final hadrons) into padded ``(final_pdg, final_p4, final_mask, beam_dir)``."""
    import awkward as ak

    n = int(len(arrays))
    if n == 0:
        return (
            np.zeros((0, 1), dtype=np.int64),
            np.zeros((0, 1, 4), dtype=np.float64),
            np.zeros((0, 1), dtype=bool),
            np.zeros((0, 3), dtype=np.float64),
        )

    nf = np.asarray(ak.to_numpy(arrays["nf"]), dtype=np.int64)
    n_had_max = min(int(np.max(nf)) if nf.size else 0, max(int(max_slots) - 1, 1))
    n_slots = 1 + n_had_max

    final_pdg = np.zeros((n, n_slots), dtype=np.int64)
    final_p4 = np.zeros((n, n_slots, 4), dtype=np.float64)
    final_mask = np.zeros((n, n_slots), dtype=bool)

    # Slot 0: primary lepton
    final_pdg[:, 0] = np.asarray(ak.to_numpy(arrays["fspl"]), dtype=np.int64)
    final_p4[:, 0, 0] = np.asarray(ak.to_numpy(arrays["El"]), dtype=np.float64)
    final_p4[:, 0, 1] = np.asarray(ak.to_numpy(arrays["pxl"]), dtype=np.float64)
    final_p4[:, 0, 2] = np.asarray(ak.to_numpy(arrays["pyl"]), dtype=np.float64)
    final_p4[:, 0, 3] = np.asarray(ak.to_numpy(arrays["pzl"]), dtype=np.float64)
    final_mask[:, 0] = final_pdg[:, 0] != 0

    # Slots 1..n_had_max: final-state hadrons (vectorized pad_none -> fill_none)
    if n_had_max > 0:
        pdgf_p = ak.to_numpy(ak.fill_none(ak.pad_none(arrays["pdgf"], n_had_max, axis=1, clip=True), 0))
        ef_p = ak.to_numpy(ak.fill_none(ak.pad_none(arrays["Ef"], n_had_max, axis=1, clip=True), 0.0))
        pxf_p = ak.to_numpy(ak.fill_none(ak.pad_none(arrays["pxf"], n_had_max, axis=1, clip=True), 0.0))
        pyf_p = ak.to_numpy(ak.fill_none(ak.pad_none(arrays["pyf"], n_had_max, axis=1, clip=True), 0.0))
        pzf_p = ak.to_numpy(ak.fill_none(ak.pad_none(arrays["pzf"], n_had_max, axis=1, clip=True), 0.0))
        final_pdg[:, 1:] = np.asarray(pdgf_p, dtype=np.int64)
        final_p4[:, 1:, 0] = np.asarray(ef_p, dtype=np.float64)
        final_p4[:, 1:, 1] = np.asarray(pxf_p, dtype=np.float64)
        final_p4[:, 1:, 2] = np.asarray(pyf_p, dtype=np.float64)
        final_p4[:, 1:, 3] = np.asarray(pzf_p, dtype=np.float64)
        final_mask[:, 1:] = final_pdg[:, 1:] != 0

    beam_dir = np.column_stack(
        [
            np.asarray(ak.to_numpy(arrays["pxv"]), dtype=np.float64),
            np.asarray(ak.to_numpy(arrays["pyv"]), dtype=np.float64),
            np.asarray(ak.to_numpy(arrays["pzv"]), dtype=np.float64),
        ]
    )
    b_norm = np.linalg.norm(beam_dir, axis=1)
    bad_b = (~np.isfinite(b_norm)) | (b_norm <= 1e-12)
    if np.any(bad_b):
        beam_dir[bad_b] = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return final_pdg, final_p4, final_mask, beam_dir


def load_minerva_ch_ood_pseudodata(
    source: str | Path | Sequence[str | Path],
    *,
    benchmark_id: str,
    ev_minerva: MINERvALESTVEvaluator,
    input_format: str = "auto",
    e_lo: float = MODEL_E_MIN_GEV,
    e_hi: float = MODEL_E_MAX_GEV,
    max_events: Optional[int] = None,
    piece_entries: int = 250_000,
    h5_splits: Sequence[str] = ("train", "val", "test"),
    observable_names: Optional[Sequence[str]] = None,
    sigma_per_nucleon_1e38_override: Optional[float] = None,
    target_composition_mode: str = "auto",
) -> Dict[str, Any]:
    """Load ``NEUT 5.9.2`` or ``NuWro 25.11.1`` MINERvA LE FHC CH events into exact STV pseudo-data.

    Reads EITHER NUISFLAT ROOT directly via ``nutmeg/data/nuisflat.py`` OR converted v2 H5
    shards, strictly filters to ``[e_lo, e_hi)`` (``e_hi <= 9.0 GeV``) for apples-to-apples
    model support parity, automatically converts pure-``C12`` NUISANCE per-nucleon cross sections
    by ``12/13`` to ``per CH nucleon`` (while keeping ``CH = C12 + H1`` samples at ``1.0`` and
    verifying H1 ``CC0pi`` STV signal vanishes), and computes exact STV cross sections
    (``10^-38 cm^2 / unit / nucleon``) and MC covariances.
    """
    if float(e_hi) > MODEL_E_MAX_GEV + 1e-12:
        raise ValueError(
            f"MINERvA CH OOD loader refuses e_hi={e_hi} GeV > {MODEL_E_MAX_GEV} GeV (strict 9-10 GeV exclusion)."
        )
    tc_mode = str(target_composition_mode).strip().lower()
    if tc_mode not in ("auto", "ch", "c12"):
        raise ValueError(
            f"Unsupported target_composition_mode={target_composition_mode!r}; expected 'auto', 'CH', or 'C12'"
        )

    files, fmt = _resolve_minerva_ood_files(source, benchmark_id=benchmark_id, input_format=input_format)
    obs_names = tuple(ev_minerva.observable_names if observable_names is None else observable_names)
    max_ev = None if max_events is None or int(max_events) <= 0 else int(max_events)

    # Streaming accumulators in exact cross-section-weight units (dsigma_i = w_i * scale_eff_1e38)
    counts_xsec: Dict[str, np.ndarray] = {on: np.zeros(ev_minerva.observable(on).n_bins, dtype=np.float64) for on in obs_names}
    gram_xsec: Dict[str, np.ndarray] = {
        on: np.zeros((ev_minerva.observable(on).n_bins, ev_minerva.observable(on).n_bins), dtype=np.float64)
        for on in obs_names
    }
    w2_xsec_mean: Dict[str, np.ndarray] = {
        on: np.zeros(ev_minerva.observable(on).n_bins, dtype=np.float64) for on in obs_names
    }
    # Also track full-flux high-E (>= 9 GeV) signal count as an explicit truncation diagnostic
    n_high_e_ge9_signal = 0
    n_h1_cc0pi_stv_signal = 0
    n_kept_tot = 0
    n_signal_tot = 0
    n_c12_kept = 0
    n_h1_kept = 0
    sigma_in_window_1e38 = 0.0
    sigma2_in_window_1e38 = 0.0
    audits: List[EnergySupportAudit] = []
    files_read: List[str] = []

    def _accumulate_chunk(
        final_pdg: np.ndarray,
        final_p4: np.ndarray,
        final_mask: np.ndarray,
        e_nu: np.ndarray,
        dsigma_1e38: np.ndarray,
        tgt_a: Optional[np.ndarray],
        beam_dir: Optional[np.ndarray],
    ) -> None:
        nonlocal n_high_e_ge9_signal, n_h1_cc0pi_stv_signal, n_kept_tot, n_signal_tot
        nonlocal n_c12_kept, n_h1_kept, sigma_in_window_1e38, sigma2_in_window_1e38

        keep_e, aud = filter_energy_support_strict(e_nu, e_lo=e_lo, e_hi=e_hi)
        audits.append(aud)

        # Diagnostic count of high-E (>= 9 GeV) signal events (NEVER included in support-matched pseudo-data!)
        hi_mask = np.isfinite(e_nu) & (e_nu >= 9.0) & (dsigma_1e38 > 0.0)
        if np.any(hi_mask):
            hi_sel = select_minerva_le_stv(
                final_pdg[hi_mask],
                final_p4[hi_mask],
                final_mask[hi_mask],
                beam_dir=(None if beam_dir is None else beam_dir[hi_mask]),
            )
            n_high_e_ge9_signal += int(np.sum(hi_sel["signal_mask"]))

        pos_k = keep_e & np.isfinite(dsigma_1e38) & (dsigma_1e38 > 0.0)
        if not np.any(pos_k):
            return

        pdg_k = final_pdg[pos_k]
        p4_k = final_p4[pos_k]
        mask_k = final_mask[pos_k]
        dsig_k = dsigma_1e38[pos_k]
        bdir_k = None if beam_dir is None else beam_dir[pos_k]

        if tgt_a is not None:
            a_k = tgt_a[pos_k]
            n_c12_kept += int(np.sum(a_k == 12))
            n_h1_kept += int(np.sum(a_k == 1))

        inds = ev_minerva.event_inclusive_bin_indicators(
            pdg_k,
            p4_k,
            mask_k,
            observable_names=obs_names,
            weights=dsig_k,
            beam_dir=bdir_k,
            compute_kish_cov=False,
        )
        sig_mask = inds["signal_mask"]
        if tgt_a is not None:
            a_k = tgt_a[pos_k]
            n_h1_cc0pi_stv_signal += int(np.sum(sig_mask & (a_k == 1)))

        n_kept_tot += int(pdg_k.shape[0])
        n_signal_tot += int(inds["n_signal"])
        sigma_in_window_1e38 += float(np.sum(dsig_k))
        dsig2_k = dsig_k * dsig_k
        sigma2_in_window_1e38 += float(np.sum(dsig2_k))

        for on in obs_names:
            ind_on = np.asarray(inds["observables"][on]["indicator"], dtype=np.float64)
            counts_xsec[on] += dsig_k @ ind_on
            w2_xsec_mean[on] += dsig2_k @ ind_on
            gram_xsec[on] += (ind_on.T * dsig2_k[None, :]) @ ind_on

    n_files_tot = len(files)
    if fmt == "nuisflat":
        import awkward as ak

        opts = NuisflatOptions(
            exclude_energy_ranges_GeV=(),
            include_energy_ranges_GeV=(),
            include_pre_fsi=False,
            require_target_match=False,
            piece_entries=max(int(piece_entries), 1),
        )
        override_raw_weight_sum = 0.0
        for fp in files:
            if max_ev is not None and n_kept_tot >= max_ev:
                break
            pieces = file_entry_pieces(fp, opts.piece_entries)
            # Determine exact subset of pieces if max_events is specified so scale stays unbiased
            if max_ev is not None:
                rem = max_ev - n_kept_tot
                sel_pieces: List[Tuple[int, int]] = []
                acc_entries = 0
                for st, sp_idx in pieces:
                    if acc_entries >= rem:
                        break
                    stop_c = min(sp_idx, st + max(rem - acc_entries, 1))
                    sel_pieces.append((st, stop_c))
                    acc_entries += stop_c - st
            else:
                sel_pieces = pieces
                acc_entries = pieces[-1][1] if pieces else 0

            files_read.append(str(fp))
            for st, sp_idx in sel_pieces:
                arrays, extra = read_nuisflat_file(fp, opts, entry_start=st, entry_stop=sp_idx)
                rec = extra["file_record"]
                n_entries_file = max(int(rec["n_entries_file"]), 1)
                fscale = float(rec["fScaleFactor"])
                if sigma_per_nucleon_1e38_override is not None:
                    # Accumulate unscaled weights across ALL pieces/files and rescale once by
                    # sigma_per_nucleon_1e38_override / total_raw_weight_sel so multi-piece reading
                    # never over-scales by len(sel_pieces) * frac_scale.
                    scale_eff = 1.0
                else:
                    if not (math.isfinite(fscale) and fscale > 0.0):
                        raise ValueError(f"Non-positive/non-finite fScaleFactor={fscale} in {fp}")
                    fscale_1e38 = fscale * 1.0e38
                    frac_scale = float(n_entries_file) / float(max(acc_entries, 1))
                    scale_eff = (fscale_1e38 * frac_scale) / float(n_files_tot)

                e_nu = np.asarray(ak.to_numpy(arrays["Ev"]), dtype=np.float64)
                w_row = np.asarray(ak.to_numpy(arrays["wght"]), dtype=np.float64)
                tgt_a = np.asarray(ak.to_numpy(arrays["A"]), dtype=np.int64)
                neu_pdg = np.asarray(ak.to_numpy(arrays["neu"]), dtype=np.int64)
                keep_nu = neu_pdg == NUMU_PDG
                if not np.all(keep_nu):
                    arrays = arrays[keep_nu]
                    e_nu = e_nu[keep_nu]
                    w_row = w_row[keep_nu]
                    tgt_a = tgt_a[keep_nu]
                if len(arrays) == 0:
                    continue
                if sigma_per_nucleon_1e38_override is not None:
                    override_raw_weight_sum += float(np.sum(w_row))
                pdg_p, p4_p, mask_p, bdir_p = _nuisflat_arrays_to_final_state_padded(arrays)
                _accumulate_chunk(pdg_p, p4_p, mask_p, e_nu, w_row * scale_eff, tgt_a, bdir_p)

        if sigma_per_nucleon_1e38_override is not None and override_raw_weight_sum > 0.0:
            s_ov = float(sigma_per_nucleon_1e38_override) / override_raw_weight_sum
            s_ov2 = s_ov * s_ov
            sigma_in_window_1e38 *= s_ov
            sigma2_in_window_1e38 *= s_ov2
            for on in obs_names:
                counts_xsec[on] *= s_ov
                gram_xsec[on] *= s_ov2
                w2_xsec_mean[on] *= s_ov2
    else:
        # Converted v2 H5 shards (from preprocess_gst_shards.py --input-format nuisflat).
        # Deduplicate source NUISFLAT files across train/val/test split shards so weights stay exact!
        shard_meta: List[Tuple[Path, List[str], int, float]] = []
        unique_src_sigma_1e38: Dict[str, float] = {}
        fallback_sigmas_1e38: List[float] = []
        for fp in files:
            with h5py.File(fp, "r") as h:
                avail_splits = [
                    sp for sp in h5_splits if sp in h and isinstance(h[sp], h5py.Group) and "final_pdg" in h[sp]
                ]
                if not avail_splits and "final_pdg" in h:
                    avail_splits = [""]
                if not avail_splits:
                    continue

                if sigma_per_nucleon_1e38_override is None and "source_files" in h:
                    sf = h["source_files"]
                    if "sigma_kept_cm2_per_nucleon" in sf:
                        sk_arr = np.asarray(sf["sigma_kept_cm2_per_nucleon"][:], dtype=np.float64)
                        if "path" in sf:
                            p_arr = [
                                (x.decode("utf-8") if isinstance(x, bytes) else str(x))
                                for x in sf["path"][:]
                            ]
                            for spath, skv in zip(p_arr, sk_arr):
                                if math.isfinite(float(skv)) and float(skv) > 0.0:
                                    unique_src_sigma_1e38.setdefault(spath, float(skv) * 1.0e38)
                        else:
                            for skv in sk_arr:
                                if math.isfinite(float(skv)) and float(skv) > 0.0:
                                    fallback_sigmas_1e38.append(float(skv) * 1.0e38)

                n_rows_s = 0
                w_tot_s = 0.0
                for sp in avail_splits:
                    g = h if sp == "" else h[sp]
                    n_rows_s += int(g["final_pdg"].shape[0])
                    if "metadata" in g and "wght" in g["metadata"]:
                        w_tot_s += float(np.sum(np.asarray(g["metadata"]["wght"][:], dtype=np.float64)))
                    else:
                        w_tot_s += float(g["final_pdg"].shape[0])
                shard_meta.append((fp, avail_splits, n_rows_s, w_tot_s))

        if sigma_per_nucleon_1e38_override is not None:
            mean_sigma_all_1e38 = float(sigma_per_nucleon_1e38_override)
        elif unique_src_sigma_1e38:
            mean_sigma_all_1e38 = float(np.mean(list(unique_src_sigma_1e38.values())))
        elif fallback_sigmas_1e38:
            mean_sigma_all_1e38 = float(np.mean(fallback_sigmas_1e38))
        else:
            raise ValueError(
                f"H5 shards under {source!r} lack valid source_files/sigma_kept_cm2_per_nucleon "
                "and no sigma_per_nucleon_1e38_override was passed."
            )

        total_rows_all = sum(m[2] for m in shard_meta)
        total_w_all = max(sum(m[3] for m in shard_meta), 1e-30)
        target_rows_all = min(total_rows_all, max_ev) if max_ev is not None else total_rows_all
        frac_scale_all = float(total_rows_all) / float(max(target_rows_all, 1))
        scale_eff = (mean_sigma_all_1e38 / total_w_all) * frac_scale_all

        rows_consumed_total = 0
        for fp, avail_splits, _, _ in shard_meta:
            if rows_consumed_total >= target_rows_all:
                break
            files_read.append(str(fp))
            with h5py.File(fp, "r") as h:
                for sp in avail_splits:
                    if rows_consumed_total >= target_rows_all:
                        break
                    g = h if sp == "" else h[sp]
                    n_g = int(g["final_pdg"].shape[0])
                    n_take = min(n_g, target_rows_all - rows_consumed_total)
                    step = max(int(piece_entries), 1)
                    for lo in range(0, n_take, step):
                        hi = min(lo + step, n_take)
                        pdg_c = np.asarray(g["final_pdg"][lo:hi], dtype=np.int64)
                        p4_c = np.asarray(g["final_p4"][lo:hi], dtype=np.float64)
                        mask_c = np.asarray(g["final_mask"][lo:hi], dtype=bool) if "final_mask" in g else (pdg_c != 0)
                        if "initial_p4" in g:
                            ip4 = np.asarray(g["initial_p4"][lo:hi], dtype=np.float64)
                            e_c = ip4[:, 0, 0]
                            bdir_c = ip4[:, 0, 1:4]
                        elif "metadata" in g and "Ev" in g["metadata"]:
                            e_c = np.asarray(g["metadata"]["Ev"][lo:hi], dtype=np.float64)
                            bdir_c = None
                        else:
                            raise KeyError(f"Cannot locate incoming energy in {fp}")
                        if "metadata" in g and "wght" in g["metadata"]:
                            w_c = np.asarray(g["metadata"]["wght"][lo:hi], dtype=np.float64)
                        else:
                            w_c = np.ones(hi - lo, dtype=np.float64)
                        tgt_a_c = None
                        if "initial_pdg" in g:
                            ipdg_c = np.asarray(g["initial_pdg"][lo:hi], dtype=np.int64)
                            nu_ok = ipdg_c[:, 0] == NUMU_PDG
                            if not np.all(nu_ok):
                                pdg_c, p4_c, mask_c, e_c, w_c = (
                                    pdg_c[nu_ok],
                                    p4_c[nu_ok],
                                    mask_c[nu_ok],
                                    e_c[nu_ok],
                                    w_c[nu_ok],
                                )
                                if bdir_c is not None:
                                    bdir_c = bdir_c[nu_ok]
                                ipdg_c = ipdg_c[nu_ok]
                            t_pdg = ipdg_c[:, 1]
                            tgt_a_c = np.where(t_pdg == C12_PDG, 12, np.where(t_pdg == PROTON_PDG, 1, 0))
                        if pdg_c.shape[0] == 0:
                            continue
                        _accumulate_chunk(pdg_c, p4_c, mask_c, e_c, w_c * scale_eff, tgt_a_c, bdir_c)
                    rows_consumed_total += n_take

    merged_audit = _merge_energy_audits(audits, e_lo=e_lo, e_hi=e_hi)
    if n_kept_tot == 0 or sigma_in_window_1e38 <= 0.0:
        raise RuntimeError(
            f"Zero kept MINERvA CH events in [{e_lo}, {e_hi}) GeV for {benchmark_id!r} from {source!r}"
        )

    # Exact target-composition scaling into per-CH-nucleon units (12/13 for pure C12, 1.0 for CH = C12 + H1)
    if tc_mode == "c12":
        detected_comp = "pure_C12"
        comp_scale = 12.0 / 13.0
    elif tc_mode == "ch":
        detected_comp = "CH"
        comp_scale = 1.0
    else:
        if n_c12_kept > 0 and n_h1_kept == 0:
            detected_comp = "pure_C12"
            comp_scale = 12.0 / 13.0
        elif n_h1_kept > 0:
            detected_comp = "CH"
            comp_scale = 1.0
        else:
            detected_comp = "unknown_assumed_CH"
            comp_scale = 1.0

    sigma_in_window_ch_1e38 = sigma_in_window_1e38 * comp_scale
    sigma2_in_window_ch_1e38 = sigma2_in_window_1e38 * (comp_scale * comp_scale)

    obs_results: Dict[str, Dict[str, Any]] = {}
    for on in obs_names:
        obs = ev_minerva.observable(on)
        counts_ch = counts_xsec[on] * comp_scale
        gram_ch = gram_xsec[on] * (comp_scale * comp_scale)
        w2_mean_ch = w2_xsec_mean[on] * (comp_scale * comp_scale)

        y_ood_1e38 = counts_ch / obs.widths
        y_ood_proj = obs.q_proj.T @ y_ood_1e38

        # Exact Kish MC covariance of the pseudo-data histogram (per-unit bin width, per CH nucleon)
        r_inc = counts_ch / sigma_in_window_ch_1e38
        cov_c = (
            gram_ch
            - np.outer(w2_mean_ch, r_inc)
            - np.outer(r_inc, w2_mean_ch)
            + sigma2_in_window_ch_1e38 * np.outer(r_inc, r_inc)
        )
        inv_w = 1.0 / obs.widths
        c_mc_1e38 = (inv_w[:, None] * cov_c) * inv_w[None, :]
        c_mc_1e38 = 0.5 * (c_mc_1e38 + c_mc_1e38.T)
        c_mc_proj = 0.5 * ((obs.q_proj.T @ c_mc_1e38 @ obs.q_proj) + (obs.q_proj.T @ c_mc_1e38 @ obs.q_proj).T)

        sc_vs_real = obs.score_prediction(y_ood_1e38)
        obs_results[on] = {
            "observable": on,
            "n_bins": obs.n_bins,
            "ndof": obs.ndof,
            "edges": obs.edges.copy(),
            "widths": obs.widths.copy(),
            "y_ood_1e38": y_ood_1e38,
            "y_ood_proj": y_ood_proj,
            "err_mc_ood_1e38": np.sqrt(np.maximum(np.diag(c_mc_1e38), 0.0)),
            "c_mc_ood_1e38": c_mc_1e38,
            "c_mc_ood_proj": c_mc_proj,
            "integrated_ood_1e38": float(np.sum(y_ood_1e38 * obs.widths)),
            "vs_published_minerva_chi2": float(sc_vs_real["chi2"]),
            "vs_published_minerva_chi2_per_ndof": float(sc_vs_real["chi2_per_ndof"]),
        }

    spec_meta = OOD_BENCHMARK_SPECS.get(benchmark_id, {})
    return {
        "benchmark_id": benchmark_id,
        "display_name": str(spec_meta.get("display_name", benchmark_id)),
        "channel": "nu14_C12",
        "target": "CH",
        "target_composition_detected": detected_comp,
        "per_nucleon_target_scale_applied": float(comp_scale),
        "input_format": fmt,
        "files_read": files_read,
        "energy_audit": merged_audit.to_dict(),
        "n_events_kept": int(n_kept_tot),
        "n_signal": int(n_signal_tot),
        "signal_fraction": float(n_signal_tot) / float(max(n_kept_tot, 1)),
        "n_c12_kept": int(n_c12_kept),
        "n_h1_kept": int(n_h1_kept),
        "n_h1_cc0pi_stv_signal": int(n_h1_cc0pi_stv_signal),
        "h1_charge_conservation_null_ok": bool(n_h1_cc0pi_stv_signal == 0),
        "n_high_e_ge9_signal_excluded_audit": int(n_high_e_ge9_signal),
        "sigma_tot_in_window_per_nucleon_1e38": float(sigma_in_window_ch_1e38),
        "mc_ess": float((sigma_in_window_ch_1e38 * sigma_in_window_ch_1e38) / max(sigma2_in_window_ch_1e38, 1e-300)),
        "observables": obs_results,
    }


# ---------------------------------------------------------------------------
# 4. Covariance Stat/Syst Decomposition & Exposure-Invariant Track 3 OOD Gate
# ---------------------------------------------------------------------------
def decompose_stat_syst_spd(
    c_tot: np.ndarray,
    err_stat: Optional[np.ndarray] = None,
    *,
    default_stat_var_frac: float = 0.30,
    min_frac: float = 0.05,
    max_frac: float = 0.90,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build exact strictly-SPD ``(c_stat, c_syst)`` with ``c_stat + c_syst == c_tot`` (< 1e-13).

    When marginal statistical uncertainties ``err_stat`` are provided (e.g. MINERvA PRD 101
    ``h_stat`` alongside unfolded ``Cov_Total``), performs exact simultaneous diagonalization in
    the equilibrated ``C_tot^{-1/2}`` metric and clips statistical variance eigenvalues into
    ``[min_frac, max_frac]`` so BOTH ``c_stat`` and ``c_syst`` stay strictly SPD across arbitrary
    exposure scaling ``C_stat / gamma + C_syst``.
    """
    ct = 0.5 * (np.asarray(c_tot, dtype=np.float64) + np.asarray(c_tot, dtype=np.float64).T)
    d = int(ct.shape[0])
    if ct.ndim != 2 or ct.shape != (d, d) or d == 0:
        raise ValueError(f"c_tot must be non-empty square 2-D, got {ct.shape}")

    if err_stat is None:
        f0 = float(np.clip(default_stat_var_frac, min_frac, max_frac))
        c_stat = 0.5 * ((f0 * ct) + (f0 * ct).T)
        c_syst = 0.5 * (((1.0 - f0) * ct) + ((1.0 - f0) * ct).T)
        return c_stat, c_syst

    es = np.asarray(err_stat, dtype=np.float64).reshape(-1)
    if es.shape != (d,):
        raise ValueError(f"err_stat shape {es.shape} != ({d},)")
    d_stat = np.diag(np.maximum(es, 0.0) ** 2)

    # Equilibrated whitening: ct = S @ S.T where S = diag(sd) @ L_corr
    _, _, wm_ct, _ = _build_equilibrated_whitener(ct)
    sd = np.sqrt(np.maximum(np.diag(ct), 1e-300))
    corr = ct / np.outer(sd, sd)
    corr = 0.5 * (corr + corr.T)
    ev_c, u_c = np.linalg.eigh(corr)
    ev_c = np.maximum(ev_c, 1e-15 * max(float(ev_c[-1]), 1e-30))
    s_fac = (sd[:, None] * u_c) * np.sqrt(ev_c)[None, :]

    m_w = wm_ct(d_stat)
    m_w = 0.5 * (m_w + m_w.T)
    ev_m, v_m = np.linalg.eigh(m_w)
    ev_clip = np.clip(ev_m, float(min_frac), float(max_frac))

    sv = s_fac @ v_m
    c_stat = (sv * ev_clip[None, :]) @ sv.T
    c_stat = 0.5 * (c_stat + c_stat.T)
    c_syst = 0.5 * ((ct - c_stat) + (ct - c_stat).T)
    return c_stat, c_syst


def build_2609_ood_gate_geometry(
    z_tr: Mapping[str, Any],
    op_2609: MicroBooNE260940237Operator,
    p_cent_183: np.ndarray,
    *,
    n_ref: float = 10000.0,
    p_cent_is_folded: bool = False,
) -> Dict[str, Any]:
    """Construct frozen-reference ``(c_ref, block_ops, c_stat_1x, c_syst, j_nuis)`` for MicroBooNE 2609 rate+shape."""
    c_stat_1x = 0.5 * (np.asarray(z_tr["c_stat_rs"], dtype=np.float64) + np.asarray(z_tr["c_stat_rs"], dtype=np.float64).T)
    c_syst = 0.5 * (np.asarray(z_tr["c_syst_rs"], dtype=np.float64) + np.asarray(z_tr["c_syst_rs"], dtype=np.float64).T)
    j_nuis = np.asarray(z_tr["woodbury_raw_j_det"], dtype=np.float64) if "woodbury_raw_j_det" in z_tr else None

    sub_idx = np.asarray(z_tr["bin_indices"], dtype=np.int64)
    p_sub = np.asarray(p_cent_183, dtype=np.float64)[sub_idx]
    fold_cent = p_sub if p_cent_is_folded else (np.asarray(z_tr["ac_sub"], dtype=np.float64) @ p_sub)
    m_sub = int(fold_cent.size)
    t_map = np.asarray(z_tr["t_map"], dtype=np.float64)
    lift_to_fold = np.asarray(z_tr["u_sub"], dtype=np.float64) @ np.asarray(z_tr["vr_sub"], dtype=np.float64)
    g2loc = {int(g): loc for loc, g in enumerate(sub_idx)}
    tr_blocks = [int(b) for b in z_tr["blocks"]]

    c_ref_fold = np.zeros((m_sub, m_sub), dtype=np.float64)
    block_ops: List[Tuple[str, np.ndarray, np.ndarray, int]] = []
    for b in tr_blocks:
        loc_pos = np.array(
            [g2loc[int(e["global_bin"])] for e in op_2609.bins if int(e["block"]) == b and int(e["global_bin"]) in g2loc],
            dtype=np.int64,
        )
        if loc_pos.size == 0:
            continue
        s_b = np.maximum(fold_cent[loc_pos], 0.0)
        sum_b = float(np.sum(s_b))
        p_b = np.maximum(s_b / max(sum_b, 1e-30), 1e-6)
        p_b = p_b / float(np.sum(p_b))
        sum_ref = max(sum_b, 1e-6)
        c_ref_diag = np.maximum(p_b, 1e-6) * ((sum_ref * sum_ref) / float(n_ref))
        c_ref_fold[loc_pos, loc_pos] = c_ref_diag
        if loc_pos.size < 2:
            continue
        j_b = lift_to_fold[loc_pos, :]
        w_phys_m = np.diag(1.0 / c_ref_diag)
        block_ops.append((f"B{b}", j_b, w_phys_m, 0))

    zero_d = np.diag(c_ref_fold) <= 0.0
    if np.any(zero_d):
        c_ref_fold[zero_d, zero_d] = 1e-8 / float(n_ref)
    c_ref = t_map @ c_ref_fold @ t_map.T
    c_ref = 0.5 * (c_ref + c_ref.T)
    return {
        "c_stat_1x": c_stat_1x,
        "c_syst": c_syst,
        "j_nuis": j_nuis,
        "c_ref": c_ref,
        "block_ops": block_ops,
        "n_ref": float(n_ref),
    }


def build_minerva_ood_gate_geometry(
    observables: Sequence[ExternalObservableData],
    *,
    n_ref: float = 10000.0,
) -> Dict[str, Any]:
    """Construct frozen-reference multi-block OOD gate geometry for MINERvA LE CH observables."""
    if not observables:
        raise ValueError("observables must be non-empty")
    c_stat_blocks: List[np.ndarray] = []
    c_syst_blocks: List[np.ndarray] = []
    c_ref_blocks: List[np.ndarray] = []
    block_slices: List[Tuple[str, int, int, np.ndarray]] = []
    off = 0

    for obs in observables:
        err_stat_q = None
        if obs.err_stat_1e38 is not None and obs.n_null_dropped == 0:
            err_stat_q = obs.err_stat_1e38
        elif obs.err_stat_1e38 is not None:
            # Propagate diagonal stat variance into Q_proj
            c_st_phys = np.diag(obs.err_stat_1e38 ** 2)
            c_st_q = obs.q_proj.T @ c_st_phys @ obs.q_proj
            err_stat_q = np.sqrt(np.maximum(np.diag(c_st_q), 0.0))

        cs_b, cy_b = decompose_stat_syst_spd(obs.c_proj, err_stat=err_stat_q)
        w_phys_b = obs.build_wphys_matrix(n_ref=float(n_ref))
        ev_w, u_w = np.linalg.eigh(w_phys_b)
        ev_w = np.maximum(ev_w, 1e-12 * max(float(ev_w[-1]), 1e-30))
        c_ref_b = (u_w / ev_w[None, :]) @ u_w.T
        c_ref_b = 0.5 * (c_ref_b + c_ref_b.T)

        d_b = int(obs.ndof)
        c_stat_blocks.append(cs_b)
        c_syst_blocks.append(cy_b)
        c_ref_blocks.append(c_ref_b)
        block_slices.append((obs.name, off, off + d_b, w_phys_b))
        off += d_b

    c_stat_1x = np.zeros((off, off), dtype=np.float64)
    c_syst = np.zeros((off, off), dtype=np.float64)
    c_ref = np.zeros((off, off), dtype=np.float64)
    block_ops: List[Tuple[str, np.ndarray, np.ndarray, int]] = []
    for (name, lo, hi, w_phys_b), cs_b, cy_b, cr_b in zip(block_slices, c_stat_blocks, c_syst_blocks, c_ref_blocks):
        c_stat_1x[lo:hi, lo:hi] = cs_b
        c_syst[lo:hi, lo:hi] = cy_b
        c_ref[lo:hi, lo:hi] = cr_b
        j_b = np.zeros((hi - lo, off), dtype=np.float64)
        j_b[:, lo:hi] = np.eye(hi - lo, dtype=np.float64)
        block_ops.append((name, j_b, w_phys_b, hi - lo))

    return {
        "c_stat_1x": c_stat_1x,
        "c_syst": c_syst,
        "j_nuis": None,
        "c_ref": c_ref,
        "block_ops": block_ops,
        "n_ref": float(n_ref),
    }


def evaluate_exposure_invariant_ood_gate_sweep(
    r_ood_raw: np.ndarray,
    c_stat_1x: np.ndarray,
    c_syst: Optional[np.ndarray],
    c_ref: np.ndarray,
    block_ops: Sequence[Tuple[Any, np.ndarray, np.ndarray, int]],
    *,
    j_nuis: Optional[np.ndarray] = None,
    j_f: Optional[np.ndarray] = None,
    a_t2: Optional[np.ndarray] = None,
    a_t2_for_exposure: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    exposure_scales: Sequence[float] = DEFAULT_EXPOSURE_SCALES,
    n_trials: int = 100,
    n_boot: int = 256,
    top_k: int = DEFAULT_T1XT2_V25_TOP_K,
    gate_quantile: float = DEFAULT_T1XT2_V25_GATE_QUANTILE,
    delta0_floor: float = 0.25,
    seed: int = 20261204,
) -> Dict[str, Any]:
    """Sweep Track 3's exposure-invariant OOD gate across ``0.1x..100x`` for true OOD vs matched null.

    Verifies:
      - ``P_prof`` is strictly invariant across all exposures (``max_p_prof_drift_vs_1x < 1e-12``).
      - Noiseless OOD ``d_phys`` and ``delta_eff`` computed via ``run_exposure_invariant_v25_ood_gate``.
      - Frequentist OOD firing rate (``delta_eff > 0``) vs matched null FAR (``<= 4%``) over
        ``n_trials`` Monte Carlo pseudo-experiments at each exposure scale.
    """
    r_raw = np.asarray(r_ood_raw, dtype=np.float64).reshape(-1)
    d = int(r_raw.size)
    cs_1x = 0.5 * (np.asarray(c_stat_1x, dtype=np.float64) + np.asarray(c_stat_1x, dtype=np.float64).T)
    if c_syst is not None:
        cy = 0.5 * (np.asarray(c_syst, dtype=np.float64) + np.asarray(c_syst, dtype=np.float64).T)
    elif j_nuis is not None:
        jn = np.asarray(j_nuis, dtype=np.float64)
        cy = 0.5 * ((jn @ jn.T) + (jn @ jn.T).T)
    else:
        cy = np.zeros((d, d), dtype=np.float64)

    cr = 0.5 * (np.asarray(c_ref, dtype=np.float64) + np.asarray(c_ref, dtype=np.float64).T)
    scales = [float(s) for s in exposure_scales]
    if any(s <= 0.0 or not math.isfinite(s) for s in scales):
        raise ValueError(f"exposure_scales must all be positive finite floats, got {scales}")

    per_exposure: Dict[str, Any] = {}
    p_prof_map: Dict[float, np.ndarray] = {}

    for idx_s, gamma in enumerate(scales):
        c_tot_g = 0.5 * ((cs_1x / gamma + cy) + (cs_1x / gamma + cy).T)
        if a_t2_for_exposure is not None and j_f is not None:
            a_t2_g = np.asarray(a_t2_for_exposure(c_tot_g), dtype=np.float64)
            p_res_g = np.eye(d, dtype=np.float64) - np.asarray(j_f, dtype=np.float64) @ a_t2_g
        elif j_f is not None and a_t2 is not None:
            a_t2_g = np.asarray(a_t2, dtype=np.float64)
            p_res_g = np.eye(d, dtype=np.float64) - np.asarray(j_f, dtype=np.float64) @ a_t2_g
        else:
            a_t2_g = None
            p_res_g = np.eye(d, dtype=np.float64)

        r_expected_g = p_res_g @ r_raw
        noiseless = run_exposure_invariant_v25_ood_gate(
            r_expected_g,
            c_tot_g,
            cr,
            block_ops,
            j_nuis=j_nuis,
            c_syst=(None if j_nuis is not None else cy),
            j_f=j_f,
            a_t2=a_t2_g,
            n_boot=int(n_boot),
            top_k=int(top_k),
            gate_quantile=float(gate_quantile),
            delta0=None,
            delta0_floor=float(delta0_floor),
            seed=int(seed) + 101 * idx_s,
            return_projector=True,
        )
        p_prof = np.asarray(noiseless["p_prof"], dtype=np.float64)
        p_prof_map[gamma] = p_prof

        # Precompute exact per-block matrices at exposure gamma for fast, exact frequentist trials
        w_ex = np.linalg.inv(c_tot_g)
        w_ex = 0.5 * (w_ex + w_ex.T)
        ev_c, vc = np.linalg.eigh(c_tot_g)
        chol_c = vc * np.sqrt(np.maximum(ev_c, 0.0))[None, :]

        res_blocks: List[Tuple[np.ndarray, np.ndarray, np.ndarray, int, int]] = []
        for _, j_b_in, w_phys_in, d_m_in in block_ops:
            j_b = np.asarray(j_b_in, dtype=np.float64)
            w_p = np.asarray(w_phys_in, dtype=np.float64)
            c_eb = 0.5 * ((j_b @ c_tot_g @ j_b.T) + (j_b @ c_tot_g @ j_b.T).T)
            ev_e, u_e = np.linalg.eigh(c_eb)
            ke = ev_e > 1e-10 * max(float(ev_e[-1]), 1e-30)
            m_e = 0.5 * (((u_e[:, ke] / ev_e[ke][None, :]) @ u_e[:, ke].T) + ((u_e[:, ke] / ev_e[ke][None, :]) @ u_e[:, ke].T).T)
            d_e = int(np.sum(ke))
            d_m = int(d_m_in) if int(d_m_in) > 0 else max(d_e, 1)
            res_blocks.append((j_b, m_e, w_p, d_m, d_e))

        rng = np.random.default_rng(int(seed) + 10007 * (idx_s + 1))
        nt = max(int(n_trials), 1)
        nb = max(int(n_boot) * 4, 1024)
        n_blk = len(res_blocks)
        k_top = min(int(top_k), n_blk)

        # Draw common high-stat parametric null bootstrap bank (exact match to run_exposure_invariant_v25_ood_gate)
        r_boot = p_res_g @ (chol_c @ rng.standard_normal((d, nb)))
        r_boot_prof = p_prof @ r_boot
        boot_qg = np.einsum("ib,ij,jb->b", r_boot, w_ex, r_boot) / float(d)
        boot_qb = np.empty((nb, n_blk), dtype=np.float64)
        boot_eb = np.empty((nb, n_blk), dtype=np.float64)
        for bi, (j_b, m_e, w_p, d_m, d_e) in enumerate(res_blocks):
            rm_b = j_b @ r_boot
            rm_bp = j_b @ r_boot_prof
            boot_qb[:, bi] = np.einsum("ib,ij,jb->b", rm_b, m_e, rm_b) / float(max(d_e, 1))
            boot_eb[:, bi] = np.einsum("ib,ij,jb->b", rm_bp, w_p, rm_bp) / float(max(d_m, 1))

        exc_b = np.maximum(boot_eb - np.mean(boot_eb, axis=0, keepdims=True), 0.0)
        sb = np.sort(exc_b, axis=1)[:, ::-1]
        d2_b = np.maximum(float(DEFAULT_T1XT2_V25_SINGLE_BLOCK_WEIGHT) * sb[:, 0], np.mean(sb[:, :k_top], axis=1))
        d0_g = max(float(np.quantile(np.sqrt(np.maximum(d2_b, 0.0)), 0.95)), float(delta0_floor))

        def _eval_batch_trials(mean_shift: np.ndarray) -> Dict[str, Any]:
            eps = chol_c @ rng.standard_normal((d, nt))
            r_mat = mean_shift[:, None] + (p_res_g @ eps)
            rp_mat = p_prof @ r_mat
            qg_arr = np.einsum("it,ij,jt->t", r_mat, w_ex, r_mat) / float(d)
            qb_mat = np.empty((nt, n_blk), dtype=np.float64)
            eb_mat = np.empty((nt, n_blk), dtype=np.float64)
            for bi, (j_b, m_e, w_p, d_m, d_e) in enumerate(res_blocks):
                rm = j_b @ r_mat
                rmp = j_b @ rp_mat
                qb_mat[:, bi] = np.einsum("it,ij,jt->t", rm, m_e, rm) / float(max(d_e, 1))
                eb_mat[:, bi] = np.einsum("it,ij,jt->t", rmp, w_p, rmp) / float(max(d_m, 1))

            stat_hits = 0
            phys_hits = 0
            deff_vals = np.empty(nt, dtype=np.float64)
            dphys_vals = np.empty(nt, dtype=np.float64)
            for t in range(nt):
                g_t = evaluate_v25_ood_gate(
                    float(qg_arr[t]),
                    qb_mat[t],
                    eb_mat[t],
                    boot_qg,
                    boot_qb,
                    boot_eb,
                    gate_quantile=float(gate_quantile),
                    top_k=int(top_k),
                    delta0=d0_g,
                )
                stat_hits += int(g_t.is_stat_ood)
                phys_hits += int(g_t.delta_eff > 0.0)
                deff_vals[t] = float(g_t.delta_eff)
                dphys_vals[t] = float(g_t.d_phys_top_k)
            return {
                "n_trials": nt,
                "stat_fire_rate": float(stat_hits) / float(nt),
                "delta_eff_gt0_rate": float(phys_hits) / float(nt),
                "mean_delta_eff": float(np.mean(deff_vals)),
                "median_delta_eff": float(np.median(deff_vals)),
                "p10_delta_eff": float(np.quantile(deff_vals, 0.10)),
                "p90_delta_eff": float(np.quantile(deff_vals, 0.90)),
                "mean_d_phys": float(np.mean(dphys_vals)),
            }

        ood_mc = _eval_batch_trials(r_expected_g)
        null_mc = _eval_batch_trials(np.zeros(d, dtype=np.float64))

        per_exposure[f"{gamma:g}x"] = {
            "exposure_scale": float(gamma),
            "projector_mode": str(noiseless["projector_mode"]),
            "projector_rank_c_ref": int(noiseless["projector_rank_c_ref"]),
            "projector_n_nuis": int(noiseless["projector_n_nuis"]),
            "noiseless_d_phys": float(noiseless["d_phys"]),
            "noiseless_delta0": float(noiseless["delta0"]),
            "noiseless_delta_eff": float(noiseless["delta_eff"]),
            "noiseless_stat_gate_triggered": bool(noiseless["stat_gate_triggered"]),
            "noiseless_chi2": float(noiseless["train_chi2_exact"]),
            "noiseless_ndof": int(noiseless["train_ndof"]),
            "mc_delta0": float(d0_g),
            "ood_trials": ood_mc,
            "null_trials": null_mc,
        }

    # Verify exact < 1e-12 P_prof invariance relative to 1.0x (or first scale if 1.0x absent)
    ref_scale = 1.0 if 1.0 in p_prof_map else scales[0]
    p_ref = p_prof_map[ref_scale]
    p_ref_norm = max(float(np.linalg.norm(p_ref)), 1e-30)
    drifts: Dict[str, float] = {}
    for gamma, pm in p_prof_map.items():
        dr = float(np.linalg.norm(pm - p_ref) / p_ref_norm)
        drifts[f"{gamma:g}x"] = dr
        per_exposure[f"{gamma:g}x"]["p_prof_drift_vs_ref"] = dr

    max_drift = max(drifts.values()) if drifts else 0.0
    max_null_far = max(float(v["null_trials"]["delta_eff_gt0_rate"]) for v in per_exposure.values())
    ge1_ood_rates = [
        float(v["ood_trials"]["delta_eff_gt0_rate"])
        for v in per_exposure.values()
        if float(v["exposure_scale"]) >= 1.0 - 1e-12
    ]
    return {
        "reference_exposure_scale": float(ref_scale),
        "exposure_scales": scales,
        "max_p_prof_drift_vs_ref": float(max_drift),
        "p_prof_strictly_invariant": bool(max_drift < 1e-12),
        "max_null_far_phys": float(max_null_far),
        "min_ood_firing_rate_ge_1x": float(min(ge1_ood_rates)) if ge1_ood_rates else 0.0,
        "per_exposure": per_exposure,
    }


# ---------------------------------------------------------------------------
# 5. Frequentist 68%/90% T1 x T2 (Mode A & Mode B, rank_aware_neff) Evaluator
# ---------------------------------------------------------------------------
def _maha_coverage_flags(chi2_val: float, ndof: int) -> Tuple[float, float, float, float]:
    """Return ``(in_68, in_90, thresh_68, thresh_90)`` for exact d-DOF chi2 distribution."""
    df = max(int(ndof), 1)
    t68 = float(chi2_dist.ppf(0.6826894921370859, df=df))
    t90 = float(chi2_dist.ppf(0.90, df=df))
    c = float(chi2_val)
    return float(c <= t68), float(c <= t90), t68, t90


def _score_mode_metrics(
    residual: np.ndarray,
    c_exp: np.ndarray,
    c_add: Optional[np.ndarray],
    *,
    c_pred_override: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute exact equilibrated chi2/DoF, whitened NLL, canonical/marginal 68/90%, and d-D Mahalanobis flags."""
    r = np.asarray(residual, dtype=np.float64).reshape(-1)
    d = int(r.size)
    if c_pred_override is not None:
        cp = 0.5 * (np.asarray(c_pred_override, dtype=np.float64) + np.asarray(c_pred_override, dtype=np.float64).T)
        sc = whitened_quad_nll_and_coverage(r, cp, None)
    else:
        sc = whitened_quad_nll_and_coverage(r, c_exp, c_add)
    m68, m90, t68, t90 = _maha_coverage_flags(sc["chi2"], d)
    return {
        "ndof": d,
        "chi2": float(sc["chi2"]),
        "chi2_per_ndof": float(sc["chi2_per_ndof"]),
        "logdet": float(sc["logdet"]),
        "nll": float(sc["nll"]),
        "cov68_canon": float(sc["cov68_canon"]),
        "cov90_canon": float(sc["cov90_canon"]),
        "cov68_marginal": float(sc["cov68_marginal"]),
        "cov90_marginal": float(sc["cov90_marginal"]),
        "maha_in_68": float(m68),
        "maha_in_90": float(m90),
        "maha_thresh_68": t68,
        "maha_thresh_90": t90,
        "z_canon": sc["z_canon"],
        "z_marginal": sc["z_marginal"],
    }


def _strip_z_arrays(m: Mapping[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in m.items() if k not in ("z_canon", "z_marginal")}


def evaluate_ood_t1xt2_scorecard_and_coverage(
    *,
    y_ood_tgt: np.ndarray,
    y_cent_tgt: np.ndarray,
    y_worlds_tgt: np.ndarray,
    j_tgt: np.ndarray,
    c_exp_tgt: np.ndarray,
    c_bank_tgt: np.ndarray,
    w_prior: np.ndarray,
    cov_alpha_t2: np.ndarray,
    a_t2: np.ndarray,
    y_worlds_tr: np.ndarray,
    y_cent_tr: np.ndarray,
    c_exp_tr: np.ndarray,
    j_tr: np.ndarray,
    # Optional OOD train truth + shared-beamline flux coupling (Mode B)
    y_ood_tr: Optional[np.ndarray] = None,
    r_data_tr_fixed: Optional[np.ndarray] = None,
    c_mc_ood_tgt: Optional[np.ndarray] = None,
    j_flux_tgt: Optional[np.ndarray] = None,
    j_flux_tr: Optional[np.ndarray] = None,
    nu_op_flux_tr: Optional[np.ndarray] = None,
    rho_beam: float = 0.0,
    # V2.5 T1 shrinkage & Term 2 parameters
    delta_eff: float = 0.0,
    beta2: float = 0.50,
    n_eff: Optional[float] = None,
    # Optional frequentist MC coverage parameters
    n_cov_trials: int = 200,
    adaptive_linear_t2: bool = False,
    seed: int = 20261204,
) -> Dict[str, Any]:
    """Evaluate an unseen OOD generator truth against a model + T1xT2 (Mode A & Mode B, ``rank_aware_neff``).

    Evaluates all 5 uncertainty prescriptions side-by-side:
      - ``exp_only``
      - ``t2_only``
      - ``t1xt2_raw`` (``eta1=0, tau0=0``)
      - ``t1xt2_fixed`` (``LW(0.10, 0.10)``)
      - ``t1xt2_rank_aware_neff`` (Track 3 promoted zero-hyperparameter default)

    For BOTH Mode A (Standalone) and Mode B (Beamline-Calibrated) via
    ``compute_same_beamline_transfer_cov``, computes:
      1. Deterministic truth vs model ``chi2/DoF``, whitened Gaussian ``NLL``, canonical &
         marginal ``68%/90%`` pull coverage, d-D Mahalanobis containment, and noise-free
         model-band-only truth coverage (against ``Sigma_model = C_T2 + C_T1 + C_bank + C_mc_ood``).
      2. Frequentist Monte Carlo ``68%/90%`` coverage across ``n_cov_trials`` noisy experimental
         pseudo-data realizations (with correlated shared-beamline flux noise when ``rho_beam > 0``
         and optional per-trial linear-T2 adaptation when ``adaptive_linear_t2=True`` and
         ``y_ood_tr`` is supplied).
    """
    y_ood_t = np.asarray(y_ood_tgt, dtype=np.float64).reshape(-1)
    y_cent_t = np.asarray(y_cent_tgt, dtype=np.float64).reshape(-1)
    d_tgt = int(y_ood_t.size)
    if y_cent_t.shape != (d_tgt,):
        raise ValueError(f"y_cent_tgt shape {y_cent_t.shape} != ({d_tgt},)")

    y_w_t = np.asarray(y_worlds_tgt, dtype=np.float64)
    y_w_tr = np.asarray(y_worlds_tr, dtype=np.float64)
    y_c_tr = np.asarray(y_cent_tr, dtype=np.float64).reshape(-1)
    d_tr = int(y_c_tr.size)
    n_w = int(y_w_t.shape[0])
    if y_w_t.shape != (n_w, d_tgt) or y_w_tr.shape != (n_w, d_tr):
        raise ValueError(f"Incompatible world shapes: tgt={y_w_t.shape}, tr={y_w_tr.shape}")

    j_t = np.asarray(j_tgt, dtype=np.float64)
    j_tr_a = np.asarray(j_tr, dtype=np.float64)
    a_t2_a = np.asarray(a_t2, dtype=np.float64)
    cov_a = 0.5 * (np.asarray(cov_alpha_t2, dtype=np.float64) + np.asarray(cov_alpha_t2, dtype=np.float64).T)
    ce_t = 0.5 * (np.asarray(c_exp_tgt, dtype=np.float64) + np.asarray(c_exp_tgt, dtype=np.float64).T)
    ce_tr = 0.5 * (np.asarray(c_exp_tr, dtype=np.float64) + np.asarray(c_exp_tr, dtype=np.float64).T)
    cb_t = 0.5 * (np.asarray(c_bank_tgt, dtype=np.float64) + np.asarray(c_bank_tgt, dtype=np.float64).T)
    c_mc_ood = (
        np.zeros((d_tgt, d_tgt), dtype=np.float64)
        if c_mc_ood_tgt is None
        else 0.5 * (np.asarray(c_mc_ood_tgt, dtype=np.float64) + np.asarray(c_mc_ood_tgt, dtype=np.float64).T)
    )

    wv = np.asarray(w_prior, dtype=np.float64).reshape(-1)
    if wv.size != n_w:
        raise ValueError(f"w_prior length {wv.size} != n_worlds {n_w}")
    act = wv > 1e-12
    if not np.any(act):
        raise ValueError("w_prior has no active positive weights")
    w_act = wv[act] / float(np.sum(wv[act]))
    n_eff_use = float(1.0 / max(float(np.sum(w_act * w_act)), 1e-30)) if n_eff is None else float(n_eff)

    # Linear T2 transfer operator L_T2 = J_tgt @ A_T2
    l_t2 = j_t @ a_t2_a
    l_t2_self = j_tr_a @ a_t2_a
    cov_t2 = 0.5 * ((j_t @ cov_a @ j_t.T) + (j_t @ cov_a @ j_t.T).T)

    # Base-world T1 residuals after linear T2 transfer
    e_w = (y_w_t - y_cent_t[None, :]) - ((y_w_tr - y_c_tr[None, :]) @ l_t2.T)

    # Beamline flux coupling arrays
    rho_val = float(rho_beam)
    if j_flux_tgt is not None and j_flux_tr is not None and nu_op_flux_tr is not None and abs(rho_val) > 0.0:
        jf_t = np.asarray(j_flux_tgt, dtype=np.float64)
        jf_tr = np.asarray(j_flux_tr, dtype=np.float64)
        nu_op = np.asarray(nu_op_flux_tr, dtype=np.float64)
    else:
        jf_t = np.zeros((d_tgt, 1), dtype=np.float64)
        jf_tr = np.zeros((d_tr, 1), dtype=np.float64)
        nu_op = np.zeros((1, d_tr), dtype=np.float64)
        rho_val = 0.0

    # Determine deterministic target & train residuals (exact post-T2 consistency for Mode B!)
    r_tr_det = (
        (np.asarray(y_ood_tr, dtype=np.float64).reshape(d_tr) - y_c_tr)
        if y_ood_tr is not None
        else (
            np.asarray(r_data_tr_fixed, dtype=np.float64).reshape(d_tr)
            if r_data_tr_fixed is not None
            else np.zeros(d_tr, dtype=np.float64)
        )
    )
    if adaptive_linear_t2 and y_ood_tr is not None:
        y_pred_det = y_cent_t + l_t2 @ r_tr_det
        r_tr_post_det = (np.eye(d_tr, dtype=np.float64) - l_t2_self) @ r_tr_det
    else:
        y_pred_det = y_cent_t.copy()
        r_tr_post_det = r_tr_det.copy()
    r_tgt_det = y_ood_t - y_pred_det

    # Capture any orthogonal T2 covariance excess (e.g. LoRA excess block when A_T2 is zero on extra modes)
    cov_t2_from_l = 0.5 * ((l_t2 @ ce_tr @ l_t2.T) + (l_t2 @ ce_tr @ l_t2.T).T)
    diff_t2_ex = 0.5 * ((cov_t2 - cov_t2_from_l) + (cov_t2 - cov_t2_from_l).T)
    ev_t2x, u_t2x = np.linalg.eigh(diff_t2_ex)
    keep_t2x = ev_t2x > 1e-12 * max(float(np.max(np.abs(ev_t2x))), 1e-30)
    if np.any(keep_t2x):
        cov_t2_excess = (u_t2x[:, keep_t2x] * ev_t2x[keep_t2x][None, :]) @ u_t2x[:, keep_t2x].T
        cov_t2_excess = 0.5 * (cov_t2_excess + cov_t2_excess.T)
        chol_t2_ex = u_t2x[:, keep_t2x] * np.sqrt(ev_t2x[keep_t2x])[None, :]
    else:
        cov_t2_excess = np.zeros((d_tgt, d_tgt), dtype=np.float64)
        chol_t2_ex = None

    # Build V2.5 T1 covariances for raw, fixed LW(0.10, 0.10), and promoted rank_aware_neff
    t1_variants: Dict[str, Dict[str, Any]] = {}
    for vkey, smode, e1, t0 in (
        ("t1xt2_raw", "raw", 0.0, 0.0),
        ("t1xt2_fixed", "fixed", DEFAULT_T1_FIXED_ETA1, DEFAULT_T1_FIXED_TAU0),
        ("t1xt2_rank_aware_neff", DEFAULT_T1_SHRINKAGE_MODE, None, None),
    ):
        t1_res = compute_invariant_v25_t1_cov(
            e_w[act],
            y_w_t[act],
            w_act,
            ce_t,
            np.zeros_like(cb_t),
            delta_eff=float(delta_eff),
            beta2=float(beta2),
            eta1=e1,
            tau0=t0,
            include_bias=True,
            shrinkage_mode=smode,
            n_eff=n_eff_use,
        )
        cov_t1_pure = 0.5 * (
            (t1_res["cov_t1_v25"] + t1_res["cov_t1_term2"])
            + (t1_res["cov_t1_v25"] + t1_res["cov_t1_term2"]).T
        )
        t1_variants[vkey] = {
            "t1_res": t1_res,
            "cov_t1_pure": cov_t1_pure,
            "cov_t1_with_bank": 0.5 * ((cov_t1_pure + cb_t) + (cov_t1_pure + cb_t).T),
        }

    # Exact Mode A & Mode B transfer covariance for each uncertainty variant
    c_bank_eff = 0.5 * ((cb_t + c_mc_ood) + (cb_t + c_mc_ood).T)
    c_bank_for_transfer = 0.5 * ((c_bank_eff + cov_t2_excess) + (c_bank_eff + cov_t2_excess).T)
    det_metrics: Dict[str, Any] = {}
    cov_pred_mode_a: Dict[str, np.ndarray] = {}
    cov_pred_mode_b: Dict[str, np.ndarray] = {}
    cov_model_only_a: Dict[str, np.ndarray] = {}
    cov_model_only_b: Dict[str, np.ndarray] = {}
    beam_shift_det = np.zeros(d_tgt, dtype=np.float64)

    # 1. exp_only
    m_exp = _score_mode_metrics(r_tgt_det, ce_t, c_mc_ood if c_mc_ood_tgt is not None else None)
    det_metrics["exp_only"] = {
        "mode_a": _strip_z_arrays(m_exp),
        "mode_b": _strip_z_arrays(m_exp),
    }
    cov_pred_mode_a["exp_only"] = 0.5 * ((ce_t + c_mc_ood) + (ce_t + c_mc_ood).T)
    cov_pred_mode_b["exp_only"] = cov_pred_mode_a["exp_only"]

    # 2. t2_only
    tr_t2 = compute_same_beamline_transfer_cov(
        r_tgt_det,
        ce_t,
        jf_t,
        ce_tr,
        jf_tr,
        l_t2,
        nu_op,
        r_tr_post_det,
        np.zeros_like(ce_t),
        c_bank_target=c_bank_for_transfer,
        rho_beam=rho_val,
        l_t2_train_self=l_t2_self,
    )
    beam_shift_det = np.asarray(tr_t2["delta_y_beam_mode_b"], dtype=np.float64)
    c_a_t2 = np.asarray(tr_t2["mode_a_standalone"]["cov_pred"], dtype=np.float64)
    c_b_t2 = np.asarray(tr_t2["mode_b_beamline_calibrated"]["cov_pred"], dtype=np.float64)
    r_b_det = r_tgt_det - beam_shift_det
    m_t2_a = _score_mode_metrics(r_tgt_det, ce_t, None, c_pred_override=c_a_t2)
    m_t2_b = _score_mode_metrics(r_b_det, ce_t, None, c_pred_override=c_b_t2)
    m_beam = (rho_val * (jf_t @ nu_op)) if abs(rho_val) > 0.0 else np.zeros((d_tgt, d_tr), dtype=np.float64)
    l_mode_b = l_t2 + m_beam @ (np.eye(d_tr, dtype=np.float64) - l_t2_self)
    cov_t2_b = 0.5 * ((l_mode_b @ ce_tr @ l_mode_b.T + cov_t2_excess) + (l_mode_b @ ce_tr @ l_mode_b.T + cov_t2_excess).T)
    c_mod_t2_a = 0.5 * ((cov_t2 + c_bank_eff) + (cov_t2 + c_bank_eff).T)
    c_mod_t2_b = 0.5 * ((cov_t2_b + c_bank_eff) + (cov_t2_b + c_bank_eff).T)
    ev_m2 = np.linalg.eigvalsh(c_mod_t2_a)
    c_mod_t2_a_safe = c_mod_t2_a if float(ev_m2[0]) > 1e-14 * max(float(ev_m2[-1]), 1e-30) else (c_mod_t2_a + 1e-10 * ce_t)
    ev_m2b = np.linalg.eigvalsh(c_mod_t2_b)
    c_mod_t2_b_safe = c_mod_t2_b if float(ev_m2b[0]) > 1e-14 * max(float(ev_m2b[-1]), 1e-30) else (c_mod_t2_b + 1e-10 * ce_t)
    m_t2_model_only = _strip_z_arrays(_score_mode_metrics(r_tgt_det, c_mod_t2_a_safe, None))
    det_metrics["t2_only"] = {
        "mode_a": _strip_z_arrays(m_t2_a),
        "mode_b": _strip_z_arrays(m_t2_b),
        "model_only_truth": m_t2_model_only,
        "mode_a_vs_b_chi2_diff": abs(float(m_t2_a["chi2"]) - float(m_t2_b["chi2"])),
    }
    cov_pred_mode_a["t2_only"] = c_a_t2
    cov_pred_mode_b["t2_only"] = c_b_t2
    cov_model_only_a["t2_only"] = c_mod_t2_a_safe
    cov_model_only_b["t2_only"] = c_mod_t2_b_safe

    # 3-5. t1xt2_{raw, fixed, rank_aware_neff}
    shrinkage_by_variant: Dict[str, Any] = {}
    for vkey, vinfo in t1_variants.items():
        cov_t1_p = vinfo["cov_t1_pure"]
        tr_v = compute_same_beamline_transfer_cov(
            r_tgt_det,
            ce_t,
            jf_t,
            ce_tr,
            jf_tr,
            l_t2,
            nu_op,
            r_tr_post_det,
            cov_t1_p,
            c_bank_target=c_bank_for_transfer,
            rho_beam=rho_val,
            l_t2_train_self=l_t2_self,
        )
        c_a_v = np.asarray(tr_v["mode_a_standalone"]["cov_pred"], dtype=np.float64)
        c_b_v = np.asarray(tr_v["mode_b_beamline_calibrated"]["cov_pred"], dtype=np.float64)
        r_b_v = r_tgt_det - np.asarray(tr_v["delta_y_beam_mode_b"], dtype=np.float64)
        m_a_v = _score_mode_metrics(r_tgt_det, ce_t, None, c_pred_override=c_a_v)
        m_b_v = _score_mode_metrics(r_b_v, ce_t, None, c_pred_override=c_b_v)
        c_mod_va = 0.5 * ((cov_t2 + cov_t1_p + c_bank_eff) + (cov_t2 + cov_t1_p + c_bank_eff).T)
        c_mod_vb = 0.5 * ((cov_t2_b + cov_t1_p + c_bank_eff) + (cov_t2_b + cov_t1_p + c_bank_eff).T)
        ev_mv = np.linalg.eigvalsh(c_mod_va)
        c_mod_va_safe = c_mod_va if float(ev_mv[0]) > 1e-14 * max(float(ev_mv[-1]), 1e-30) else (c_mod_va + 1e-10 * ce_t)
        ev_mvb = np.linalg.eigvalsh(c_mod_vb)
        c_mod_vb_safe = c_mod_vb if float(ev_mvb[0]) > 1e-14 * max(float(ev_mvb[-1]), 1e-30) else (c_mod_vb + 1e-10 * ce_t)
        m_mod_v = _strip_z_arrays(_score_mode_metrics(r_tgt_det, c_mod_va_safe, None))

        det_metrics[vkey] = {
            "mode_a": _strip_z_arrays(m_a_v),
            "mode_b": _strip_z_arrays(m_b_v),
            "model_only_truth": m_mod_v,
            "mode_a_vs_b_chi2_diff": abs(float(m_a_v["chi2"]) - float(m_b_v["chi2"])),
            "psd_vs_cross_rel_err_mode_a": float(tr_v["mode_a_standalone"]["psd_vs_cross_rel_err"]),
            "psd_vs_cross_rel_err_mode_b": float(tr_v["mode_b_beamline_calibrated"]["psd_vs_cross_rel_err"]),
        }
        cov_pred_mode_a[vkey] = c_a_v
        cov_pred_mode_b[vkey] = c_b_v
        cov_model_only_a[vkey] = c_mod_va_safe
        cov_model_only_b[vkey] = c_mod_vb_safe
        shrinkage_by_variant[vkey] = dict(vinfo["t1_res"]["shrinkage_telemetry"])

    # Frequentist Monte Carlo 68% / 90% coverage across n_cov_trials noisy experimental draws!
    freq_cov: Dict[str, Any] = {}
    nt = max(int(n_cov_trials), 0)
    if nt > 0:
        rng = np.random.default_rng(int(seed))
        # Joint experimental noise covariance over [target (d_tgt), train (d_tr)] with exact rho_beam flux cross-cov
        c_cross_exp = (rho_val * (jf_t @ jf_tr.T)) if abs(rho_val) > 0.0 else np.zeros((d_tgt, d_tr), dtype=np.float64)
        c_joint_noise = np.block([[ce_t, c_cross_exp], [c_cross_exp.T, ce_tr]])
        c_joint_noise = 0.5 * (c_joint_noise + c_joint_noise.T)
        ev_j, u_j = np.linalg.eigh(c_joint_noise)
        ev_j = np.maximum(ev_j, 0.0)
        chol_j = u_j * np.sqrt(ev_j)[None, :]
        noise_all = chol_j @ rng.standard_normal((d_tgt + d_tr, nt))
        eps_tgt = noise_all[:d_tgt, :]  # (d_tgt, nt)
        eps_tr = noise_all[d_tgt:, :]   # (d_tr, nt)
        eps_t2_ex = (
            chol_t2_ex @ rng.standard_normal((chol_t2_ex.shape[1], nt))
            if chol_t2_ex is not None
            else np.zeros((d_tgt, nt), dtype=np.float64)
        )

        # Exact frequentist residuals matching deterministic means AND transfer covariances!
        # - exp_only: no T2 transfer noise (covariance == C_exp_tgt)
        # - Mode A (T2 / T1xT2): r_obs_a = r_tgt_det + eps_tgt - L_T2 eps_tr - eps_t2_ex
        # - Mode B (T2 / T1xT2): r_obs_b = r_b_det + eps_tgt - L_B eps_tr - eps_t2_ex
        r_obs_exp = r_tgt_det[:, None] + eps_tgt
        r_obs_a = r_tgt_det[:, None] + eps_tgt - (l_t2 @ eps_tr) - eps_t2_ex
        r_obs_b = r_b_det[:, None] + eps_tgt - (l_mode_b @ eps_tr) - eps_t2_ex
        r_truth_a = r_tgt_det[:, None] - (l_t2 @ eps_tr) - eps_t2_ex
        r_truth_b = r_b_det[:, None] - (l_mode_b @ eps_tr) - eps_t2_ex

        t68_d = float(chi2_dist.ppf(0.6826894921370859, df=max(d_tgt, 1)))
        t90_d = float(chi2_dist.ppf(0.90, df=max(d_tgt, 1)))

        def _batch_freq_summary(r_mat: np.ndarray, cov_mat: np.ndarray) -> Dict[str, float]:
            cm = 0.5 * (cov_mat + cov_mat.T)
            wv, _, _, logdet = _build_equilibrated_whitener(cm)
            rw = wv(r_mat)  # (d_tgt, nt) in GL(d)-safe equilibrated canonical eigenbasis
            chi2_t = np.sum(rw * rw, axis=0)
            nll_t = 0.5 * (chi2_t + logdet + float(d_tgt) * math.log(2.0 * math.pi))
            z_canon = np.abs(rw)
            sd_marg = np.sqrt(np.maximum(np.diag(cm), 1e-30))
            z_marg = np.abs(r_mat) / sd_marg[:, None]
            return {
                "n_trials": int(nt),
                "mean_chi2": float(np.mean(chi2_t)),
                "mean_chi2_per_ndof": float(np.mean(chi2_t) / float(max(d_tgt, 1))),
                "mean_nll": float(np.mean(nll_t)),
                "cov68_canon": float(np.mean(z_canon <= Z_68)),
                "cov90_canon": float(np.mean(z_canon <= Z_90)),
                "cov68_marginal": float(np.mean(z_marg <= Z_68)),
                "cov90_marginal": float(np.mean(z_marg <= Z_90)),
                "maha_cov68": float(np.mean(chi2_t <= t68_d)),
                "maha_cov90": float(np.mean(chi2_t <= t90_d)),
            }

        for vkey in ("exp_only", "t2_only", "t1xt2_raw", "t1xt2_fixed", "t1xt2_rank_aware_neff"):
            ra_use = r_obs_exp if vkey == "exp_only" else r_obs_a
            rb_use = r_obs_exp if vkey == "exp_only" else r_obs_b
            entry_f: Dict[str, Any] = {
                "mode_a": _batch_freq_summary(ra_use, cov_pred_mode_a[vkey]),
                "mode_b": _batch_freq_summary(rb_use, cov_pred_mode_b[vkey]),
            }
            if vkey in cov_model_only_a:
                entry_f["truth_vs_model_mode_a"] = _batch_freq_summary(r_truth_a, cov_model_only_a[vkey])
                entry_f["truth_vs_model_mode_b"] = _batch_freq_summary(r_truth_b, cov_model_only_b[vkey])
            freq_cov[vkey] = entry_f

    cov_model_only_ra_nomc = 0.5 * (
        (cov_t2 + t1_variants["t1xt2_rank_aware_neff"]["cov_t1_with_bank"])
        + (cov_t2 + t1_variants["t1xt2_rank_aware_neff"]["cov_t1_with_bank"]).T
    )
    sd_t2 = np.sqrt(np.maximum(np.diag(cov_t2), 0.0))
    sd_t1_ra = np.sqrt(np.maximum(np.diag(t1_variants["t1xt2_rank_aware_neff"]["cov_t1_with_bank"]), 0.0))
    sd_tot_ra = np.sqrt(np.maximum(np.diag(cov_pred_mode_a["t1xt2_rank_aware_neff"]), 0.0))
    sd_model_ra = np.sqrt(np.maximum(np.diag(cov_model_only_ra_nomc), 0.0))

    return {
        "ndof": d_tgt,
        "rho_beam": rho_val,
        "delta_eff_used": float(delta_eff),
        "beta2_used": float(beta2),
        "n_eff_used": float(n_eff_use),
        "adaptive_linear_t2": bool(adaptive_linear_t2 and y_ood_tr is not None),
        "beam_shift_mode_b_l2": float(np.linalg.norm(beam_shift_det)),
        "deterministic": det_metrics,
        "frequentist": freq_cov,
        "shrinkage_telemetry": shrinkage_by_variant,
        "arrays": {
            "y_ood": y_ood_t,
            "y_pred": y_pred_det,
            "r_tgt_mode_a": r_tgt_det,
            "r_tgt_mode_b": r_tgt_det - beam_shift_det,
            "sd_exp": np.sqrt(np.maximum(np.diag(ce_t), 0.0)),
            "sd_t2": sd_t2,
            "sd_t1_rank_aware": sd_t1_ra,
            "sd_model_rank_aware": sd_model_ra,
            "sd_pred_mode_a_rank_aware": sd_tot_ra,
            "cov_t2": cov_t2,
            "cov_model_mode_a_rank_aware": cov_model_only_ra_nomc,
            "cov_pred_mode_a_rank_aware": cov_pred_mode_a["t1xt2_rank_aware_neff"],
            "cov_pred_mode_b_rank_aware": cov_pred_mode_b["t1xt2_rank_aware_neff"],
        },
    }


def evaluate_ood_against_uq_release_bundle(
    bundle: UQReleaseBundle,
    *,
    y_ood_obs: np.ndarray,
    num_values: np.ndarray,
    c_exp_obs: np.ndarray,
    den_mask: Optional[np.ndarray] = None,
    flux_ratio: Optional[np.ndarray] = None,
    pin_energy: bool = True,
    scale_factor: float = 1.0,
    world_names_override: Optional[Sequence[str]] = None,
    ood_benchmarks: Sequence[str] = CANONICAL_OOD_BENCHMARKS,
    n_cov_trials: int = 200,
    seed: int = 20261204,
) -> Dict[str, Any]:
    """Evaluate a pure-CPU ``UQReleaseBundle`` directly against unseen OOD generator observables.

    Enforces ``assert_ood_generators_strictly_held_out`` before evaluation, computes Central +
    ``T2`` + ``T1 x T2`` intervals and joint covariance at 68% and 90%, and scores pseudo-data
    ``chi2/DoF``, whitened NLL, and frequentist ``68% / 90%`` coverage.
    """
    prov = assert_ood_generators_strictly_held_out(
        world_names=world_names_override,
        uq_bundle=bundle if world_names_override is None else None,
        ood_benchmarks=ood_benchmarks,
    )
    y_ood = np.asarray(y_ood_obs, dtype=np.float64).reshape(-1)
    c_exp = 0.5 * (np.asarray(c_exp_obs, dtype=np.float64) + np.asarray(c_exp_obs, dtype=np.float64).T)
    d = int(y_ood.size)
    if c_exp.shape != (d, d):
        raise ValueError(f"c_exp_obs shape {c_exp.shape} != ({d}, {d})")

    res68 = bundle.evaluate_custom_observable(
        num_values,
        den_mask=den_mask,
        flux_ratio=flux_ratio,
        pin_energy=pin_energy,
        level=0.68,
        scale_factor=scale_factor,
    )
    res90 = bundle.evaluate_custom_observable(
        num_values,
        den_mask=den_mask,
        flux_ratio=flux_ratio,
        pin_energy=pin_energy,
        level=0.90,
        scale_factor=scale_factor,
    )
    if res90.central.shape != (d,):
        raise ValueError(f"Bundle observable dim {res90.central.shape} != y_ood_obs ({d},)")

    r_obs = y_ood - res90.central
    m_exp = _strip_z_arrays(_score_mode_metrics(r_obs, c_exp, None))
    m_t2 = _strip_z_arrays(_score_mode_metrics(r_obs, c_exp, res90.cov_t2))
    m_t12 = _strip_z_arrays(_score_mode_metrics(r_obs, c_exp, res90.cov_tot))

    # Interval containment directly against bundle's 68% and 90% bands (plus experimental error)
    sd_exp = np.sqrt(np.maximum(np.diag(c_exp), 0.0))
    in_68_model = (y_ood >= res68.tot_lo) & (y_ood <= res68.tot_hi)
    in_90_model = (y_ood >= res90.tot_lo) & (y_ood <= res90.tot_hi)

    # Frequentist noisy pseudo-data trials
    rng = np.random.default_rng(int(seed))
    nt = max(int(n_cov_trials), 1)
    ev_e, u_e = np.linalg.eigh(c_exp)
    chol_e = u_e * np.sqrt(np.maximum(ev_e, 0.0))[None, :]
    r_trials = r_obs[:, None] + chol_e @ rng.standard_normal((d, nt))

    t68_d = float(chi2_dist.ppf(0.6826894921370859, df=max(d, 1)))
    t90_d = float(chi2_dist.ppf(0.90, df=max(d, 1)))

    def _freq(cov_tot: np.ndarray) -> Dict[str, float]:
        cm = 0.5 * (cov_tot + cov_tot.T)
        wv, _, _, logdet = _build_equilibrated_whitener(cm)
        rw = wv(r_trials)
        c2 = np.sum(rw * rw, axis=0)
        nll = 0.5 * (c2 + logdet + float(d) * math.log(2.0 * math.pi))
        zc = np.abs(rw)
        zm = np.abs(r_trials) / np.sqrt(np.maximum(np.diag(cm), 1e-30))[:, None]
        return {
            "n_trials": nt,
            "mean_chi2_per_ndof": float(np.mean(c2) / float(max(d, 1))),
            "mean_nll": float(np.mean(nll)),
            "cov68_canon": float(np.mean(zc <= Z_68)),
            "cov90_canon": float(np.mean(zc <= Z_90)),
            "cov68_marginal": float(np.mean(zm <= Z_68)),
            "cov90_marginal": float(np.mean(zm <= Z_90)),
            "maha_cov68": float(np.mean(c2 <= t68_d)),
            "maha_cov90": float(np.mean(c2 <= t90_d)),
        }

    return {
        "provenance_audit": prov.to_dict(),
        "ndof": d,
        "bundle_delta_eff": float(res90.delta_eff),
        "bundle_beta2": float(res90.beta2),
        "ess_median": float(res90.ess_median),
        "low_ess_warning": bool(res90.low_ess_warning),
        "deterministic": {
            "exp_only": m_exp,
            "t2_only": m_t2,
            "t1xt2": m_t12,
            "model_interval_cov68": float(np.mean(in_68_model)),
            "model_interval_cov90": float(np.mean(in_90_model)),
        },
        "frequentist": {
            "exp_only": _freq(c_exp),
            "t2_only": _freq(c_exp + res90.cov_t2),
            "t1xt2": _freq(c_exp + res90.cov_tot),
        },
        "arrays": {
            "y_ood": y_ood,
            "central": res90.central,
            "sd_exp": sd_exp,
            "sd_t2": res90.sd_t2,
            "sd_t1": res90.sd_t1_tot,
            "sd_tot_model": np.sqrt(np.maximum(np.diag(res90.cov_tot), 0.0)),
        },
    }


# ---------------------------------------------------------------------------
# 6. Combined Track 4 159M Baseline Table Builder (Ready to Diff vs Stream A)
# ---------------------------------------------------------------------------
def _safe_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def summarize_track4_baseline_arm(
    *,
    arm_id: str,
    label: str,
    checkpoint_tag: str = "step_0100000_rate_159M",
    init_mode: str = "discrete_W10",
    track2_full_summary: Optional[Mapping[str, Any]] = None,
    track2_split_a_summary: Optional[Mapping[str, Any]] = None,
    track5a_summary: Optional[Mapping[str, Any]] = None,
    t2k_transfer_summary: Optional[Mapping[str, Any]] = None,
    minerva_transfer_summary: Optional[Mapping[str, Any]] = None,
    ood_results: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Assemble one arm's complete Track 4 + Track 5a + CH transfer + True-OOD row for baseline/Stream-A diffing."""
    row: Dict[str, Any] = {
        "arm_id": str(arm_id),
        "label": str(label),
        "checkpoint_tag": str(checkpoint_tag),
        "init_mode": str(init_mode),
        "microboone_joint_full2609_2402": None,
        "microboone_split_a_2402": None,
        "track5a_704bin_blind": None,
        "t2k_ch_transfer": None,
        "minerva_ch_transfer": None,
        "true_ood_holdouts": {},
    }

    if track2_full_summary:
        jfs = track2_full_summary.get("joint_fit_score") or {}
        cf = track2_full_summary.get("central_fit") or track2_full_summary
        row["microboone_joint_full2609_2402"] = {
            "joint_chi2": _safe_float(
                jfs.get(
                    "chi2_joint",
                    cf.get("joint_chi2_exact", cf.get("train_joint_chi2_exact")),
                )
            ),
            "joint_ndof": jfs.get("ndof", cf.get("joint_ndof", cf.get("train_joint_ndof", 238))),
            "kl_audit_over_anchor": _safe_float(
                (track2_full_summary.get("kl_audit") or {}).get("kl_ratio_audit_over_anchor")
            ),
            "p_tension": _safe_float((track2_full_summary.get("dataset_tension") or {}).get("p_tension")),
            "delta_eff": _safe_float((track2_full_summary.get("ood_gate_v25") or {}).get("delta_eff")),
            "n_eff_post": _safe_float(
                (
                    track2_full_summary.get("priors_multi_exp")
                    or track2_full_summary.get("priors_v25")
                    or {}
                ).get("n_eff_post")
            ),
        }

    if track2_split_a_summary:
        jfs = track2_split_a_summary.get("joint_fit_score") or {}
        cf = track2_split_a_summary.get("central_fit") or track2_split_a_summary
        ho = (
            track2_split_a_summary.get("blind_holdout")
            or track2_split_a_summary.get("holdout_2609")
            or track2_split_a_summary.get("holdout")
            or {}
        )
        row["microboone_split_a_2402"] = {
            "train_chi2": _safe_float(
                jfs.get(
                    "chi2_joint",
                    cf.get("joint_chi2_exact", cf.get("train_joint_chi2_exact")),
                )
            ),
            "train_ndof": jfs.get("ndof", cf.get("joint_ndof", cf.get("train_joint_ndof", 187))),
            "holdout_55_exp_chi2": _safe_float(ho.get("chi2_exp_only")),
            "holdout_55_mode_a_chi2": _safe_float(ho.get("chi2_t1xt2_tension_mode_a", ho.get("chi2_t1xt2_mode_a"))),
            "holdout_55_mode_b_chi2": _safe_float(ho.get("chi2_t1xt2_tension_mode_b", ho.get("chi2_t1xt2_mode_b"))),
            "holdout_55_cov68_b": _safe_float(ho.get("cov68_t1xt2_tension_mode_b")),
            "holdout_55_cov90_b": _safe_float(ho.get("cov90_t1xt2_tension_mode_b")),
            "p_tension": _safe_float((track2_split_a_summary.get("dataset_tension") or {}).get("p_tension")),
        }

    if track5a_summary:
        suites = track5a_summary.get("suites") or {}
        s_all = suites.get("all_14_blocks") or {}
        s_md7 = suites.get("multidiff_7blocks") or {}
        nd_all = max(float(s_all.get("ndof", 621) or 621), 1.0)
        nd_md7 = max(float(s_md7.get("ndof", 520) or 520), 1.0)
        tm_all = s_all.get("transfer_modes") or {}
        ma_all = tm_all.get("mode_a_standalone") or {}
        mb_all = tm_all.get("mode_b_beamline_calibrated") or {}
        tm_md7 = s_md7.get("transfer_modes") or {}
        mb_md7 = tm_md7.get("mode_b_beamline_calibrated") or {}

        exp_all_dof = s_all.get("chi2_exp_per_ndof")
        if exp_all_dof is None and s_all.get("chi2_exp_only") is not None:
            exp_all_dof = float(s_all["chi2_exp_only"]) / nd_all
        ma_all_dof = s_all.get("chi2_pred_t1xt2_mode_a_per_ndof")
        if ma_all_dof is None and ma_all.get("chi2_pred_t1xt2") is not None:
            ma_all_dof = float(ma_all["chi2_pred_t1xt2"]) / nd_all
        mb_all_dof = s_all.get("chi2_pred_t1xt2_mode_b_per_ndof")
        if mb_all_dof is None and mb_all.get("chi2_pred_t1xt2") is not None:
            mb_all_dof = float(mb_all["chi2_pred_t1xt2"]) / nd_all
        if mb_all_dof is None:
            mb_all_dof = s_all.get("chi2_pred_t1xt2_per_ndof")
        exp_md7_dof = s_md7.get("chi2_exp_per_ndof")
        if exp_md7_dof is None and s_md7.get("chi2_exp_only") is not None:
            exp_md7_dof = float(s_md7["chi2_exp_only"]) / nd_md7
        mb_md7_dof = s_md7.get("chi2_pred_t1xt2_per_ndof")
        if mb_md7_dof is None and mb_md7.get("chi2_pred_t1xt2") is not None:
            mb_md7_dof = float(mb_md7["chi2_pred_t1xt2"]) / nd_md7

        row["track5a_704bin_blind"] = {
            "all14_ndof": int(s_all.get("ndof", 621) or 621),
            "all14_exp_chi2_per_ndof": _safe_float(exp_all_dof),
            "all14_t1xt2_mode_a_chi2_per_ndof": _safe_float(ma_all_dof),
            "all14_t1xt2_mode_b_chi2_per_ndof": _safe_float(mb_all_dof),
            "all14_cov68": _safe_float(
                mb_all.get("cov68_t1xt2", s_all.get("cov68_canon_t1xt2", s_all.get("cov68_t1xt2")))
            ),
            "all14_cov90": _safe_float(
                mb_all.get("cov90_t1xt2", s_all.get("cov90_canon_t1xt2", s_all.get("cov90_t1xt2")))
            ),
            "md7_exp_chi2_per_ndof": _safe_float(exp_md7_dof),
            "md7_t1xt2_chi2_per_ndof": _safe_float(mb_md7_dof),
        }

    for key_out, src_sum in (("t2k_ch_transfer", t2k_transfer_summary), ("minerva_ch_transfer", minerva_transfer_summary)):
        if not src_sum:
            continue
        pr_nat = (src_sum.get("prescriptions") or {}).get("native_rate_head") or {}
        hl = pr_nat.get("headline_summary") or {}
        obs_m = pr_nat.get("observables") or {}
        rate_ratios = [
            float(v["rate_ratio"]) for v in obs_m.values() if isinstance(v, Mapping) and "rate_ratio" in v
        ]
        row[key_out] = {
            "mean_exp_chi2_per_ndof": _safe_float(hl.get("mean_exp_chi2_per_ndof")),
            "mean_t1xt2_loc_chi2_per_ndof": _safe_float(
                hl.get("mean_t1xt2_lw_infl_local_chi2_per_ndof", hl.get("mean_t1xt2_lw_local_chi2_per_ndof"))
            ),
            "mean_cov68_loc": _safe_float(
                hl.get("mean_t1xt2_lw_infl_local_cov68_canon", hl.get("mean_t1xt2_lw_local_cov68_canon"))
            ),
            "mean_cov90_loc": _safe_float(
                hl.get("mean_t1xt2_lw_infl_local_cov90_canon", hl.get("mean_t1xt2_lw_local_cov90_canon"))
            ),
            "min_p_tension": _safe_float(hl.get("min_p_tension")),
            "mean_rate_ratio": float(np.mean(rate_ratios)) if rate_ratios else None,
        }

    if ood_results:
        for bid, bres in ood_results.items():
            if not isinstance(bres, Mapping):
                continue
            hl_ood = bres.get("headline") or bres
            row["true_ood_holdouts"][str(bid)] = {
                "exp_chi2_per_ndof": _safe_float(hl_ood.get("exp_chi2_per_ndof")),
                "t2_chi2_per_ndof": _safe_float(hl_ood.get("t2_chi2_per_ndof")),
                "t1xt2_ra_mode_a_chi2_per_ndof": _safe_float(hl_ood.get("t1xt2_ra_mode_a_chi2_per_ndof")),
                "t1xt2_ra_mode_b_chi2_per_ndof": _safe_float(hl_ood.get("t1xt2_ra_mode_b_chi2_per_ndof")),
                "t1xt2_ra_mode_a_nll": _safe_float(hl_ood.get("t1xt2_ra_mode_a_nll")),
                "t1xt2_ra_mode_a_cov68": _safe_float(hl_ood.get("t1xt2_ra_mode_a_cov68")),
                "t1xt2_ra_mode_a_cov90": _safe_float(hl_ood.get("t1xt2_ra_mode_a_cov90")),
                "t1xt2_ra_mode_b_cov68": _safe_float(hl_ood.get("t1xt2_ra_mode_b_cov68")),
                "t1xt2_ra_mode_b_cov90": _safe_float(hl_ood.get("t1xt2_ra_mode_b_cov90")),
                "ood_gate_1x_delta_eff": _safe_float(hl_ood.get("ood_gate_1x_delta_eff")),
                "ood_gate_1x_fire_rate": _safe_float(hl_ood.get("ood_gate_1x_fire_rate")),
                "ood_gate_max_null_far": _safe_float(hl_ood.get("ood_gate_max_null_far")),
            }
    return row


def build_track4_baseline_comparison_table(
    arms: Sequence[Mapping[str, Any]],
    *,
    reference_arm_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Combine all Track 4 159M baseline arms and compute structured deltas for Stream A diffing."""
    arm_list = [dict(a) for a in arms]
    ref_id = reference_arm_id or (arm_list[0]["arm_id"] if arm_list else None)
    ref_arm = next((a for a in arm_list if a["arm_id"] == ref_id), None)

    diffs: Dict[str, Dict[str, Any]] = {}
    if ref_arm is not None:
        for arm in arm_list:
            if arm["arm_id"] == ref_id:
                continue
            d_entry: Dict[str, Any] = {}
            for section in (
                "microboone_joint_full2609_2402",
                "microboone_split_a_2402",
                "track5a_704bin_blind",
                "t2k_ch_transfer",
                "minerva_ch_transfer",
            ):
                s_cur = arm.get(section)
                s_ref = ref_arm.get(section)
                if isinstance(s_cur, Mapping) and isinstance(s_ref, Mapping):
                    sec_d = {}
                    for k, v in s_cur.items():
                        vf = _safe_float(v)
                        rf = _safe_float(s_ref.get(k))
                        if vf is not None and rf is not None:
                            sec_d[f"delta_{k}"] = float(vf - rf)
                    if sec_d:
                        d_entry[section] = sec_d
            ood_cur = arm.get("true_ood_holdouts") or {}
            ood_ref = ref_arm.get("true_ood_holdouts") or {}
            ood_d: Dict[str, Any] = {}
            for bid, b_cur in ood_cur.items():
                b_ref = ood_ref.get(bid)
                if isinstance(b_cur, Mapping) and isinstance(b_ref, Mapping):
                    bd = {}
                    for k, v in b_cur.items():
                        vf = _safe_float(v)
                        rf = _safe_float(b_ref.get(k))
                        if vf is not None and rf is not None:
                            bd[f"delta_{k}"] = float(vf - rf)
                    if bd:
                        ood_d[bid] = bd
            if ood_d:
                d_entry["true_ood_holdouts"] = ood_d
            diffs[arm["arm_id"]] = d_entry

    return {
        "schema_version": "track4-ood-holdout-v1",
        "reference_arm_id": ref_id,
        "n_arms": len(arm_list),
        "arms": arm_list,
        "deltas_vs_reference": diffs,
    }


__all__ = [
    "AR40_PDG",
    "C12_PDG",
    "CANONICAL_OOD_BENCHMARKS",
    "DEFAULT_EPNU_CH_OOD_DIR",
    "DEFAULT_EPNU_HF_QEL_DIR",
    "DEFAULT_EXPOSURE_SCALES",
    "EnergySupportAudit",
    "GEV2_TO_1E38",
    "MINERVA_STV_HEADLINE_OBSERVABLES",
    "MINERVA_STV_OBSERVABLES",
    "NUMU_PDG",
    "OODLeakageError",
    "OODProvenanceAudit",
    "OOD_BENCHMARK_SPECS",
    "assert_ood_generators_strictly_held_out",
    "build_2609_ood_gate_geometry",
    "build_minerva_ood_gate_geometry",
    "build_track4_baseline_comparison_table",
    "decompose_stat_syst_spd",
    "evaluate_exposure_invariant_ood_gate_sweep",
    "evaluate_ood_against_uq_release_bundle",
    "evaluate_ood_t1xt2_scorecard_and_coverage",
    "filter_energy_support_strict",
    "load_hf_qel_ar40_pseudodata",
    "load_minerva_ch_ood_pseudodata",
    "match_ood_benchmarks",
    "project_2609_truth_cov",
    "project_2609_truth_xsec",
    "summarize_track4_baseline_arm",
]
