"""Flux/grid block constructors and H5 bank discovery helpers for M2 shard planning."""
from __future__ import annotations

import glob
import math
import os
from typing import Any

import h5py
import numpy as np

from . import sterm as ST
from .builder_rates import (
    EXP_BANKS_BY_CHANNEL,
    HIGH_E_NEXTLEG_MAX_E_HI,
    LEGACY_GENIE_E_HI_CAP,
    STREAM_A_UNSEEN_BANKS_BY_CHANNEL,
    _attach_grid_abs_rate_targets,
    _read_src_files,
)
from .channels import (
    CHANNELS,
    DEFAULT_E_HI,
    DEFAULT_E_LO,
    MAX_ALLOWED_E_HI,
    resolve_energy_support,
)


def _mono_grid_block(
    bank_dir: str,
    weighted: bool,
    target_pdg: int | None = None,
    *,
    e_lo: float = DEFAULT_E_LO,
    e_hi: float = DEFAULT_E_HI,
):

    fs = _read_src_files(bank_dir)
    E = np.array([v["E"] for v in fs.values()])
    sk = np.array([v["sigma_kept"] for v in fs.values()])
    n = np.array([v["n_split"] for v in fs.values()], float)
    sw = np.array([v["sw_split"] for v in fs.values()])
    Eu = np.unique(E.round(4))
    sig = np.array([sk[np.abs(E - e) < 5e-5].mean() for e in Eu])
    if weighted:
        cnt = np.array([sw[np.abs(E - e) < 5e-5].sum() for e in Eu]) / max(sw.sum() / max(n.sum(), 1.0), 1e-300)
    else:
        cnt = np.array([n[np.abs(E - e) < 5e-5].sum() for e in Eu])
    keep = (Eu >= float(e_lo)) & (Eu < float(e_hi))
    blk = ST.grid_block(
        Eu,
        sig,
        "sigma_kept_cm2_per_nucleon (train-split source files, mean)",
        lo=float(e_lo),
        hi=float(e_hi),
        n_rows=cnt[keep],
    )
    if target_pdg is not None:
        _attach_grid_abs_rate_targets(blk, int(target_pdg))
    return blk, len(fs)


def _exp_flux_block(
    bank_dir: str,
    *,
    e_lo: float = DEFAULT_E_LO,
    e_hi: float = DEFAULT_E_HI,
):
    """Read flux histogram from first train shard (flux_hist is identical across all shards of a bank)."""

    files = sorted(glob.glob(f"{bank_dir}/h5_shards_1M_v2/train/*.h5"))
    with h5py.File(files[0], "r") as h:
        sf = h["source_files"]
        ne = int(sf["flux_hist_edges_len"][0])
        edges = np.asarray(sf["flux_hist_edges"][0][:ne], np.float64)
        flux = np.asarray(sf["flux_hist_values"][0][: ne - 1], np.float64)
    fb = ST.flux_block(
        edges,
        flux,
        source=f"{os.path.basename(bank_dir)}/source_files/flux_hist",
        lo=float(e_lo),
        hi=float(e_hi),
    )
    return fb, len(files)


def _find_first_h5_glob(patterns: list[str]) -> str | None:
    """Return the first glob pattern matching at least one HDF5 file, else None."""
    for pat in patterns:
        if glob.glob(pat):
            return pat
    return None


def _bank_has_channel(
    files: list[str],
    split: str,
    proj: int,
    tgt: int,
    *,
    e_lo: float | None = None,
    e_hi: float | None = None,
) -> bool:
    """Verify at least one file contains kept ``(proj, tgt)`` rows inside ``[e_lo, e_hi)``.

    Uses a fast stride-25 probe on first/last shards first, then falls back to an exact full scan
    across all shards so rare minority species are never falsely skipped while upstream-mislabeled
    empty-channel banks (e.g. 0 matching ``(proj, tgt)`` rows) are always rejected.
    """
    if not files:
        return False

    def _matches(ip: np.ndarray, e: np.ndarray | None) -> bool:
        if ip.size == 0:
            return False
        m = (ip[:, 0] == int(proj)) & (ip[:, 1] == int(tgt))
        if e is not None:
            m = m & np.isfinite(e)
            if e_lo is not None:
                m = m & (e >= float(e_lo))
            if e_hi is not None:
                m = m & (e < float(e_hi))
        return bool(np.any(m))

    check_e = e_lo is not None or e_hi is not None
    probe_files = list(dict.fromkeys(files[:2] + files[-2:]))
    for fp in probe_files:
        with h5py.File(fp, "r") as f:
            if split not in f:
                continue
            g = f[split]
            ip = g["initial_pdg"][::25]
            e = np.asarray(g["initial_p4"][::25, 0, 0], dtype=np.float64) if (check_e and "initial_p4" in g) else None
            if _matches(ip, e):
                return True

    # Exact full-scan fallback (handles rare minority channels missed by stride-25 and confirms 0-row banks).
    for fp in files:
        with h5py.File(fp, "r") as f:
            if split not in f:
                continue
            g = f[split]
            ip = g["initial_pdg"][:]
            e = np.asarray(g["initial_p4"][:, 0, 0], dtype=np.float64) if (check_e and "initial_p4" in g) else None
            if _matches(ip, e):
                return True
    return False


def _sample_observed_initial_pdgs(files: list[str], split: str, max_pairs: int = 8) -> list[list[int]]:
    """Return up to ``max_pairs`` unique ``[proj_pdg, tgt_pdg]`` pairs present in the first shard for provenance."""
    for fp in files[:1]:
        with h5py.File(fp, "r") as f:
            if split not in f or "initial_pdg" not in f[split]:
                continue
            ip = np.asarray(f[split]["initial_pdg"][:], dtype=np.int64)
            if ip.size == 0:
                return []
            uniq = np.unique(ip.reshape(-1, 2), axis=0)
            return [[int(r[0]), int(r[1])] for r in uniq[: int(max_pairs)]]
    return []


def _find_exp_bank(
    nuis_root: str,
    gen_dir: str,
    channel: str,
    *,
    e_lo: float | None = None,
    e_hi: float | None = None,
) -> str | None:
    proj, tgt = CHANNELS[channel]
    for bname in EXP_BANKS_BY_CHANNEL.get(channel, []):
        p = os.path.join(nuis_root, gen_dir, "experiment", bname)
        tfs = sorted(glob.glob(f"{p}/h5_shards_1M_v2/train/*.h5"))
        if not tfs:
            continue
        # Compound target banks (C8H8, H2O) on some generators (e.g. NEUT) omit free H1 protons: verify presence!
        # Also skip GiBUU on free proton (2212): GiBUU's isospin-averaged m_N=0.938 / m_pi=0.138 GeV fails
        # exact 4-momentum closure on 99.9% of remnant-free free-proton events after PDG mass_shell projection.
        if gen_dir == "GiBUU" and tgt == 2212:
            continue
        if ("C8H8" in bname or "H2O" in bname) and tgt == 2212:
            vfs = sorted(glob.glob(f"{p}/h5_shards_1M_v2/val/*.h5"))
            if not (
                _bank_has_channel(tfs, "train", proj, tgt, e_lo=e_lo, e_hi=e_hi)
                and _bank_has_channel(vfs, "val", proj, tgt, e_lo=e_lo, e_hi=e_hi)
            ):
                continue
        return p
    return None


def _find_unseen_exp_banks(
    stream_a_nuis_root: str,
    gen_dir: str,
    sample_subdir: str,
    channel: str,
    *,
    e_lo: float | None = None,
    e_hi: float | None = None,
    skipped_out: list[dict[str, Any]] | None = None,
) -> list[tuple[str, str]]:
    """Find all converted unseen NUISANCE experiment/tutorial banks matching (gen_dir, channel).

    Pre-screens every candidate bank (all targets, including Ar40 and CH) by actual ``(proj, tgt)``
    kept-row presence inside ``[e_lo, e_hi)`` in both ``train`` and ``val`` splits (when ``val``
    shards exist), cleanly skipping upstream-mislabeled empty-channel banks (e.g.
    ``NEUT_Pittsburgh2019/experiment/MicroBooNE_FHC_numubar_Ar40``, which contains 100% ``+14`` rows)
    and recording provenance in ``skipped_out``.
    """
    if not stream_a_nuis_root or not os.path.isdir(stream_a_nuis_root):
        return []
    proj, tgt = CHANNELS[channel]
    found: list[tuple[str, str]] = []
    seen_paths: set[str] = set()

    candidates: list[tuple[str, str]] = [
        (bname, os.path.join(stream_a_nuis_root, gen_dir, sample_subdir, bname))
        for bname in STREAM_A_UNSEEN_BANKS_BY_CHANNEL.get(channel, [])
    ]
    # Also pick up tutorial GENIEv3_AR23 MINERvA LE FHC numu CH bank under AR23_20i_00_000.
    if gen_dir == "GENIEv3_AR23_20i_00_000" and channel in ("nu14_C12", "nu14_p"):
        candidates.append(
            (
                "tutorial_MINERvA_LE_FHC_numu_CH",
                os.path.join(stream_a_nuis_root, "GENIEv3_AR23", "tutorial", "MINERvA_LE_FHC_numu_CH"),
            )
        )

    for bname, p in candidates:
        if p in seen_paths:
            continue
        tfs = sorted(glob.glob(f"{p}/h5_shards_1M_v2/train/*.h5"))
        if not tfs:
            continue
        vfs = sorted(glob.glob(f"{p}/h5_shards_1M_v2/val/*.h5"))
        train_ok = _bank_has_channel(tfs, "train", proj, tgt, e_lo=e_lo, e_hi=e_hi)
        val_ok = (not vfs) or _bank_has_channel(vfs, "val", proj, tgt, e_lo=e_lo, e_hi=e_hi)
        if not (train_ok and val_ok):
            if skipped_out is not None:
                skipped_out.append(
                    dict(
                        channel=channel,
                        projectile=int(proj),
                        target=int(tgt),
                        generator_dir=gen_dir,
                        bank_name=bname,
                        path=p,
                        e_lo=float(e_lo) if e_lo is not None else None,
                        e_hi=float(e_hi) if e_hi is not None else None,
                        train_has_rows=bool(train_ok),
                        val_has_rows=bool(val_ok),
                        observed_initial_pdgs=_sample_observed_initial_pdgs(tfs, "train"),
                        reason="zero_matching_channel_rows_in_energy_support",
                    )
                )
            continue
        seen_paths.add(p)
        found.append((bname, p))
    return found


def _analytic_inv_e_flux_block(
    e_lo: float,
    e_hi: float,
    *,
    source: str,
    n_bins: int = 128,
) -> dict[str, Any]:
    """Construct an exact ``1/E`` (log-uniform) histogram flux block over ``[e_lo, e_hi]`` GeV."""

    edges = np.geomspace(float(e_lo), float(e_hi), int(n_bins) + 1, dtype=np.float64)
    mids = np.sqrt(edges[:-1] * edges[1:])
    flux = 1.0 / mids
    return ST.flux_block(edges, flux, source=source, lo=float(e_lo), hi=float(e_hi))


def _resolve_plan_energy_bounds(
    e_lo: float,
    e_hi: float,
    *,
    legacy_e_hi_cap: float | None,
    allow_high_e_beyond_9_gev: bool,
) -> tuple[float, float]:
    """Resolve global energy support while preserving strict 9-10 GeV exclusion unless high-E cap is explicit."""
    if not allow_high_e_beyond_9_gev:
        return resolve_energy_support(None, default_e_lo=e_lo, default_e_hi=e_hi)
    e_lo_f, e_hi_f = float(e_lo), float(e_hi)
    if not (math.isfinite(e_lo_f) and math.isfinite(e_hi_f) and 0.0 < e_lo_f < e_hi_f):
        raise ValueError(f"Invalid high-E energy support: ({e_lo_f}, {e_hi_f})")
    if e_hi_f > HIGH_E_NEXTLEG_MAX_E_HI + 1e-12:
        raise ValueError(f"High-E upper bound e_hi={e_hi_f} exceeds maximum supported {HIGH_E_NEXTLEG_MAX_E_HI} GeV")
    if e_hi_f > MAX_ALLOWED_E_HI + 1e-12:
        if legacy_e_hi_cap is None or float(legacy_e_hi_cap) > LEGACY_GENIE_E_HI_CAP + 1e-12:
            raise ValueError(
                f"Enabling e_hi={e_hi_f} > 9.0 GeV requires explicit legacy_e_hi_cap <= {LEGACY_GENIE_E_HI_CAP} GeV "
                "to prevent legacy >8.1 GeV summed-spline artifacts."
            )
    return e_lo_f, e_hi_f


