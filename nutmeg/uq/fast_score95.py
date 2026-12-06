"""Single-pass, in-memory Test 95 scorer (Layer A1 fast replacement for dup93 + h5_77 + score95).

Computes mx1 (28), cmp (11), x3 (23), j95 (3), energy reweighting, cluster-robust share
variances, and K = G^T M G in one Python process with shared vectorized event summaries
and zero subprocess / temporary-H5 overhead.

CLI modes:
  1) Drop-in H5 mode (compatible with score95.py):
       fast_score95.py MODEL_H5 TRUTH WINDOW OUT_NPZ [--targets DIR] [--suites DIR_MX1,DIR_CMP]
                       [--feat-cache DIR] [--inc77 IGNORED] [--no-pin] [--no-vectorized-selections]
  2) Direct .pt draws mode (skips h5_77 serialization entirely):
       fast_score95.py --draws DRAW1.pt [DRAW2.pt ...] --truth TRUTH --window WINDOW --out OUT_NPZ
                       [--targets DIR] [--suites DIR_MX1,DIR_CMP] [--model-label LABEL]
                       [--no-dup-gate] [--no-pin] [--no-vectorized-selections]
                       [--write-h5 PATH]

Env opt-out flags:
  FAST_SCORE95_VECTORIZED=0   Fall back to scalar selections.compute_event_summary.
  FAST_SCORE95_FAST_VCL=0     Fall back to original score95 dense np.add.at var_cl path.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import scipy.sparse as sp

SUITES = ("mx1", "cmp", "x3", "j95")
INIT_PDG = np.array([14, 1000180400], dtype=np.int64)
MIN_DISTINCT = 0.999
MMU, MP, MN, EB = 0.105658, 0.938272, 0.939565, 0.030


def _ensure_repo_on_path():
    repo = os.environ.get("REPO93", "${NUTMEG_WORK_DIR:-.}/repo")
    for p in (repo, os.environ.get("NUTMEG_EXTRA_PYLIB", "")):
        if p and os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)
    # If mdl65/test21c already imported an older nutmeg package, extend its __path__
    # so nutmeg.mockexp_lora and nutmeg.mockexp.vectorized_selections resolve cleanly.
    if "nutmeg" in sys.modules:
        pkg = sys.modules["nutmeg"]
        repo_pkg = os.path.join(repo, "nutmeg")
        if hasattr(pkg, "__path__") and os.path.isdir(repo_pkg) and repo_pkg not in pkg.__path__:
            pkg.__path__.append(repo_pkg)
    if "nutmeg.mockexp" in sys.modules:
        mpkg = sys.modules["nutmeg.mockexp"]
        repo_mpkg = os.path.join(repo, "nutmeg", "mockexp")
        if hasattr(mpkg, "__path__") and os.path.isdir(repo_mpkg) and repo_mpkg not in mpkg.__path__:
            mpkg.__path__.append(repo_mpkg)


def split_remnant(pdg: np.ndarray, mask: np.ndarray, p4: np.ndarray):
    """Exact match to h5_77.split_remnant (returns float32 final_p4 to match H5 precision)."""
    N, _ = mask.shape
    n = mask.sum(1)
    dep = np.clip(n - 1, 0, None)
    r = np.arange(N)
    rp = pdg[r, dep]
    ion = (np.abs(rp) >= 1_000_000_000) & (n >= 1)
    fin = mask.copy()
    fin[r[ion], dep[ion]] = False
    A = np.where(ion, (np.abs(rp) // 10) % 1000, 0)
    Z = np.where(ion, (np.abs(rp) // 10000) % 1000, 0)
    rem = dict(
        remnant_present=ion,
        remnant_A=A.astype(np.int64),
        remnant_Z=Z.astype(np.int64),
        remnant_N=(A - Z).astype(np.int64),
        remnant_p3=np.where(ion[:, None], p4[r, dep, 1:4], 0.0).astype(np.float32),
        remnant_p4=np.where(ion[:, None], p4[r, dep], 0.0).astype(np.float32),
    )
    fpdg = np.where(fin, pdg, 0).astype(np.int64)
    fp4 = np.where(fin[..., None], p4, 0.0).astype(np.float32)
    return fpdg, fin, fp4, rem


def row_hash_numpy(p: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Exact match to dup93.row_hash using int64 arithmetic on float64 momenta."""
    p64 = p.astype(np.float64, copy=False)
    if mask is not None:
        p64 = p64 * mask[..., None].astype(np.float64)
    w = np.arange(1, p64.shape[1] * p64.shape[2] + 1, dtype=np.float64).reshape(1, p64.shape[1], p64.shape[2])
    h = np.rint((p64 * w).sum((1, 2)) * 1e9).astype(np.int64)
    h = h * np.int64(1000003) + np.rint(np.abs(p64).sum((1, 2)) * 1e9).astype(np.int64)
    return h


def dup_gate_check(lab_parts: list[np.ndarray], mask_parts: list[np.ndarray]) -> dict:
    hashes = np.concatenate([row_hash_numpy(p, m) for p, m in zip(lab_parts, mask_parts)])
    n = int(len(hashes))
    u = int(np.unique(hashes).size)
    frac = u / max(n, 1)
    return dict(rows=n, distinct=u, fraction=frac, passed=frac >= MIN_DISTINCT)


def _infer_initial_slots_fast(initial_pdg: np.ndarray, initial_mask: np.ndarray):
    n_events = initial_pdg.shape[0]
    if n_events == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    if np.all(initial_pdg == initial_pdg[0:1]) and np.all(initial_mask == initial_mask[0:1]):
        from nutmeg.data.nuclear_pdg import ion_pdg_code_to_AZ

        valid = [slot for slot in range(initial_pdg.shape[1]) if bool(initial_mask[0, slot])]
        ion_slots = [slot for slot in valid if ion_pdg_code_to_AZ(int(initial_pdg[0, slot])) is not None]
        tgt = ion_slots[0] if ion_slots else (valid[-1] if valid else 0)
        proj_cands = [slot for slot in valid if slot != tgt]
        proj = proj_cands[0] if proj_cands else (valid[0] if valid else 0)
        return np.full(n_events, proj, dtype=np.int64), np.full(n_events, tgt, dtype=np.int64)
    from nutmeg.mockexp.event_table import _infer_initial_slots

    return _infer_initial_slots(initial_pdg, initial_mask)


def _target_az_label_fast(target_pdg: np.ndarray, target_label_override: str | None = None):
    from nutmeg.data.nuclear_pdg import ion_pdg_code_to_AZ
    from nutmeg.mockexp.event_table import target_label_from_AZ

    n_events = target_pdg.shape[0]
    uniq, inv = np.unique(target_pdg, return_inverse=True)
    uA = np.zeros(len(uniq), dtype=np.int64)
    uZ = np.zeros(len(uniq), dtype=np.int64)
    uL = np.empty(len(uniq), dtype=object)
    for idx, pdg in enumerate(uniq.tolist()):
        az = ion_pdg_code_to_AZ(int(pdg))
        if az is None:
            uL[idx] = target_label_override or str(int(pdg))
        else:
            uA[idx], uZ[idx] = az
            uL[idx] = target_label_override or target_label_from_AZ(uA[idx], uZ[idx])
    if len(uniq) == 1:
        return (
            np.full(n_events, uA[0], dtype=np.int64),
            np.full(n_events, uZ[0], dtype=np.int64),
            np.full(n_events, uL[0], dtype=object),
        )
    return uA[inv], uZ[inv], uL[inv]


def _build_event_data(
    *,
    initial_pdg: np.ndarray,
    initial_mask: np.ndarray,
    initial_p4: np.ndarray,
    final_pdg: np.ndarray,
    final_mask: np.ndarray,
    final_p4: np.ndarray,
    event_weight: np.ndarray,
    total_xsec_weight: np.ndarray | None = None,
    remnant_fields: dict[str, np.ndarray] | None = None,
    sample_id: str = "inc77",
):
    from nutmeg.mockexp.event_table import EventData, _flatten_final_particles

    n_events = int(initial_pdg.shape[0])
    projectile_slot, target_slot = _infer_initial_slots_fast(initial_pdg, initial_mask)
    ar = np.arange(n_events)
    projectile_pdg = initial_pdg[ar, projectile_slot]
    target_pdg = initial_pdg[ar, target_slot]
    projectile_p4 = initial_p4[ar, projectile_slot].astype(np.float64, copy=False)
    target_A, target_Z, target_label = _target_az_label_fast(target_pdg)
    if total_xsec_weight is None:
        total_xsec_weight = np.full(n_events, np.nan, dtype=np.float64)

    particles = _flatten_final_particles(final_pdg, final_p4.astype(np.float64, copy=False), final_mask)
    events = {
        "event_index": np.arange(n_events, dtype=np.int64),
        "event_id": np.arange(n_events, dtype=np.int64),
        "sample_id": np.full(n_events, sample_id, dtype=object),
        "projectile_pdg": projectile_pdg.astype(np.int64, copy=False),
        "projectile_energy": projectile_p4[:, 0].astype(np.float64, copy=False),
        "projectile_E": projectile_p4[:, 0].astype(np.float64, copy=False),
        "projectile_px": projectile_p4[:, 1].astype(np.float64, copy=False),
        "projectile_py": projectile_p4[:, 2].astype(np.float64, copy=False),
        "projectile_pz": projectile_p4[:, 3].astype(np.float64, copy=False),
        "target_pdg": target_pdg.astype(np.int64, copy=False),
        "target_A": target_A,
        "target_Z": target_Z,
        "target_label": target_label,
        "event_weight": event_weight.astype(np.float64, copy=False),
        "total_xsec_weight": total_xsec_weight,
        "flux_id": np.full(n_events, "unspecified_flux", dtype=object),
        "generator": np.full(n_events, "unknown", dtype=object),
        "generator_tune": np.full(n_events, "unknown", dtype=object),
    }
    if remnant_fields:
        for key in (
            "remnant_present",
            "remnant_A",
            "remnant_Z",
            "remnant_N",
            "remnant_ground_mass",
            "remnant_p3",
            "remnant_excitation",
        ):
            if key in remnant_fields:
                events[key] = np.asarray(remnant_fields[key])
    return EventData(events=events, particles=particles, source_metadata=[])


def load_h5_arrays(h5_path: str | Path) -> dict:
    _ensure_repo_on_path()
    from nutmeg.data.h5_contract import read_h5_contract
    from nutmeg.mockexp.event_table import _check_supported_h5_contract, _p4_from_p3

    path = Path(h5_path)
    with h5py.File(path, "r") as handle:
        split = [k for k in ("train", "val", "test") if k in handle][0]
    info = read_h5_contract(path, split=split)
    _check_supported_h5_contract(info, allow_legacy=False)
    with h5py.File(path, "r") as handle:
        g = handle[split]
        initial_pdg = np.asarray(g["initial_pdg"][:], dtype=np.int64)
        n_events = int(initial_pdg.shape[0])
        initial_mask = (
            np.asarray(g["initial_mask"][:], dtype=np.bool_)
            if "initial_mask" in g
            else np.ones(initial_pdg.shape, dtype=np.bool_)
        )
        initial_p4 = (
            np.asarray(g["initial_p4"][:], dtype=np.float64)
            if "initial_p4" in g
            else np.zeros((*initial_pdg.shape, 4), dtype=np.float64)
        )
        final_pdg = np.asarray(g["final_pdg"][:], dtype=np.int64)
        final_mask = np.asarray(g["final_mask"][:], dtype=np.bool_)
        if "final_p4" in g:
            final_p4 = np.asarray(g["final_p4"][:], dtype=np.float64)
        else:
            final_p4 = _p4_from_p3(final_pdg, np.asarray(g["final_p3"][:], dtype=np.float64))
        inst_mass = (
            np.asarray(g["final_instance_mass_GeV"][:], dtype=np.float64)
            if "final_instance_mass_GeV" in g
            else None
        )
        meta = g.get("metadata")
        w = (
            np.asarray(meta["wght"][:], dtype=np.float64).reshape(n_events)
            if (meta is not None and "wght" in meta)
            else np.ones(n_events, dtype=np.float64)
        )
        total_xsec = (
            np.asarray(meta["XSec"][:], dtype=np.float64).reshape(n_events)
            if (meta is not None and "XSec" in meta)
            else np.full(n_events, np.nan, dtype=np.float64)
        )
        remnant_fields = {}
        for key in (
            "remnant_present",
            "remnant_A",
            "remnant_Z",
            "remnant_N",
            "remnant_ground_mass",
            "remnant_p3",
            "remnant_excitation",
        ):
            if key in g:
                remnant_fields[key] = np.asarray(g[key][:])
    return dict(
        split=split,
        initial_pdg=initial_pdg,
        initial_mask=initial_mask,
        initial_p4=initial_p4,
        final_pdg=final_pdg,
        final_mask=final_mask,
        final_p4=final_p4,
        final_instance_mass_GeV=inst_mass,
        w=w,
        total_xsec_weight=total_xsec,
        remnant_fields=remnant_fields,
    )


def draws_to_arrays(draw_records: list[dict], *, check_dup: bool = True) -> tuple[dict, dict]:
    """Convert evgen93 draw dicts (loaded or in-memory) directly to H5-equivalent arrays."""
    parts = []
    lab_for_dup = []
    mask_for_dup = []
    stats = dict(files=len(draw_records), rows=0, draws_total=0, failed=0, kept=0, remnant_is_nucleus=0.0)
    for x in draw_records:
        D, N, M = x["mask_model"].shape
        pdg = x["pdg_model"].reshape(D * N, M).numpy()
        mask = x["mask_model"].reshape(D * N, M).numpy()
        p4_f32 = x["lab_model"].reshape(D * N, M, 4).numpy()
        ip = x["initial_p4_model"].reshape(D * N, 2, 4).numpy()
        keep = ~x["fail_model"].reshape(D * N).numpy()
        stats["rows"] += int(N)
        stats["draws_total"] += int(D * N)
        stats["failed"] += int((~keep).sum())
        if check_dup:
            lab_for_dup.append(p4_f32[keep])
            mask_for_dup.append(mask[keep])
        parts.append((pdg[keep], mask[keep], p4_f32[keep].astype(np.float64), ip[keep]))

    if check_dup:
        dup_res = dup_gate_check(lab_for_dup, mask_for_dup)
        stats["dup93"] = dup_res
        if not dup_res["passed"]:
            raise RuntimeError(f"fast_score95 FAILED distinct-event gate: {dup_res}")

    M = max(p[0].shape[1] for p in parts)

    def padm(a, val=0):
        sh = list(a.shape)
        sh[1] = M - a.shape[1]
        return a if sh[1] == 0 else np.concatenate([a, np.full(sh, val, dtype=a.dtype)], 1)

    pdg = np.concatenate([padm(p[0]) for p in parts])
    mask = np.concatenate([padm(p[1], False) for p in parts])
    p4 = np.concatenate([padm(p[2]) for p in parts])
    ip = np.concatenate([p[3] for p in parts]).astype(np.float32)
    fpdg, fmask, fp4_f32, rem = split_remnant(pdg, mask, p4)
    n = len(fpdg)
    stats["kept"] = int(n)
    stats["remnant_is_nucleus"] = float(rem["remnant_present"].mean())
    arrays = dict(
        split="train",
        initial_pdg=np.tile(INIT_PDG, (n, 1)),
        initial_mask=np.ones((n, 2), dtype=np.bool_),
        initial_p4=ip.astype(np.float64),
        final_pdg=fpdg,
        final_mask=fmask,
        final_p4=fp4_f32.astype(np.float64),
        final_p4_f32=fp4_f32,
        initial_p4_f32=ip,
        final_instance_mass_GeV=None,
        w=np.ones(n, dtype=np.float64),
        total_xsec_weight=np.full(n, np.nan, dtype=np.float64),
        remnant_fields=rem,
    )
    return arrays, stats


def compute_obs82_obs95(arrays: dict) -> tuple[dict, dict, dict]:
    """Exact single-pass implementation of obs82s.py (x3) and obs95.py (j95 + ev)."""
    E_raw = arrays["initial_p4"][:, 0, 0].astype(np.float64, copy=False)
    w = arrays["w"].astype(np.float64, copy=False)
    pdg = arrays["final_pdg"]
    msk = arrays["final_mask"]
    p4 = arrays["final_p4"].astype(np.float64, copy=False)
    n_ev = len(E_raw)
    ar = np.arange(n_ev)

    Ef = p4[..., 0]
    p2 = (p4[..., 1:] ** 2).sum(-1)
    pf = np.sqrt(p2)
    m2 = Ef ** 2 - p2
    if arrays.get("final_instance_mass_GeV") is not None:
        mass = arrays["final_instance_mass_GeV"].astype(np.float64, copy=False)
    else:
        mass = np.sqrt(np.clip(m2, 0.0, None))
    chk = np.abs(np.sqrt(np.clip(m2, 0.0, None)) - mass)[msk & (np.abs(pdg) < 3000)]
    if chk.size:
        assert np.median(chk) < 2e-3, ("p4 convention", float(np.median(chk)))

    apdg = np.abs(pdg)
    ismu = (pdg == 13) & msk
    cc = ismu.any(1)
    imu = ismu.argmax(1)
    Emu = Ef[ar, imu]
    pmu = pf[ar, imu]
    pzmu = p4[ar, imu, 3]
    cth = np.where(pmu > 0, pzmu / np.maximum(pmu, 1e-12), 1.0)

    # --- obs82s (x3) ---
    pic82 = (apdg == 211) & msk
    pi0 = (pdg == 111) & msk
    prot82 = (pdg == 2212) & msk
    neut = (pdg == 2112) & msk
    npic82, npi0 = pic82.sum(1), pi0.sum(1)
    npr82, nne = prot82.sum(1), neut.sum(1)
    ke = np.clip(Ef - mass, 0.0, None)
    em_or_k = (
        pic82
        | pi0
        | ((pdg == 22) & msk)
        | ((apdg == 11) & msk)
        | (((apdg == 321) | (apdg == 311) | (pdg == 130) | (pdg == 310)) & msk)
    )
    vis = (np.where(prot82, ke, 0.0) + np.where(em_or_k, Ef, 0.0)).sum(1)
    Ecal = Emu + vis
    Eqe = (MP ** 2 - (MN - EB) ** 2 - MMU ** 2 + 2 * (MN - EB) * Emu) / np.maximum(
        2 * (MN - EB - Emu + pmu * cth), 1e-9
    )
    y = 1.0 - Emu / E_raw
    nke = np.where(neut, ke, 0.0).sum(1) / E_raw
    cc0pi82 = cc & (npic82 == 0) & (npi0 == 0)
    cc1pic82 = cc & (npic82 == 1) & (npi0 == 0)
    ppi_lead = np.where(pic82, pf, -1.0).max(1)
    ppi0_lead = np.where(pi0, pf, -1.0).max(1)

    rows82 = []

    def add(name, sel, val, edges):
        rows82.append((name, sel, val, np.asarray(edges, float)))

    for lo, hi in ((0.2, 1), (1, 3), (3, 9)):
        b = (E_raw >= lo) & (E_raw < hi)
        add(f"cc0pi Erec-QE bias | E {lo}-{hi}", cc0pi82 & b, (Eqe - E_raw) / E_raw, np.linspace(-0.6, 0.4, 11))
        add(f"cc Ecal bias | E {lo}-{hi}", cc & b, (Ecal - E_raw) / E_raw, np.linspace(-0.5, 0.0, 11))
        add(f"cc y | E {lo}-{hi}", cc & b, y, np.linspace(0, 1, 9))
        add(f"cc1pi pion p | E {lo}-{hi}", cc1pic82 & b, ppi_lead, [0, 0.15, 0.25, 0.35, 0.5, 0.7, 1.0, 2.0])
        add(f"cc charged-pion count | E {lo}-{hi}", cc & b, np.minimum(npic82, 3), [-0.5, 0.5, 1.5, 2.5, 3.5])
    add("cc charged-pion count", cc, np.minimum(npic82, 3), [-0.5, 0.5, 1.5, 2.5, 3.5])
    add("cc pi0 count", cc, np.minimum(npi0, 2), [-0.5, 0.5, 1.5, 2.5])
    add("cc1pi proton count", cc1pic82, np.minimum(npr82, 3), [-0.5, 0.5, 1.5, 2.5, 3.5])
    add("cc 1pi0 pi0 p", cc & (npi0 == 1) & (npic82 == 0), ppi0_lead, [0, 0.15, 0.25, 0.35, 0.5, 0.7, 1.0, 2.0])
    add(
        "cc multi-pion leading pi p",
        cc & (npic82 + npi0 >= 2),
        np.maximum(ppi_lead, ppi0_lead),
        [0, 0.2, 0.4, 0.6, 0.9, 1.4, 2.5, 6.0],
    )
    add("cc0pi neutron count", cc0pi82, np.minimum(nne, 3), [-0.5, 0.5, 1.5, 2.5, 3.5])
    add("cc neutron KE fraction", cc, nke, [0, 0.005, 0.02, 0.05, 0.1, 0.2, 1.0])
    add("cc Ecal bias", cc, (Ecal - E_raw) / E_raw, np.linspace(-0.5, 0.0, 11))

    hmat82 = np.full((n_ev, len(rows82)), -1, np.int32)
    off, ids82, nb82, meas82 = 0, [], [], []
    for j, (name, sel, val, ed) in enumerate(rows82):
        k = np.searchsorted(ed, val, side="right") - 1
        ok = sel & (k >= 0) & (k < len(ed) - 1) & np.isfinite(val)
        hmat82[ok, j] = off + k[ok]
        ids82.append(name)
        nb82.append(len(ed) - 1)
        meas82 += [j] * (len(ed) - 1)
        off += len(ed) - 1
    x3 = dict(h77=hmat82, meas_ids=np.array(ids82), n_bins=np.array(nb82), meas=np.array(meas82), n=n_ev)

    # --- obs95 (j95 + ev) ---
    omega = np.where(cc, E_raw - Emu, np.nan)
    pic95 = pic82 & (pf > 0.07)
    prot95 = prot82 & (pf > 0.30)
    npic95, npr95 = pic95.sum(1), prot95.sum(1)
    pseudo = ((pdg == 999990010) & msk).any(1)
    cc0pi95 = cc & (npic95 == 0) & (npi0 == 0)
    OM = np.array([0.0, 0.05, 0.1, 0.2, 0.35, 0.6, 1.0, np.inf])
    kom = np.clip(np.searchsorted(OM, omega, side="right") - 1, 0, len(OM) - 2)
    ip = np.where(prot95, pf, -1.0).argmax(1)
    dpt = np.hypot(p4[ar, imu, 1] + p4[ar, ip, 1], p4[ar, imu, 2] + p4[ar, ip, 2])
    DP = np.array([0.0, 0.1, 0.2, 0.35, 0.6, np.inf])
    kdp = np.clip(np.searchsorted(DP, dpt, side="right") - 1, 0, len(DP) - 2)
    rows95 = [
        ("cc0pi Np x omega", cc0pi95 & np.isfinite(omega) & (omega >= 0), np.minimum(npr95, 3) * 7 + kom, 28),
        (
            "cc Npi Npi0 Np Nn",
            cc,
            ((np.minimum(npic95, 2) * 2 + np.minimum(npi0, 1)) * 3 + np.minimum(npr95, 2)) * 3 + np.minimum(nne, 2),
            54,
        ),
        ("cc0pi1p omega x dpT", cc0pi95 & (npr95 == 1) & np.isfinite(omega) & (omega >= 0), kom * 5 + kdp, 35),
    ]
    hmat95 = np.full((n_ev, len(rows95)), -1, np.int32)
    off95, ids95, nb95, meas95 = 0, [], [], []
    for j, (name, sel, k, nb) in enumerate(rows95):
        ok = sel & (k >= 0) & (k < nb)
        hmat95[ok, j] = off95 + k[ok]
        ids95.append(name)
        nb95.append(nb)
        meas95 += [j] * nb
        off95 += nb
    j95 = dict(h77=hmat95, meas_ids=np.array(ids95), n_bins=np.array(nb95), meas=np.array(meas95), n=n_ev)
    # Match obs95.py saving E as float32 and score95.py reading it back as float64
    ev = dict(E=E_raw.astype(np.float32), w=w, cc=cc, pseudo=pseudo, n=n_ev)
    return x3, j95, ev


def compile_mock_suites(
    arrays: dict,
    suite_dirs: tuple[str, str],
    *,
    use_vectorized: bool = True,
) -> dict[str, dict]:
    _ensure_repo_on_path()
    from nutmeg.mockexp import selections
    try:
        from nutmeg.mockexp import vectorized_selections
    except ImportError:
        import importlib.util
        vs_path = Path(os.environ.get("REPO93", "${NUTMEG_WORK_DIR:-.}/repo")) / "nutmeg/mockexp/vectorized_selections.py"
        spec = importlib.util.spec_from_file_location("nutmeg.mockexp.vectorized_selections", vs_path)
        vectorized_selections = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(vectorized_selections)
    from nutmeg.uq import calibration as CAL

    OPTS = CAL.CalibrationOptions(
        steps=600,
        lr=0.05,
        kl_strength=0.01,
        l2_strength=1e-4,
        log_weight_clip=3.0,
        unsupported_bin_policy="warn",
        preserve_initial_mass="none",
    )
    data = _build_event_data(
        initial_pdg=arrays["initial_pdg"],
        initial_mask=arrays["initial_mask"],
        initial_p4=arrays["initial_p4"],
        final_pdg=arrays["final_pdg"],
        final_mask=arrays["final_mask"],
        final_p4=arrays["final_p4"],
        event_weight=arrays["w"],
        total_xsec_weight=arrays.get("total_xsec_weight"),
        remnant_fields=arrays.get("remnant_fields"),
        sample_id="inc77",
    )
    summary_cache = {}
    summary_fn = (
        vectorized_selections.compute_event_summary_vectorized
        if use_vectorized
        else selections.compute_event_summary
    )
    orig_cal_fn = CAL.compute_event_summary
    CAL.compute_event_summary = summary_fn
    out = {}
    try:
        n = int(len(data.events["event_id"]))
        for su, sdir in zip(("mx1", "cmp"), suite_dirs):
            targets = CAL.load_measurement_targets(
                Path(sdir),
                splits=("train", "validation", "holdout"),
                include_patterns=("*",),
                exclude_patterns=(),
                include_normalization_kinds=("shape",),
            )
            h = np.full((n, len(targets)), -1, dtype=np.int32)
            T_list, meas_list, ids, nb_list, off_list, sw_list = [], [], [], [], [], []
            offset = 0
            for j, (spec, target_values) in enumerate(targets):
                if spec.normalization.kind == "ratio":
                    continue
                summary = CAL._summary_for_spec(data, spec, summary_cache)
                sample_mask = CAL.filter_sample_projectile_target_flux(data, replace(spec, truth_sample_id=None))
                selected = sample_mask & CAL.build_selection_mask(data, summary, spec.support)
                observables = [CAL.compute_observable(data, summary, obs.name) for obs in spec.observables]
                edges = [np.asarray(obs.bins, dtype=np.float64) for obs in spec.observables]
                bin_index, valid_mask, n_bins = CAL._event_bin_indices(observables, edges, selected)
                target, effective_kind = CAL._effective_target(target_values, spec.normalization.kind, OPTS)
                assert effective_kind == "shape", spec.measurement_id
                assert int(target.size) == n_bins, (spec.measurement_id, target.size, n_bins)
                proposal_entries = np.bincount(bin_index[valid_mask], minlength=n_bins).astype(np.int64)
                unsupported = np.flatnonzero((target > 0.0) & (proposal_entries == 0)).astype(int).tolist()
                initial_details = CAL.unsupported_bin_details(spec, edges, target, proposal_entries, unsupported)
                target, _ = CAL.apply_unsupported_bin_policy(
                    spec,
                    edges,
                    target,
                    proposal_entries,
                    initial_details,
                    effective_kind=effective_kind,
                    policy=OPTS.unsupported_bin_policy,
                )
                h[valid_mask, j] = (offset + bin_index[valid_mask]).astype(np.int32)
                T_list.append(target)
                meas_list.append(np.full(n_bins, j))
                ids.append(spec.measurement_id)
                nb_list.append(n_bins)
                off_list.append(offset)
                sw_list.append(float(spec.weight))
                offset += n_bins
            out[su] = dict(
                h77=h,
                target=np.concatenate(T_list),
                meas=np.concatenate(meas_list),
                meas_ids=np.array(ids),
                n_bins=np.array(nb_list),
                offsets=np.array(off_list),
                spec_weight=np.array(sw_list),
                n=n,
            )
    finally:
        CAL.compute_event_summary = orig_cal_fn
    return out


def score_from_columns(
    cols: dict[str, dict],
    ev: dict,
    *,
    truth: str,
    window: str,
    out_npz: str | Path,
    targets_dir: str | Path,
    model_label: str,
    no_pin: bool = False,
    fast_vcl: bool = True,
) -> dict:
    TD = str(targets_dir)
    E = ev["E"].astype(np.float64)
    w0 = ev["w"].astype(np.float64)
    cc = ev["cc"].astype(np.bool_)
    ps = ev["pseudo"].astype(np.bool_)

    tz = {su: np.load(f"{TD}/T_{truth}__{window}_{su}.npz") for su in SUITES}
    wins = tz["mx1"]["window"]
    sel = np.zeros(len(E), bool)
    for lo, hi in wins:
        sel |= (E >= lo) & (E < hi)
    sel &= ~ps & (w0 > 0)

    tev = [np.load(p) for p in sorted(glob.glob(f"{TD}/../feat/T_{truth}_*_ev.npz"))]
    Et = np.concatenate([z["E"] for z in tev]).astype(np.float64)
    wt = np.concatenate([z["w"] for z in tev])
    ct = np.concatenate([z["cc"] for z in tev]) & ~np.concatenate([z["pseudo"] for z in tev])
    lo_, hi_ = float(wins.min()), float(wins.max())
    edg = np.arange(lo_, hi_ + 1e-9, 0.05)
    qT = np.histogram(Et[ct], edg, weights=wt[ct])[0]
    qM = np.histogram(E[sel & cc], edg, weights=w0[sel & cc])[0]
    if no_pin:
        u = np.where(qM > 0, 1.0, 0.0)
    else:
        u = np.where(qM > 0, (qT / qT.sum()) / np.maximum(qM / qM.sum(), 1e-300), 0.0)
    k_bin = np.clip(np.searchsorted(edg, E, side="right") - 1, 0, len(u) - 1)
    w = np.where(sel, w0 * u[k_bin], 0.0)
    ess_u = float(w.sum() ** 2 / (w ** 2).sum() / (w0[sel].sum() ** 2 / (w0[sel] ** 2).sum()))
    _, cid = np.unique(E, return_inverse=True)
    n_cl = int(cid.max()) + 1 if len(cid) else 0

    res, offs, F = {}, [], 0
    w_pos = w > 0
    for su in SUITES:
        z, T = cols[su], tz[su]
        h = z["h77"].astype(np.int64, copy=False)
        nb, of = T["n_bins"].astype(int), T["offsets"].astype(int)
        sh = np.zeros(int(nb.sum()), dtype=np.float64)
        vcl = np.zeros(int(nb.sum()), dtype=np.float64)
        l1 = np.full(len(nb), np.nan, dtype=np.float64)
        for j in range(len(nb)):
            ok = (h[:, j] >= 0) & w_pos
            if not ok.any():
                continue
            loc = h[ok, j] - of[j]
            ww = w[ok]
            W = float(ww.sum())
            if W <= 0.0:
                continue
            t = np.bincount(loc, weights=ww, minlength=nb[j]) / W
            sh[of[j] : of[j] + nb[j]] = t
            if fast_vcl:
                c_ok = cid[ok]
                W_cb = np.bincount(c_ok * nb[j] + loc, weights=ww, minlength=n_cl * nb[j]).reshape(n_cl, nb[j])
                W_c = W_cb.sum(axis=1, keepdims=True)
                Uc = W_cb - W_c * t[None, :]
            else:
                A_loc = np.zeros((int(ok.sum()), nb[j]))
                A_loc[np.arange(int(ok.sum())), loc] = 1.0
                U = (A_loc - t) * ww[:, None]
                Uc = np.zeros((n_cl, nb[j]))
                np.add.at(Uc, cid[ok], U)
            vcl[of[j] : of[j] + nb[j]] = (Uc ** 2).sum(0) / (W ** 2)
            if T["target"][of[j] : of[j] + nb[j]].sum() > 0:
                l1[j] = np.abs(t - T["target"][of[j] : of[j] + nb[j]]).sum()
        res[su] = dict(shares=sh, target=T["target"], var_cl=vcl, row_l1=l1, ids=T["meas_ids"], n_bins=nb)
        offs.append(F)
        F += int(nb.sum())

    ri, ci, NMt, meas_all, pis = [], [], 0, [], []
    for su, o in zip(SUITES, offs):
        h = cols[su]["h77"].astype(np.int64, copy=False)
        T = tz[su]
        of = T["offsets"].astype(int)
        nb = T["n_bins"].astype(int)
        for j in range(h.shape[1]):
            ok = np.flatnonzero((h[:, j] >= 0) & w_pos)
            ri += [ok, ok]
            ci += [o + h[ok, j] - of[j], np.full(len(ok), F + NMt, dtype=np.int64)]
            meas_all.append(np.full(nb[j], NMt))
            NMt += 1
        pis.append(res[su]["shares"])
    meas_all = np.concatenate(meas_all)
    pi = np.concatenate(pis)
    ri = np.concatenate(ri)
    ci = np.concatenate(ci)
    A = sp.csr_matrix((np.ones(len(ri)), (ri, ci)), shape=(len(E), F + NMt))
    M = (A.T @ A.multiply((w / w.sum())[:, None])).toarray()
    Pr = np.diag(M)[F + meas_all]
    G = np.zeros((F + NMt, F))
    f_idx = np.arange(F)
    good = Pr > 0
    G[f_idx[good], f_idx[good]] = 1.0 / Pr[good]
    G[F + meas_all[good], f_idx[good]] = -pi[good] / Pr[good]
    K = G.T @ M @ G

    out_path = Path(out_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = str(out_path) + ".tmp.npz"
    np.savez_compressed(
        tmp_path,
        K=(K + K.T) / 2,
        offsets=np.array(offs),
        suites=np.array(SUITES),
        ess_u=ess_u,
        window=wins,
        window_name=window,
        truth=truth,
        model=str(model_label),
        **{f"{su}_{k}": v for su, d in res.items() for k, v in d.items()},
    )
    os.replace(tmp_path, out_path)
    summary = dict(
        truth=truth,
        window=window,
        events=int(sel.sum()),
        ess_u=round(ess_u, 3),
        mean_row_l1={
            su: (round(float(np.nanmean(d["row_l1"])), 4) if np.isfinite(d["row_l1"]).any() else None)
            for su, d in res.items()
        },
    )
    return summary


def score_arrays(
    arrays: dict,
    *,
    truth: str,
    window: str,
    out_npz: str | Path,
    targets_dir: str | Path,
    suite_dirs: tuple[str, str],
    model_label: str,
    no_pin: bool = False,
    use_vectorized: bool = True,
    fast_vcl: bool = True,
    feat_cache: str | Path | None = None,
) -> tuple[dict, dict]:
    timings = {}
    t0 = time.perf_counter()
    x3, j95, ev = compute_obs82_obs95(arrays)
    t1 = time.perf_counter()
    timings["obs82_obs95_s"] = round(t1 - t0, 3)

    mock = compile_mock_suites(arrays, suite_dirs, use_vectorized=use_vectorized)
    t2 = time.perf_counter()
    timings["mock_suites_s"] = round(t2 - t1, 3)

    cols = {"mx1": mock["mx1"], "cmp": mock["cmp"], "x3": x3, "j95": j95}
    if feat_cache:
        cache_dir = Path(feat_cache)
        cache_dir.mkdir(parents=True, exist_ok=True)
        base = os.path.basename(str(model_label))
        for su in SUITES:
            np.savez(cache_dir / f"{base}_{su}.npz", **cols[su])
        np.savez(cache_dir / f"{base}_ev.npz", **ev)

    summary = score_from_columns(
        cols,
        ev,
        truth=truth,
        window=window,
        out_npz=out_npz,
        targets_dir=targets_dir,
        model_label=model_label,
        no_pin=no_pin,
        fast_vcl=fast_vcl,
    )
    t3 = time.perf_counter()
    timings["reduce_and_save_s"] = round(t3 - t2, 3)
    return summary, timings


def _parse_args(argv):
    ap = argparse.ArgumentParser(description="Single-pass fast Test 95 scorer")
    ap.add_argument("positional", nargs="*", help="Drop-in mode: MODEL_H5 TRUTH WINDOW OUT_NPZ")
    ap.add_argument("--draws", nargs="+", help="Direct .pt draw files from evgen93 / fast_evgen93")
    ap.add_argument("--truth", default=None)
    ap.add_argument("--window", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--model-label", default=None)
    ap.add_argument(
        "--targets",
        default="${NUTMEG_WORK_DIR:-.}/runs/zprime_front_e/fz/targets",
    )
    ap.add_argument(
        "--suites",
        default="${NUTMEG_WORK_DIR:-.}/runs/test95_coverage_prep/suites/mx1,"
        "${NUTMEG_WORK_DIR:-.}/runs/test95_coverage_prep/suites/cmp",
    )
    ap.add_argument("--inc77", default=None, help="Accepted for CLI drop-in compatibility; unused.")
    ap.add_argument("--feat-cache", default=None)
    ap.add_argument("--write-h5", default=None, help="Optional H5 export when scoring directly from --draws")
    ap.add_argument("--no-pin", action="store_true")
    ap.add_argument("--no-dup-gate", action="store_true")
    ap.add_argument("--no-vectorized-selections", action="store_true")
    ap.add_argument("--timing-out", default=None)
    return ap.parse_args(argv)


def main(argv=None):
    t_start = time.perf_counter()
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    use_vec = (not args.no_vectorized_selections) and (os.environ.get("FAST_SCORE95_VECTORIZED", "1") != "0")
    fast_vcl = os.environ.get("FAST_SCORE95_FAST_VCL", "1") != "0"
    suite_dirs = tuple(args.suites.split(","))
    assert len(suite_dirs) == 2, f"Expected 2 suites (mx1,cmp), got {suite_dirs}"

    timings = {}
    if args.draws:
        import torch

        assert args.truth and args.window and args.out, "--draws mode requires --truth, --window, --out"
        t0 = time.perf_counter()
        records = [torch.load(p, map_location="cpu", weights_only=False) for p in args.draws]
        t1 = time.perf_counter()
        arrays, draw_stats = draws_to_arrays(records, check_dup=not args.no_dup_gate)
        t2 = time.perf_counter()
        timings["load_pt_s"] = round(t1 - t0, 3)
        timings["assemble_and_dup_s"] = round(t2 - t1, 3)
        if args.write_h5:
            _ensure_repo_on_path()
            from nutmeg.data.h5_writer import (
                tensor_table_to_h5_arrays,
                write_generated_h5_shard,
            )

            table = dict(
                final_pdg=arrays["final_pdg"],
                final_mask=arrays["final_mask"],
                final_p4=arrays["final_p4_f32"],
                **arrays["remnant_fields"],
            )
            h5_arr = tensor_table_to_h5_arrays(
                table,
                initial_pdg=arrays["initial_pdg"],
                initial_p4=arrays["initial_p4_f32"],
                initial_mask=arrays["initial_mask"],
            )
            write_generated_h5_shard(args.write_h5, h5_arr, split="train", overwrite=True)
            timings["write_h5_s"] = round(time.perf_counter() - t2, 3)
        model_label = args.model_label or args.write_h5 or args.draws[0]
        truth, window, out_npz = args.truth, args.window, args.out
    else:
        assert len(args.positional) == 4, "Expected MODEL_H5 TRUTH WINDOW OUT_NPZ"
        h5_path, truth, window, out_npz = args.positional
        t0 = time.perf_counter()
        arrays = load_h5_arrays(h5_path)
        timings["load_h5_s"] = round(time.perf_counter() - t0, 3)
        model_label = args.model_label or h5_path
        draw_stats = None

    summary, score_timings = score_arrays(
        arrays,
        truth=truth,
        window=window,
        out_npz=out_npz,
        targets_dir=args.targets,
        suite_dirs=suite_dirs,
        model_label=model_label,
        no_pin=args.no_pin,
        use_vectorized=use_vec,
        fast_vcl=fast_vcl,
        feat_cache=args.feat_cache,
    )
    timings.update(score_timings)
    timings["total_s"] = round(time.perf_counter() - t_start, 3)
    if args.timing_out:
        payload = dict(timings=timings, summary=summary, draw_stats=draw_stats)
        Path(args.timing_out).write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
