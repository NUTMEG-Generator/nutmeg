#!/usr/bin/env python3
"""Read, inspect conservation, and plot a 4-panel summary from a NUTMEG HDF5 file.

Usage:
    python examples/read_and_plot_h5.py \
        --input numu_ar40_events.h5 \
        --out events_summary.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect and plot a NUTMEG HDF5 event file.")
    parser.add_argument("--input", type=Path, required=True, help="Path to a NUTMEG .h5 shard.")
    parser.add_argument("--split", default=None, help="HDF5 split group (defaults to 'train' if present).")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("nutmeg_h5_summary.png"),
        help="Output PNG figure path (default: nutmeg_h5_summary.png).",
    )
    args = parser.parse_args()

    with h5py.File(args.input, "r") as handle:
        candidate_splits = ("train", "val", "test", "audit")
        if args.split is not None:
            split = args.split
        else:
            split = next((k for k in candidate_splits if k in handle), next(iter(handle.keys())))
        g = handle[split]

        init_pdg = g["initial_pdg"][:]
        init_p4 = g["initial_p4"][:].astype(np.float64)
        final_pdg = g["final_pdg"][:]
        final_p4 = g["final_p4"][:].astype(np.float64)
        final_mask = g["final_mask"][:]

        rem_present = g["remnant_present"][:] if "remnant_present" in g else np.zeros(len(init_p4), dtype=bool)
        rem_p4 = g["remnant_p4"][:].astype(np.float64) if "remnant_p4" in g else np.zeros((len(init_p4), 4))
        rem_a = g["remnant_A"][:] if "remnant_A" in g else np.zeros(len(init_p4), dtype=np.int64)
        rem_z = g["remnant_Z"][:] if "remnant_Z" in g else np.zeros(len(init_p4), dtype=np.int64)
        stored_res = g["p4_residual"][:].astype(np.float64) if "p4_residual" in g else None

    n_events = len(init_p4)
    e_nu = init_p4[:, 0, 0]

    # Separate CC charged-lepton events vs NC neutrino events
    is_charged_lep = np.isin(np.abs(final_pdg), (11, 13, 15)) & final_mask
    has_lep = is_charged_lep.any(axis=1)
    p3_norm = np.linalg.norm(final_p4[..., 1:4], axis=-1)
    lep_p = np.where(is_charged_lep, p3_norm, -1.0).max(axis=1)[has_lep]

    # Ordinary particle multiplicity (backward-compatible if legacy file contains |PDG| >= 1e9 in final_pdg)
    ordinary_mask = final_mask & (np.abs(final_pdg) < 1_000_000_000)
    multiplicity = ordinary_mask.sum(axis=1)

    # 4-momentum conservation check
    p_init_tot = init_p4.sum(axis=1)
    p_final_tot = (final_p4 * final_mask[..., None]).sum(axis=1) + rem_p4
    dp_f32_norm = np.linalg.norm(p_final_tot - p_init_tot, axis=1)

    print(f"File              : {args.input} (split=/{split}, events={n_events})")
    print(f"Beam/Target PDG   : {int(init_pdg[0, 0])} on {int(init_pdg[0, 1])}")
    print(f"CC fraction       : {int(has_lep.sum())}/{n_events} ({100.0 * has_lep.mean():.1f}%)")
    print(f"E_nu [GeV]        : min={e_nu.min():.3f}, median={np.median(e_nu):.3f}, max={e_nu.max():.3f}")
    if len(lep_p) > 0:
        print(f"|p_lep| [GeV/c]   : median={np.median(lep_p):.3f}, mean={lep_p.mean():.3f}, max={lep_p.max():.3f}")
    print(f"Multiplicity      : min={int(multiplicity.min())}, median={np.median(multiplicity):.1f}, max={int(multiplicity.max())}")
    if np.any(rem_present):
        print(
            f"Remnant present   : {int(rem_present.sum())}/{n_events} "
            f"(median A={np.median(rem_a[rem_present]):.0f}, Z={np.median(rem_z[rem_present]):.0f})"
        )
    print(f"H5 float32 ||dP|| : median={np.median(dp_f32_norm):.3e}, max={dp_f32_norm.max():.3e} GeV")
    if stored_res is not None:
        print(f"Stored p4_res max : {np.linalg.norm(stored_res, axis=1).max():.3e} GeV")

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.0), dpi=140)
    fig.suptitle(f"NUTMEG HDF5 Summary — {args.input.name} (N={n_events})", fontsize=13, fontweight="bold")

    ax = axes[0, 0]
    ax.hist(e_nu, bins=20, color="#2b6cb0", edgecolor="white", alpha=0.88)
    ax.axvline(np.median(e_nu), color="#1a365d", linestyle="--", label=f"Median {np.median(e_nu):.2f} GeV")
    ax.set_xlabel(r"Incoming $E_\nu$ [GeV]")
    ax.set_ylabel("Events")
    ax.set_title("1. Incoming Neutrino Energy")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)

    ax = axes[0, 1]
    if len(lep_p) > 0:
        ax.hist(lep_p, bins=20, color="#2f855a", edgecolor="white", alpha=0.88)
        ax.axvline(np.median(lep_p), color="#1c4532", linestyle="--", label=f"Median {np.median(lep_p):.2f} GeV/c")
        ax.legend(fontsize=8.5)
    ax.set_xlabel(r"Leading Charged Lepton $|\mathbf{p}_\ell|$ [GeV/$c$]")
    ax.set_ylabel("Events")
    ax.set_title(f"2. Leading Charged Lepton ({int(has_lep.sum())}/{n_events} CC)")
    ax.grid(alpha=0.25)

    ax = axes[1, 0]
    m_min, m_max = int(multiplicity.min()), int(multiplicity.max())
    ax.hist(multiplicity, bins=np.arange(m_min - 0.5, m_max + 1.5, 1.0), color="#805ad5", edgecolor="white", alpha=0.88)
    ax.axvline(np.median(multiplicity), color="#44337a", linestyle="--", label=f"Median {np.median(multiplicity):.1f}")
    ax.set_xlabel("Ordinary Final-State Particle Multiplicity")
    ax.set_ylabel("Events")
    ax.set_title("3. Final-State Multiplicity (Excl. Remnant)")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)

    ax = axes[1, 1]
    ax.hist(dp_f32_norm * 1e6, bins=20, color="#c53030", edgecolor="white", alpha=0.88)
    ax.axvline(dp_f32_norm.max() * 1e6, color="#742a2a", linestyle=":", label=f"Max {dp_f32_norm.max():.2e} GeV")
    ax.set_xlabel(r"On-Disk float32 Closure $|\Delta P_{\mathrm{lab}}|_2$ [$10^{-6}$ GeV]")
    ax.set_ylabel("Events")
    ax.set_title("4. 4-Momentum Conservation Residual")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    print(f"Saved plot        : {args.out}")


if __name__ == "__main__":
    main()
