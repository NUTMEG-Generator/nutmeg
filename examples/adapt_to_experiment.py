#!/usr/bin/env python3
"""Runnable example: adapting NUTMEG to published and custom experimental releases.

Runs immediately offline on CPU (macOS or Linux) using the real published T2K ND280
and MINERvA LE cross-section tables bundled in ``data/experimental/``, plus shows
how to define a ``CustomExperimentalRelease`` for any new experiment.
"""
from __future__ import annotations

import numpy as np

from nutmeg.adapt import (
    CustomExperimentalRelease,
    list_builtin_releases,
    load_experimental_release,
    run_offline_adaptation_demo,
)


def main() -> int:
    print("1. Built-in published experimental releases:")
    for info in list_builtin_releases():
        print(f"   - {info.name:<22} | {info.experiment:<28} | {info.channel}")

    print("\n2. Offline adaptation demo on real bundled T2K ND280 & MINERvA LE releases:")
    for rel_name in ("t2k_nd280_cc0pi_stv", "minerva_le_cc0pi_stv"):
        res = run_offline_adaptation_demo(rel_name)
        print(
            f"   - {rel_name}: chi^2/ndof {res.chi2_before / res.ndof:.2f} -> "
            f"{res.chi2_after / res.ndof:.2f} (ndof={res.ndof}, "
            f"mean 1-sigma data-only={res.sigma_fit_only.mean():.4g}, "
            f"total={res.sigma_total.mean():.4g})"
        )

    print("\n3. Constructing a CustomExperimentalRelease for a new detector:")
    custom = CustomExperimentalRelease(
        name="custom_ar40_cc0pi",
        channel="nu14_Ar40",
        beamline="custom_beam",
        data=np.array([0.40, 0.85, 0.60, 0.18]),
        covariance=np.diag([0.04, 0.07, 0.05, 0.02]) ** 2,
        flux_e_lo=np.array([0.2, 0.5, 1.0, 2.0]),
        flux_e_hi=np.array([0.5, 1.0, 2.0, 5.0]),
        flux_weights=np.array([0.20, 0.40, 0.30, 0.10]),
        observable_fn=lambda events, weights=None: np.zeros(4, dtype=np.float64),
        units="10^-38 cm^2 / Ar40",
    )
    loaded_custom = load_experimental_release(custom)
    print(f"   Loaded custom release: {loaded_custom.summary_dict()}")
    print("\nDone. Pass a real checkpoint to `nutmeg adapt run --model ... --release ...` to adapt weights.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
