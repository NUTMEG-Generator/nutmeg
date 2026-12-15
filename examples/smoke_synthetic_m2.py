#!/usr/bin/env python3
"""Offline CPU smoke test verifying NUTMEG M2, Born theory, and UQ components.

Runs in a few seconds on macOS or Linux with no external checkpoints or data.
"""
from __future__ import annotations

import numpy as np
import torch

import nutmeg
from nutmeg.cli.banner import print_banner
from nutmeg.data.particle_registry import default_particle_registry_v2
from nutmeg.m2.channels import CHANNELS, NUISANCE_CHANNELS, TARGET_INFO, channel_support
from nutmeg.m2.composition import RateHeadM2
from nutmeg.theory.born_basis import BornFreeMultiChannel

try:
    from nutmeg.uq.bounds import compute_rank_aware_t1_shrinkage
except ModuleNotFoundError:
    from nutmeg.uq.t1_bounds import compute_rank_aware_t1_shrinkage


def main() -> None:
    print_banner()
    print(f"NUTMEG {nutmeg.__version__} offline verification\n")

    # 1. Verify 545-particle PDG v2 registry and 18 default channels
    registry = default_particle_registry_v2()
    assert len(registry.records) == 545
    assert len(NUISANCE_CHANNELS) == 18
    ar40_sup = channel_support("nu14_Ar40")
    print(
        f"[1/4] Registry & channels OK: {len(registry.records)} PDG entries, "
        f"{len(CHANNELS)} registered channels, nu14_Ar40 target mass = {TARGET_INFO[1000180400].mass:.4f} GeV "
        f"(s in [{ar40_sup['s_lo']:.1f}, {ar40_sup['s_hi']:.1f}] GeV^2)"
    )

    # 2. Verify RateHeadM2 forward pass & log-spline evaluation across 0.11-50 GeV
    torch.manual_seed(0)
    rate_head = RateHeadM2(d=64, rate_knots=8, e_lo=0.11, e_hi=50.0)
    h1 = torch.randn(4, 64)
    delta_log_i, knot_offsets = rate_head(h1)
    assert delta_log_i.shape == (4,) and knot_offsets.shape == (4, 7)
    assert torch.isfinite(delta_log_i).all() and torch.isfinite(knot_offsets).all()
    print(
        f"[2/4] RateHeadM2 forward OK: delta_log_I={tuple(delta_log_i.shape)}, "
        f"knots={tuple(knot_offsets.shape)}, finite=True"
    )

    # 3. Verify Born soft-theory operator on synthetic kinematic events
    rng = np.random.default_rng(42)
    n_ev = 2000
    e_nu = rng.uniform(0.5, 4.0, size=n_ev)
    omega = rng.uniform(0.1, np.minimum(0.8 * e_nu, 1.5))
    q_mag = omega + rng.uniform(0.05, 0.8, size=n_ev)
    born = BornFreeMultiChannel(e_nu, q_mag, omega, proj_pdg=14, target_A=40, n_min=20.0)
    diag = born.diagnose(torch.ones(n_ev, dtype=torch.float64))
    assert isinstance(diag, dict)
    print(f"[3/4] Born theory operator OK: diagnosed keys={sorted(diag.keys())[:5]}")

    # 4. Verify T1 x T2 rank-aware shrinkage estimator
    e_white = rng.normal(size=(15, 6))
    shrink = compute_rank_aware_t1_shrinkage(e_white=e_white)
    assert 0.0 <= shrink.eta1_eff <= 1.0
    print(
        f"[4/4] UQ rank-aware shrinkage OK: eta1_eff={shrink.eta1_eff:.4f}, "
        f"tau0_eff={shrink.tau0_eff:.4f}, n_eff={shrink.n_eff:.2f}, r_eff={shrink.r_eff:.2f}"
    )

    print("\nAll offline NUTMEG checks passed.")


if __name__ == "__main__":
    main()
