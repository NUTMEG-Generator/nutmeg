#!/usr/bin/env python3
"""Quick-start example: download a NUTMEG model from Hugging Face and sample events.

Usage:
    python examples/quickstart_sample.py \
        --model NUTMEG-Generator/nutmeg-m2-50gev \
        --channel nu14_Ar40 \
        --events 2000 \
        --out numu_ar40_demo.npz
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from nutmeg.cli.sample import load_m2_generator, sample_events
from nutmeg.evaluation.observables import observables_from_arrays


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample neutrino-nucleus events with NUTMEG.")
    parser.add_argument(
        "--model",
        default="NUTMEG-Generator/nutmeg-m2-50gev",
        help="Hugging Face repo ID or local checkpoint path.",
    )
    parser.add_argument("--channel", default="nu14_Ar40", help="Interaction channel (default: nu14_Ar40).")
    parser.add_argument("--world", default="0", help="Generator world index or tune name.")
    parser.add_argument("--events", type=int, default=2000, help="Number of events to generate.")
    parser.add_argument("--energy-min", type=float, default=0.2, help="Minimum incoming E_nu (GeV).")
    parser.add_argument("--energy-max", type=float, default=5.0, help="Maximum incoming E_nu (GeV).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--out", default=None, help="Optional .npz output path.")
    args = parser.parse_args()

    print(f"Loading NUTMEG model: {args.model}")
    gen = load_m2_generator(args.model, seed=args.seed)

    print(f"Sampling {args.events} {args.channel} events in [{args.energy_min}, {args.energy_max}] GeV...")
    res = sample_events(
        gen,
        channel=args.channel,
        n_events=args.events,
        energy_min=args.energy_min,
        energy_max=args.energy_max,
        world=args.world,
        seed=args.seed,
    )
    print(
        f"Conservation check: valid={res['n_valid']}/{res['n_events']} "
        f"({100.0 * res['valid_frac']:.2f}%), max |dP_lab| = {res['max_dp_lab_gev']:.3e} GeV"
    )

    obs = observables_from_arrays(
        initial_pdg=res["initial_pdg"],
        initial_p4=res["initial_p4"],
        final_pdg=res["final_pdg"],
        final_p4=res["final_p4"],
        final_mask=res["final_mask"],
    )
    lep_p = obs["lepton_p"]
    finite_lep = lep_p[np.isfinite(lep_p)]
    print(f"Outgoing lepton momentum: median = {np.median(finite_lep):.3f} GeV, mean = {np.mean(finite_lep):.3f} GeV")

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_p,
            initial_pdg=res["initial_pdg"],
            initial_p4=res["initial_p4"],
            final_pdg=res["final_pdg"],
            final_p4=res["final_p4"],
            final_mask=res["final_mask"],
        )
        print(f"Wrote sampled events to {out_p}")


if __name__ == "__main__":
    main()
