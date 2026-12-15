#!/usr/bin/env python3
"""Quick-start example: load a NUTMEG model, sample events, score log_prob & cross_section, and export.

Usage:
    python examples/quickstart_sample.py \
        --model NUTMEG-Generator/nutmeg-m2-50gev \
        --channel nu14_Ar40 \
        --events 2000 \
        --out numu_ar40_demo.h5
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import nutmeg


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample and score neutrino-nucleus events with NUTMEG.")
    parser.add_argument(
        "--model",
        default="NUTMEG-Generator/nutmeg-m2-50gev",
        help="Hugging Face repo ID or local checkpoint path.",
    )
    parser.add_argument("--channel", default="nu14_Ar40", help="Interaction channel (default: nu14_Ar40).")
    parser.add_argument("--world", default=None, help="Generator world index, tune substring, 'adapted', or 'centroid'.")
    parser.add_argument("--events", type=int, default=2000, help="Number of events to generate.")
    parser.add_argument("--energy-min", type=float, default=0.2, help="Minimum incoming E_nu (GeV).")
    parser.add_argument("--energy-max", type=float, default=5.0, help="Maximum incoming E_nu (GeV).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--out", default=None, help="Optional .h5 or .npz output path.")
    args = parser.parse_args()

    print(f"Loading NUTMEG model: {args.model}")
    gen = nutmeg.load(args.model, seed=args.seed)

    print(f"Sampling {args.events} {args.channel} events in [{args.energy_min}, {args.energy_max}] GeV...")
    events = nutmeg.sample(
        gen,
        channel=args.channel,
        n_events=args.events,
        energy_min=args.energy_min,
        energy_max=args.energy_max,
        world=args.world,
        seed=args.seed,
    )
    print(
        f"Conservation check: valid={events.n_valid}/{events.n_events} "
        f"({100.0 * events.valid_frac:.2f}%), max |dP_lab| = {events.max_dp_lab_gev:.3e} GeV"
    )

    # Exact total cross section at 1.0 GeV (10^-38 cm^2 / target)
    if getattr(gen.c, "rate_head", None) is not None:
        sigma_1gev = float(nutmeg.cross_section(gen, channel=args.channel, energy_gev=1.0, world=args.world))
        print(f"Total cross section at 1.0 GeV: {sigma_1gev:.4f} x 10^-38 cm^2 / target")

    # Exact per-event log-likelihood on the first 32 events
    if len(events) > 0:
        sub_dict = {k: (v[:32] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == len(events) else v) for k, v in events.to_dict().items()}
        lp = nutmeg.log_prob(gen, sub_dict, channel=args.channel, world=args.world)
        print(f"Mean exact per-event log_prob (first {len(lp)} events): {float(lp.mean()):.3f} nats")

    obs = events.observables()
    lep_p = obs["lepton_p"]
    finite_lep = lep_p[np.isfinite(lep_p)]
    if len(finite_lep) > 0:
        print(f"Outgoing lepton momentum: median = {np.median(finite_lep):.3f} GeV, mean = {np.mean(finite_lep):.3f} GeV")

    if args.out:
        out_p = Path(args.out)
        if out_p.suffix.lower() == ".h5":
            events.to_h5(out_p)
        else:
            events.to_npz(out_p)
        print(f"Wrote sampled events to {out_p}")


if __name__ == "__main__":
    main()
