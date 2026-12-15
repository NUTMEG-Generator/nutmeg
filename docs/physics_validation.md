# Physics Validation Suite

Every NUTMEG model release is validated end-to-end by drawing fresh events with **EMA weights** at **temperature $T=1.0$** and comparing generated distributions against held-out truth shards across channels, topologies, and generator worlds.

---

## Running Multi-Channel Physics Validation

```bash
nutmeg validate \
  --model /path/to/model.pt \
  --data-dir /path/to/m2_shards \
  --out-dir ./validation_out \
  --channels nu14_Ar40,nu-14_Ar40,nu12_Ar40,nu14_C12,nu-12_O16,nu14_p
```

(`--checkpoint` is also accepted as an alias for `--model`.)

For a comprehensive multi-world, multi-channel sweep (`--stage generate`, `--stage report`, `--stage summarize`):

```bash
nutmeg validate-matrix --help
```

---

## What Is Checked & Produced

Every validation run audits and records:

1. **Exact conservation & physical validity (`summary.json`):**
   - `valid_frac`: fraction of finite, on-shell, physically valid events (target: `1.0000`)
   - `ledger_exact_frac`: fraction of events conserving $(Q, B, L_e, L_\mu)$ exactly (target: `1.0000`)
   - `max|ΔP_lab|` and `max|ΔP_cm|`: maximum lab-frame and center-of-mass four-momentum residual (typically $\lesssim 10^{-13}\text{ GeV}$)
2. **Kinematics, topologies, and rates (`master_plots.pdf`):**
   - Executive scorecard across all validated channels and generator worlds
   - Outgoing lepton momentum, angle, $Q^2$, $W$, energy transfer $\omega$, Bjorken $x$, inelasticity $y$, hadronic multiplicities, leading/subleading proton and pion spectra, transverse kinematic imbalance (TKI: $\delta p_T, \delta \alpha_T, \delta \phi_T$), and nuclear remnant $(A', Z', E_{\mathrm{ex}})$
   - Finite-sample uncertainty bars on truth references and explicit truth/generated event counts on every PDF page
3. **Fine-structure invariant-mass checks (`nutmeg.evaluation.fine_structure`):**
   - Evaluates narrow resonance windows (e.g. $\pi^0 \to \gamma\gamma$, $\Delta \to N\pi$, $\eta \to \gamma\gamma$) as pure evaluation-only diagnostics.
4. **Machine-readable sidecars (`plot_data/`):**
   - `plot_data/manifest.csv` plus per-plot CSV tables emitted in exact sync with `master_plots.pdf` so downstream analysis scripts can inspect every binned histogram programmatically.
   - By default `master_plots.pdf` is built as a compact vector PDF; pass `--keep-pngs` to additionally save standalone per-page PNG images.
