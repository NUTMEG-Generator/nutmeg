# NUTMEG Downstream UQ Benchmarks

Standalone downstream physics and out-of-distribution (OOD) uncertainty-quantification benchmarks built on top of `nutmeg.uq` (`UQReleaseBundle`, `T1 x T2` rank-aware covariance shrinkage, shared-beamline flux transfer) and `nutmeg.experiments`. These modules live outside the distributed `nutmeg` wheel so benchmark harnesses stay lightweight and decoupled from the core package.

## Benchmarks

### 1. ND -> FD Oscillation & $E_\nu^{\mathrm{rec}}$-Bias Benchmark (`benchmarks.oscillation_nd_fd`)

Propagates Near-Detector (ND) constrained cross-section and flux uncertainties from a pure-CPU `UQReleaseBundle` into Far-Detector (FD) oscillated reconstructed-energy spectra and frequentist oscillation-parameter fits $(\Delta m^2_{32}, \sin^2\theta_{23}, \delta_{\mathrm{CP}})$:

- **Physics & reconstruction:** Exact 2-flavor vacuum and 3-flavor PMNS + constant-density matter oscillation probabilities, event-level calorimetric reconstruction for DUNE-like ($L = 1300\ \mathrm{km}$, ${}^{40}\mathrm{Ar}$, missing neutron energy and binding offset) and CC0$\pi$ QE kinematic reconstruction for T2K-like ($L = 295\ \mathrm{km}$, $\mathrm{CH}/{}^{16}\mathrm{O}$), strictly excluding $9\text{--}10\ \mathrm{GeV}$ incoming neutrino energies ($E_\nu < 9.0\ \mathrm{GeV}$).
- **Four UQ propagation arms:** Unadapted base (`base_unadapted`), ND-adapted $T_2$-only (`nd_adapted_t2_only`), standalone $T_1 \times T_2$ (`mode_a_t1xt2`), and shared-beamline flux-cancelled $T_1 \times T_2$ (`mode_b_t1xt2`).
- **Metrics:** Asimov closure, 2D profile-likelihood contours, Gauss-Newton best-fit extraction, 68% / 90% frequentist toy coverage, 1D/2D Winkler scores, and $\delta_{\mathrm{CP}}$ sensitivity scans across held-out truth generators.

Inspect CLI options:

```bash
python -m benchmarks.oscillation_nd_fd --help
```

Run a self-contained CPU synthetic smoke benchmark (no external checkpoints or datasets required):

```bash
python -m benchmarks.oscillation_nd_fd --synthetic --smoke --experiment both --out-dir /tmp/nutmeg_osc_smoke
```

Replay a standalone `UQReleaseBundle` `.npz` on CPU:

```bash
python -m benchmarks.oscillation_nd_fd \
  --uq-release-bundle /path/to/uq_release_bundle.npz \
  --experiment dune_like \
  --include-nue-appearance \
  --out-dir /tmp/nutmeg_osc_replay
```

### 2. True-OOD Held-Out Generator Evaluator (`benchmarks.ood_holdout_eval`)

Evaluates strictly held-out unseen neutrino event generators (`G18_10a_hf_qel` on $\nu_\mu\text{--}{}^{40}\mathrm{Ar}$, `NEUT 5.9.2` and `NuWro 25.11.1` on MINERvA LE FHC $\mathrm{CH}$) against adapted models and `UQReleaseBundle` releases:

- **Provenance & support contracts:** Enforces `nutmeg.uq.bounds.assert_ood_generators_strictly_held_out` (fail-closed if no active training worlds are supplied, fail-loud on any OOD world leak) and `filter_energy_support_strict` ($E_\nu < 9.0\ \mathrm{GeV}$).
- **Exposure-invariant OOD gate sweep:** Verifies nuisance-profiled residual projector invariance ($< 10^{-12}$ drift across $0.1\times\text{--}100\times$ exposure scaling), $\delta_{\mathrm{eff}} > 0$ OOD firing, and controlled null false-alarm rate ($\le 4\%$).
- **Frequentist $T_1 \times T_2$ scorecard:** Computes $\mathrm{GL}(d)$-invariant $\chi^2/\mathrm{DoF}$, whitened Gaussian NLL, and 68% / 90% canonical and marginal coverage for Mode A (standalone) and Mode B (same-beamline transfer). Data directories resolve from explicit CLI/API paths or `$NUTMEG_DATA_DIR`.

Inspect CLI options and run the synthetic CPU smoke check:

```bash
python -m benchmarks.ood_holdout_eval --help
python -m benchmarks.ood_holdout_eval --synthetic --smoke
```

## Smoke Tests

Run the fast CPU-only synthetic benchmark test suite:

```bash
pytest -q tests/test_benchmarks_smoke.py
```
