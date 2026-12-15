# Experimental + Nuclear-Model Uncertainty Quantification

NUTMEG provides a unified uncertainty quantification framework (`nutmeg.uq`) that combines **nuclear-model (structural) uncertainty** learned across diverse neutrino-generator priors with **experimental measurement & fit uncertainty** (statistical, flux, detector, and cross-section systematics) when adapting the generator to data.

> **Terminology note:** In low-level module names and JSON keys inside `nutmeg.uq`, *nuclear-model (structural) uncertainty* is abbreviated `T1` and *experimental data/fit uncertainty* is abbreviated `T2`. For the high-level experimental adaptation workflow, start with [`docs/experimental_adaptation.md`](experimental_adaptation.md).

Packaged default profiles live in `nutmeg.configs`:
- [`nutmeg/configs/uq_eval_defaults.json`](../nutmeg/configs/uq_eval_defaults.json) (`uq-eval-fast-v1`)
- [`nutmeg/configs/uq_solver_defaults.json`](../nutmeg/configs/uq_solver_defaults.json) (`uq-solver-fast-v1`)

---

## Core Components (`nutmeg.uq` & `nutmeg.adapt`)

1. **Formula-Free 112D Universal Tangent Basis & JVP Releases (`nutmeg.uq.jvp_release`):**
   - `TangentBasisV112` constructs a `112D = 16 z' + 32 C + 64 K` basis (`univ_exp_enu_rff`) without hand-crafted kinematic formulas, capturing quasi-elastic, MEC, resonance, and DIS variations while remaining 100% load-compatible with legacy 80D bundles.
   - `UQReleaseBundle` packages central predictions, tangent Jacobians, prior covariances, held-in family weights, and OOD diagnostics into portable `.npz` release artifacts (such as `jvp_release_112d.npz` in `NUTMEG-Generator/nutmeg-m2-microboone-tune`) that evaluate arbitrary user observables in `< 0.1 s` on CPU in pure NumPy.
2. **Unified V2.5 $\mathrm{T1} \times \mathrm{T2}$ Bounds & OOD Gating:**
   - Pure-shape physics blocks (`W_phys`), per-block debiased hybrid covariance scaling, Kish `N_eff` / `r_eff` rank-aware shrinkage (`rank_aware_neff`), exact leave-one-out ($\le 5\%$ FWER Bonferroni) gate, and exposure-invariant frozen-reference nuisance-projected OOD gating (`projector_mode="explicit_j_nuis_ref"`).
3. **Woodbury Covariance Profiling & RMS-Fixed LoRA Adaptation:**
   - Equilibrated Cholesky/Woodbury profiling (`Data - Model` residual convention, `woodbury_nonlin_lowrank4` for explicit detector Jacobians and `build_opaque_woodbury_from_split` for opaque splits).
   - Multi-channel Stage-1/2/3 regularized Gauss–Newton adaptation (`nutmeg.adapt`) with RMS-fixed LoRA (`expanded_v2` profile, `SC_LORA_RMS_FIX=1`) and radial hypersphere shell priors (`--z-prior-mode shell`).
4. **Absolute Rate + Shape & Shared Flux Systematics (`nutmeg.uq.rate_flux`):**
   - `BLogSplineRateModel` (`blogspline_k5_matern32`) with exact gauge locking (`lock_norm_offset=True`) for normalized shape-only measurements, `BNBSharedFluxBasis`, and partitioned Woodbury same-beamline transfer covariances.
5. **Fisher-Whitened Priors & Cross-Nucleus Transfer (`nutmeg.uq.priors`, `nutmeg.experiments`):**
   - Global (`simplex_kernel_energy`) and local (`bma_mog_k200`, `wphys_local_k200`) Bayesian Model Averaging priors with Fisher-whitened $z'$ embeddings, enabling calibrated zero-retraining transfer from $^{40}\mathrm{Ar}$ measurements (MicroBooNE) to $\mathrm{CH}$ detectors (T2K ND280 and MINERvA LE).
6. **Runtime Soft-Theory Adaptation Guardrails:**
   - Conservative `R10_full` broadband `[0.15, 6.0] GeV` multi-channel Born-basis theory hook during Stage-2/3 adaptation (opt out with `--theory-recipe none`).

---

## Verifying UQ Defaults & Running a Pipeline

```bash
# Check packaged UQ eval & solver defaults
nutmeg check-defaults uq eval --print-profile
nutmeg check-defaults uq solver --print-profile

# Inspect UQ JVP release pipeline options
nutmeg uq --help
```
