# Experimental + Nuclear-Model Uncertainty Quantification

NUTMEG provides a unified uncertainty quantification framework (`nutmeg.uq`) that combines **nuclear-model (structural) uncertainty** learned across diverse neutrino-generator priors with **experimental measurement & fit uncertainty** (statistical, flux, detector, and cross-section systematics) when adapting the generator to data.

> **Terminology note:** In low-level module names and JSON keys inside `nutmeg.uq`, *nuclear-model (structural) uncertainty* is abbreviated `T1` and *experimental data/fit uncertainty* is abbreviated `T2`. For the high-level experimental adaptation workflow, start with [`docs/experimental_adaptation.md`](experimental_adaptation.md).

Registered default profiles live in:
- [`configs/uq_eval_defaults.json`](../configs/uq_eval_defaults.json) (`uq-eval-fast-v1`)
- [`configs/uq_solver_defaults.json`](../configs/uq_solver_defaults.json) (`uq-solver-fast-v1`)

---

## Core Components (`nutmeg.uq`)

1. **Formula-Free 112D Universal Tangent Basis & JVP Releases (`jvp_release.py`, `universal_tangent_probes.py`):**
   - `TangentBasisV112` constructs a `112D = 16 z' + 32 C + 64 K` basis (`univ_exp_enu_rff`) without hand-crafted kinematic formulas, capturing quasi-elastic, MEC, resonance, and DIS variations while remaining backward-compatible with legacy 80D bundles.
   - `UQReleaseBundle` packages central predictions, tangent Jacobians, prior covariances, held-in family weights, and OOD diagnostics into portable release artifacts.
2. **Unified V2.5 $\mathrm{T1} \times \mathrm{T2}$ Bounds & OOD Gating (`t1_bounds.py`):**
   - Pure-shape physics blocks (`W_phys`), per-block debiased hybrid covariance scaling, Kish `N_eff` / `r_eff` rank-aware shrinkage (`rank_aware_neff`), exact leave-one-out ($\le 5\%$ FWER Bonferroni) gate, and exposure-invariant frozen-reference nuisance-projected OOD gating (`projector_mode="explicit_j_nuis"`).
3. **Woodbury Profiling & Gauss–Newton Solvers (`woodbury.py`, `fast_drivers.py`, `fast_gn93.py`):**
   - Low-rank Woodbury covariance profiling (`woodbury_nonlin_lowrank4` when explicit detector Jacobians are available, or `build_opaque_woodbury_from_split` for opaque splits).
   - RMS-fixed LoRA adaptation (`expanded_v2` profile, `SC_LORA_RMS_FIX=1`) and radial hypersphere shell prior (`--z-prior-mode shell`) to prevent radial cavity drift during experimental tuning.
4. **Absolute Rate + Shape & Shared Flux Systematics (`rate_flux.py`, `joint_rate_shape.py`):**
   - `BLogSplineRateModel` (`blogspline_k5_matern32`) with exact gauge locking (`lock_norm_offset=True`) for normalized shape-only measurements, `BNBSharedFluxBasis`, and partitioned Woodbury same-beamline transfer covariances.
5. **Fisher-Whitened Priors & Cross-Nucleus Transfer (`priors.py`, `cross_nucleus_joint.py`, `external_ch_experiments.py`):**
   - Global (`simplex_kernel_energy`) and local (`bma_mog_k200`, `wphys_local_k200`) Bayesian Model Averaging priors with Fisher-whitened $z'$ embeddings (`scripts/extract_m2_multichan_zmap_fisher.py`), enabling calibrated zero-retraining transfer from $^{40}\mathrm{Ar}$ measurements (e.g. MicroBooNE) to $\mathrm{CH}$ detectors (e.g. T2K ND280 and MINERvA).
6. **Runtime Soft-Theory Adaptation Guardrails (`theory_adaptation.py`):**
   - Conservative `R10_full` broadband `[0.15, 6.0] GeV` multi-channel Born-basis theory hook during Stage-2/3 adaptation (opt out with `--theory-recipe none`).

---

## Verifying UQ Defaults & Running a Pipeline

```bash
# Check registered UQ eval & solver defaults
nutmeg check-defaults uq eval --print-profile
nutmeg check-defaults uq solver --print-profile

# Inspect UQ JVP release pipeline options
nutmeg uq --help
```
