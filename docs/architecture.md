# NUTMEG Architecture (Multi-Channel M2)

NUTMEG generates exclusive neutrino–nucleus and electron–nucleus final states via a **two-stage exact-conservation autoregressive architecture ($C + K$)** conditioned on a continuous 16-dimensional physics-model embedding $z' \in \mathbb{R}^{16}$. Because both the discrete composition stage $C$ and the continuous recoil-cascade kinematics stage $K$ are autoregressive with exact change-of-variables Jacobians, NUTMEG evaluates an **exact, differentiable joint log-likelihood** $\log p_\theta(\text{event} \mid E_\nu, \text{channel}, z') = \log p_C + \log p_K + \log|\det J|$ for every complete event without latent marginalization or ELBO approximations.

---

## 1. Exact-Conservation Decomposition ($C + K$)

Given an incoming channel $(p_{\mathrm{proj}}, A, Z)$, incoming invariant mass-squared $s = m_A^2 + 2 m_A E_\nu$, and model-space coordinate $z'$:

1. **Composition & Rate Model $C$ (`nutmeg.m2.composition`):**
   - Models the incoming-energy distribution $p(s \mid \text{channel}, z')$ with exact closed-form interval truncation (`s_log_interval_mass`) for per-world energy floors.
   - Predicts the **absolute total cross section** $\log \sigma_{\mathrm{tot}}(E_\nu \mid \text{channel}, z')$ via the native log-spline **`RateHeadM2`** (16 knots with `direct_log_sigma_over_e` on `[0.11, 50.0] GeV` in `NUTMEG-Generator/nutmeg-m2-50gev`, with deterministic even/odd B-spline parity sign canonicalization across BLAS/LAPACK backends and strict `has_abs_rate` masking so normalized/flux-weighted banks contribute zero rate gradient while training composition and kinematics normally). The public [`nutmeg.cross_section()`](../nutmeg/api.py) entrypoint (`rate_mode="auto"`) evaluates `RateHeadM2` directly at registered base worlds, honors `adapted_meta["theta_rate"]` (and `BLogSplineRateModel` when present) on adapted checkpoints, and applies hull-stabilized Matérn-3/2 GP interpolation over base worlds for off-hull $z'$ and cross-channel queries (`nutmeg.m2.adapted_rate`).
   - Samples the discrete final-state particle multiset and nuclear remnant $(A', Z')$ autoregressively while enforcing **exact electric charge ($Q$), baryon number ($B$), electron/muon lepton numbers ($L_e, L_\mu$), and kinematic mass-threshold feasibility** at every step via dynamic-programming completion masks (GPU Triton fused reduction with portable CPU fallback).
   - Supports **unrestricted nuclear remnants** (any physically reachable $(A', Z')$ nucleus with AME2020 ground-state masses, as well as complete nuclear breakup and free-nucleon targets $p, n$). `build_unified_open_catalog` preserves the stock $E_\nu = 9.0\text{ GeV}$ $^{40}\mathrm{Ar}$ continuum lower bound on $A' \in [33, 40]$ stock nuclear residuals (`nutmeg_unified_open_catalog_v2`), maintaining exact train–inference remnant-floor parity across $[0.11, 50.0)\text{ GeV}$.

2. **Exact-Closure Kinematics Model $K$ (`nutmeg.m2.kinematics`):**
   - Takes the sampled particle multiset, channel context (`MultiKinematicsContext`), and $z'$ embedding, and generates exact four-momenta in the center-of-mass frame using a **recursive binary-recoil cascade (BRC) chart** backed by a causal transformer (`k_backbone="base"`, ~21.5M parameters, `qmax=60.0 GeV/c`).
   - Canonical closure-slot placement assigns the nuclear remnant (or highest-mass dependent slot) to close total four-momentum analytically, guaranteeing:
     - exact on-shell particle masses,
     - exact lab-frame four-momentum conservation ($\max|\Delta P_{\mathrm{lab}}| \sim 10^{-14}\text{ GeV}$),
     - exact quantum-number ledger closure (`ledger_exact_frac = 1.000`).
   - **Dynamic slot capacity (`nutmeg.m2.slot_cap`):** Supports up to 120 final-state particle slots (`slot_cap=120`) using 128-bit bitmasks, enabling high-multiplicity deep-inelastic scattering up to $E_\nu = 50\text{ GeV}$.

---

## 2. Multi-Channel Coverage & Continuous Model Space ($z'$)

NUTMEG trains jointly over **18 default interaction channels**:
- Projectiles: $\nu_\mu$ (`14`), $\bar{\nu}_\mu$ (`-14`), $\nu_e$ (`12`), $\bar{\nu}_e$ (`-12`) (plus $e^-$ compatibility)
- Targets: $^{40}\mathrm{Ar}$, $^{12}\mathrm{C}$, $^{16}\mathrm{O}$, free proton $p$, free neutron $n$

Different generator families (GENIE tunes, NuWro, NEUT, GiBUU) and systematic dial variations are embedded into a shared $z' \in \mathbb{R}^{16}$ latent space (`ZMap`) regularized by:
- **Observable-only MDS v3 (`nutmeg.m2.zprime_upgrades`):** Aligns pairwise distances in $z'$ with observable kinematic/composition distances across generators while stripping nuisance remnant-mode artifacts.
- **$z'$ convex-mixture supervision:** Mixes pairs of inclusive generator worlds (10% of rows) to keep the manifold smooth between discrete generator anchor points.
- **KV-cached `option3` likelihood (`nutmeg.m2.option3_fast`):** Incorporates CC-only generator banks (such as GiBUU CC) without biasing the inclusive $P(\mathrm{CC})$ ratio.

---

## 3. Born Soft-Theory Constraints (`nutmeg.theory`)

To keep high-energy and out-of-hull extrapolations physically well-behaved, NUTMEG includes analytic soft-theory regularizers (`nutmeg.theory` & `nutmeg.m2.theory_regularizers`):
- **$\mathrm{T1}$ (default):** Analytic Born-basis rate smoothness and positivity-cone regularization (`--theory-penalty-mode t1 --theory-t1-weight 0.05 --theory-t1-extrap-scale 1.55`; opt out with `--theory-penalty-mode none`).
- **$\mathrm{T3\text{-}Extrap}$:** Zero-cost out-of-hull 4-point Born Twin Stencil post-training regularization (`--theory-penalty-mode t1_t3_extrap`) enforcing physical cross-section scaling across high-energy DIS and kinematic extrapolation regimes.

---

## 4. Training Speed Optimizations (`nutmeg.m2.fast`)

The packaged [`nutmeg/configs/m2_train_fast_defaults.json`](../nutmeg/configs/m2_train_fast_defaults.json) profile defines three runtime tiers:
- **`M2_FAST_TIER=exact` (default):** ~2× lossless training speedup and ~27% peak VRAM reduction on NVIDIA A100/H100 GPUs via GPU-resident particle grid caches, compiled causal SDPA $C$ and $K$ blocks, and contiguous flat-gradient buffers overlapping NCCL all-reduce on $K$ with $C$ backward passes in multi-GPU DDP.
- **`M2_FAST_TIER=bf16` (high-energy Leg-2 option):** Selective Tensor-Core BF16 on the $K$ causal transformer trunk (~2.09× speedup and ~36% peak VRAM reduction) while keeping all BRC geometry, charts, small density heads, losses, and EMA updates strictly in FP32/FP64.
- **`M2_FAST_TIER=off`:** Uncompiled FP32/FP64 eager reference execution.

Verify the active training optimization profile at any time with:

```bash
nutmeg check-defaults m2-train --tier exact
nutmeg check-defaults m2-train --tier bf16 --print-env
```
