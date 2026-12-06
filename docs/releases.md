# NUTMEG Model Releases & Versioning

## Where Releases Live

- **Code:** [GitHub (`NUTMEG-Generator/nutmeg`)](https://github.com/NUTMEG-Generator/nutmeg) with semantic version tags (`v0.1.0`, …).
- **Pretrained weights & UQ release bundles:** [Hugging Face Hub (`NUTMEG-Generator`)](https://huggingface.co/NUTMEG-Generator).
- **Citable snapshots:** Zenodo DOIs linked to tagged GitHub Releases.

A **software version** identifies code; a **model revision** (Hugging Face repo ID + commit hash/tag) identifies the exact weights, `worlds.json` registry, energy support, and calibration artifacts needed to reproduce event draws.

---

## Planned Model Releases

1. **`NUTMEG-Generator/nutmeg-m2-50gev`** *(flagship foundation model, upcoming upon completion of training)*
   - Multi-channel M2 (`k_backbone=base`, `slot_cap=120`), energy support `0.11–50.0 GeV`
   - 18 neutrino–nucleus channels ($\nu_\mu, \bar{\nu}_\mu, \nu_e, \bar{\nu}_e$ on $^{40}\mathrm{Ar}$, $^{12}\mathrm{C}$, $^{16}\mathrm{O}$, $p$, $n$)
   - Multi-world $z'$ embedding across GENIE, NuWro, NEUT, and GiBUU priors, native total cross-section `RateHeadM2`, and Born `T1` + `T3-Extrap` theory regularization
2. **`NUTMEG-Generator/nutmeg-m2-microboone-tune`** *(experimental tune & UQ bundle, upcoming)*
   - Adapted to published MicroBooNE $^{40}\mathrm{Ar}$ cross-section measurements with accompanying 112D universal tangent JVP release bundle for $\mathrm{T1} \times \mathrm{T2}$ uncertainty propagation and zero-retraining cross-nucleus transfer.

---

## Model Release Checklist

Every released physics checkpoint on Hugging Face Hub includes:
- EMA inference weights (`.pt` / `.safetensors`) and SHA-256 digest
- Matching `worlds.json` channel & world registry and resolved model contract (`slot_cap`, `rate_knots`, `e_lo`, `e_hi`, `k_backbone`)
- Compatible NUTMEG software version tag
- Full Model Card documenting: training priors and tunes, projectile/target channels, energy support and exclusions, event-weight and normalization semantics, physics validation summary (distinguishing generator closure from experimental comparisons), known limitations, and license/citation terms
- One verified, copy-pasteable `nutmeg sample` command tested in a fresh installation
