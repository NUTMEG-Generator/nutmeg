# NUTMEG Model Releases & Versioning

## Where Releases Live

- **Code:** [GitHub (`NUTMEG-Generator/nutmeg`)](https://github.com/NUTMEG-Generator/nutmeg) with semantic version tags (`v0.1.0`, …).
- **Pretrained weights & UQ release bundles:** [Hugging Face Hub (`NUTMEG-Generator`)](https://huggingface.co/NUTMEG-Generator).
- **Citable snapshots:** Zenodo DOIs linked to tagged GitHub Releases.

A **software version** identifies code; a **model revision** (Hugging Face repo ID + commit hash/tag) identifies the exact weights, `worlds.json` registry, energy support, and calibration artifacts needed to reproduce event draws.

---

## Planned Model Releases

1. **`NUTMEG-Generator/nutmeg-m2-50gev`** *(flagship foundation model, `step=80,000` EMA)*
   - Multi-channel M2 (`k_backbone=base`, `slot_cap=120`, `qmax=60.0`), energy support `0.11–50.0 GeV`
   - 18 neutrino–nucleus channels ($\nu_\mu, \bar{\nu}_\mu, \nu_e, \bar{\nu}_e$ on $^{40}\mathrm{Ar}$, $^{12}\mathrm{C}$, $^{16}\mathrm{O}$, $p$, $n$)
   - 16-world $z'$ embedding across GENIE, NuWro, NEUT, and GiBUU priors, native 16-knot total cross-section `RateHeadM2` (`direct_log_sigma_over_e`), and Born `T1` theory regularization
   - Includes sanitized UQ prior artifacts (`uq/zmap_fisher.npz`, `uq/world_rates_bnb.npz`)
2. **`NUTMEG-Generator/nutmeg-m2-microboone-tune`** *(experimental tune & 112D UQ bundle, unified `0.11–50.0 GeV` `QMAX=60` base)*
   - Adapted with `R10_full` theory regularization to published MicroBooNE BNB $^{40}\mathrm{Ar}$ cross-section measurements (`arXiv:2402.19216`, `arXiv:2609.40237`)
   - Ships both `p2_bma_lora` (`model.pt`, LoRA-merged EMA default + standalone `lora_adapter_r10_bma.pt`) and `p2_bma_full` (`model_r10_bma_full.pt`, full-weight EMA)
   - Accompanied by 112D universal tangent JVP `UQReleaseBundle` packs (`jvp_release_112d.npz` + `uq_central_events_lora.npz` and `jvp_release_112d_full.npz` + `uq_central_events_full.npz`) and Track 2 covariance bundles (`uq/track2_uq_bundle_r10_bma_{lora,full}.npz`) for pure-CPU $\mathrm{T1} \times \mathrm{T2}$ uncertainty propagation and zero-retraining cross-nucleus transfer

Example sampling commands:

```bash
nutmeg sample \
  --model NUTMEG-Generator/nutmeg-m2-50gev \
  --channel nu14_Ar40 \
  --events 25000 \
  --energy-min 0.2 \
  --energy-max 10.0 \
  --out samples_50gev.h5

# MicroBooNE-tuned default (R10_full + p2_bma_lora EMA-merged; auto-selects adapted z_cent)
nutmeg sample \
  --model NUTMEG-Generator/nutmeg-m2-microboone-tune \
  --channel nu14_Ar40 \
  --events 25000 \
  --energy-min 0.2 \
  --energy-max 5.0 \
  --out samples_microboone_lora.h5

# MicroBooNE full-weight arm (R10_full + p2_bma_full EMA)
nutmeg sample \
  --model NUTMEG-Generator/nutmeg-m2-microboone-tune \
  --filename model_r10_bma_full.pt \
  --channel nu14_Ar40 \
  --events 25000 \
  --energy-min 0.2 \
  --energy-max 5.0 \
  --out samples_microboone_full.h5
```

---

## Model Release Checklist

Every released physics checkpoint on Hugging Face Hub includes:
- EMA inference weights (`.pt` / `.safetensors`) and SHA-256 digest
- Matching `worlds.json` channel & world registry and resolved model contract (`slot_cap`, `rate_knots`, `e_lo`, `e_hi`, `k_backbone`)
- Compatible NUTMEG software version tag
- Full Model Card documenting: training priors and tunes, projectile/target channels, energy support and exclusions, event-weight and normalization semantics, physics validation summary (distinguishing generator closure from experimental comparisons), known limitations, and license/citation terms
- One verified, copy-pasteable `nutmeg sample` command tested in a fresh installation
