# NUTMEG Model Releases & Versioning

## Where Releases Live

- **Code:** [GitHub (`NUTMEG-Generator/nutmeg`)](https://github.com/NUTMEG-Generator/nutmeg) with semantic version tags (`v0.1.0`, …).
- **Pretrained weights & UQ release bundles:** [Hugging Face Hub (`NUTMEG-Generator`)](https://huggingface.co/NUTMEG-Generator).
- **Citable snapshots:** Zenodo DOIs linked to tagged GitHub Releases.

A **software version** identifies code; a **model revision** (Hugging Face repo ID + commit hash/tag) identifies the exact weights, `worlds.json` registry, energy support, and calibration artifacts needed to reproduce event draws.

---

## Official v0.1 Model Releases

1. **`NUTMEG-Generator/nutmeg-m2-50gev`** *(flagship 50 GeV multi-channel foundation model, `step=80,000` EMA, `model.pt`)*
   - Multi-channel M2 (`k_backbone=base`, `slot_cap=120`, `qmax=60.0`), energy support `0.11–50.0 GeV` (`9–10 GeV` transition band excluded from training banks)
   - 18 neutrino–nucleus channels ($\nu_\mu, \bar{\nu}_\mu, \nu_e, \bar{\nu}_e$ on $^{40}\mathrm{Ar}$, $^{12}\mathrm{C}$, $^{16}\mathrm{O}$, $p$, $n$)
   - 16-world $z'$ embedding across GENIE (9 worlds), NEUT (3 worlds), NuWro (3 worlds), and GiBUU (1 CC-only world / Fisher holdout), native 16-knot total cross-section `RateHeadM2` (`rate_mode = direct_log_sigma_over_e`), and Born `T1` theory regularization
   - Includes `model.pt`, `worlds.json`, `config.json`, `SHA256SUMS.txt`, and sanitized UQ prior artifacts (`uq/zmap_fisher.npz`, `uq/world_rates_bnb.npz`)
2. **`NUTMEG-Generator/nutmeg-m2-microboone-tune`** *(MicroBooNE $^{40}\mathrm{Ar}$ tune & 112D UQ release, unified `0.11–50.0 GeV` `QMAX=60` base)*
   - Adapted with conservative `R10_full` Born theory regularization to published MicroBooNE BNB $\nu_\mu\text{--}^{40}\mathrm{Ar}$ cross-section measurements (`arXiv:2402.19216`, `arXiv:2609.40237`, `238` DoF, `observable_mode="rate_shape"`)
   - Ships both `r10_full_p2_bma_lora` (`model.pt`, rank-16 `SC_LORA_RMS_FIX=1` LoRA-merged EMA default + standalone `lora_adapter_r10_bma.pt`) and `r10_full_p2_bma_full` (`model_r10_bma_full.pt`, full-weight EMA)
   - Accompanied by 112D universal tangent JVP `UQReleaseBundle` packs (`jvp_release_112d.npz` + `uq_central_events_lora.npz` and `jvp_release_112d_full.npz` + `uq_central_events_full.npz`) and Track 2 Woodbury covariance bundles (`uq/track2_uq_bundle_r10_bma_{lora,full}.npz`) for `< 0.1 s` pure-CPU $\mathrm{T1} \times \mathrm{T2}$ uncertainty propagation and zero-retraining $\mathrm{Ar} \to \mathrm{CH}$ transfer (T2K ND280 & MINERvA LE)

### CLI Sampling Examples

```bash
# Foundation 50 GeV model (EMA weights, unit event weights)
nutmeg sample \
  --model NUTMEG-Generator/nutmeg-m2-50gev \
  --channel nu14_Ar40 \
  --events 25000 \
  --energy-min 0.2 \
  --energy-max 9.0 \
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

### Python API Example

```python
import nutmeg

gen = nutmeg.load("NUTMEG-Generator/nutmeg-m2-50gev")
events = nutmeg.sample(gen, channel="nu14_Ar40", n_events=5000, energy_min=0.2, energy_max=5.0)
lp = nutmeg.log_prob(gen, events)
sigma = nutmeg.cross_section(gen, channel="nu14_Ar40", energy_gev=[0.5, 1.0, 3.0])
events.to_h5("samples_50gev.h5")
```

---

## Model Release Checklist

Every released physics checkpoint on Hugging Face Hub includes:
- EMA inference weights (`model.pt`) and `SHA256SUMS.txt` digest
- Matching `worlds.json` channel & world registry and resolved `config.json` contract (`slot_cap`, `qmax`, `rate_knots`, `rate_mode`, `e_lo`, `e_hi`, `k_backbone`)
- Compatible NUTMEG software version tag
- Full Model Card documenting: training priors and tunes, projectile/target channels, energy support and exclusions, event-weight and normalization semantics, physics validation summary (distinguishing generator closure from experimental comparisons), known limitations, and license/citation terms
- Verified CLI and Python API commands tested in an isolated wheel installation
