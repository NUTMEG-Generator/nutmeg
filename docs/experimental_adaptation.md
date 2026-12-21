# Adapting NUTMEG to Experimental Data Releases

A central capability of **NUTMEG** is adapting a pretrained multi-channel neural event generator directly to published or collaboration-internal neutrino cross-section measurements — with calibrated uncertainties that combine **experimental (statistical + systematic)** and **nuclear-model (structural)** uncertainties, and transfer cleanly across observables, nuclei, and beamlines.

---

## 1. Built-In Experimental Releases

NUTMEG includes standardized loaders for published neutrino–nucleus cross-section releases under `data/experimental/`:

| Release ID | Experiment & Measurement | Target | Channel | Status |
| :--- | :--- | :--- | :--- | :--- |
| `t2k_nd280_cc0pi_stv` | T2K ND280 $\nu_\mu\,\mathrm{CC}0\pi+\ge 1p$ STV (PRD 98, 032003) | Hydrocarbon ($\mathrm{CH}$) | `nu14_C12` | Bundled in full |
| `minerva_le_cc0pi_stv` | MINERvA LE $\nu_\mu\,\mathrm{CC}0\pi+\ge 1p$ STV (PRL 121 / PRD 101) | Hydrocarbon ($\mathrm{CH}$) | `nu14_C12` | Bundled in full |
| `microboone_cc0pi_np` | MicroBooNE BNB $\nu_\mu\,\mathrm{CC}0\pi N_p$ (`arXiv:2609.40237`) | Liquid Argon ($^{40}\mathrm{Ar}$) | `nu14_Ar40` | Operator + flux bundled (add `DataRelease.root`) |
| `microboone_cc_incl` | MicroBooNE BNB $\nu_\mu$ CC-inclusive $0p/Np$ (PRD 110, 013006) | Liquid Argon ($^{40}\mathrm{Ar}$) | `nu14_Ar40` | Flux + bins bundled (add `cov.txt` & `ac.txt`) |

List and inspect releases from the CLI:

```bash
nutmeg adapt list-releases
nutmeg adapt inspect-release t2k_nd280_cc0pi_stv
nutmeg adapt inspect-release minerva_le_cc0pi_stv
```

Run a fast, self-contained CPU demonstration (no checkpoint download required):

```bash
nutmeg adapt demo --release t2k_nd280_cc0pi_stv
```

---

## 2. Adapting a Pretrained Model via CLI

Once a pretrained checkpoint is available locally or on [Hugging Face](https://huggingface.co/NUTMEG-Generator), adapt it directly to an experimental release in one command:

```bash
nutmeg adapt run \
  --model NUTMEG-Generator/nutmeg-m2-50gev \
  --release microboone_cc0pi_np \
  --holdout-release t2k_nd280_cc0pi_stv \
  --holdout-release minerva_le_cc0pi_stv \
  --mode lora \
  --n-events 32768 \
  --steps 10 \
  --out-dir ./adapted_microboone
```

### Adaptation Modes

- **`zero-shot`**: Evaluate the unadapted foundation model against the experimental flux and covariance without modifying parameters.
- **`latent`**: Move along NUTMEG's continuous physics-model latent manifold plus a smooth energy-dependent cross-section normalization spline. Fast and strongly regularized by the multi-generator prior.
- **`lora`** *(recommended)*: Jointly adapt the latent coordinate, cross-section spline, and RMS-normalized low-rank adapters (LoRA) across composition and kinematics layers, then merge weights cleanly into a standalone inference checkpoint (`adapted_model.pt`).
- **`full`**: Full-parameter fine-tuning under KL anchoring and physics-consistency guardrails.

Outputs written to `--out-dir`:
- `adapted_model.pt` — Standalone adapted checkpoint ready for `nutmeg sample`. In `lora` mode this requires `merge_lora_on_save=True` (the default). With `merge_lora_on_save=False` the file keeps the unmerged base weights, so sample from the foundation checkpoint with `--lora-adapter lora_adapter.pt` instead.
- `adaptation_summary.json` — Pre/post $\chi^2 / \mathrm{ndf}$, scale factors, and blind holdout transfer scores.

---

## 3. Joint Multi-Experiment & Cross-Nucleus Fits

NUTMEG's statistical engine (`nutmeg.uq` and `nutmeg.experiments`) handles both:

- **Same-beamline joint fits** (e.g., MicroBooNE CC0$\pi N_p$ + MicroBooNE CC-inclusive on BNB): shares a single beamline flux nuisance parameter without double-counting flux uncertainty.
- **Cross-beamline / cross-nucleus fits** (e.g., MicroBooNE $^{40}\mathrm{Ar}$ + T2K $\mathrm{CH}$ predicting blind MINERvA $\mathrm{CH}$): enforces zero cross-beamline flux correlation while sharing the underlying nuclear interaction model and propagating calibrated nuclear-model + experimental uncertainties.

---

## 4. Adapting to Your Own Experimental Release (Python API)

Any experiment (SBND, ICARUS, DUNE ND, NOvA, Hyper-K, etc.) can plug in its own measurement with [`CustomExperimentalRelease`](../nutmeg/adapt/releases.py):

```python
import numpy as np
import nutmeg
from nutmeg import AdaptationConfig, CustomExperimentalRelease

def my_observable_fn(events, weights=None):
    # Map sampled final-state particles (final_pdg, final_p4, final_mask)
    # to your experiment's differential cross-section bins.
    mu_p = np.linalg.norm(events["final_p4"][:, 0, 1:4], axis=-1)
    hist, _ = np.histogram(mu_p, bins=[0.2, 0.5, 1.0, 2.0, 5.0], weights=weights)
    return hist.astype(np.float64) / max(len(mu_p), 1)

my_release = CustomExperimentalRelease(
    name="my_experiment_cc0pi",
    channel="nu14_Ar40",
    beamline="my_beamline",
    data=np.array([0.42, 0.85, 0.61, 0.19]),
    covariance=np.diag([0.04, 0.07, 0.05, 0.02]) ** 2,
    flux_e_lo=np.array([0.2, 0.5, 1.0, 2.0]),
    flux_e_hi=np.array([0.5, 1.0, 2.0, 5.0]),
    flux_weights=np.array([0.20, 0.40, 0.30, 0.10]),
    observable_fn=my_observable_fn,
    units="10^-38 cm^2 / GeV / Ar40",
)

result = nutmeg.adapt(
    "NUTMEG-Generator/nutmeg-m2-50gev",
    my_release,
    config=AdaptationConfig(mode="lora", n_events=16384, steps=8),
    out_dir="./adapted_my_experiment",
)
print(result.summary_dict())
```

See [`examples/adapt_to_experiment.py`](../examples/adapt_to_experiment.py) for a complete runnable script that works immediately offline on macOS and Linux.
