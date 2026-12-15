<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/banners/nutmeg-banner-dark.png">
    <img src="assets/banners/nutmeg-banner-light.png" width="100%" alt="NUTMEG — A Neural Neutrino Event Generator">
  </picture>
</p>

<h1 align="center">NUTMEG: A Neural Neutrino Event Generator</h1>

<p align="center">
  <a href="#at-a-glance">Showcase</a> ·
  <a href="#key-capabilities">Capabilities</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="https://huggingface.co/NUTMEG-Generator">Models (Hugging Face)</a> ·
  <a href="https://nutmeg-generator.github.io/nutmeg/nutmeg-explorer/">Interactive Explorer</a> ·
  <a href="docs/experimental_adaptation.md">Experimental Adaptation</a> ·
  <a href="docs/cli_guide.md">CLI Guide</a> ·
  <a href="docs/cluster_guides/nersc.md">NERSC &amp; LXPLUS</a>
</p>

**NUTMEG** is a generative deep-learning framework for simulating exclusive neutrino–nucleus and electron–nucleus interactions. Given an incoming neutrino, target nucleus, and energy, NUTMEG samples complete final-state particle lists, four-momenta, recoiling nuclear remnants, and total cross sections with **exact physical conservation** by construction. It evaluates evaluates an **exact, differentiable likelihood** $`\log p_\theta(\text{event} \mid E_\nu, \text{channel}, z')`$ for every complete event (covering both discrete particle composition and continuous four-momenta).

Trained jointly across diverse Monte Carlo neutrino event generators (GENIE, NuWro, NEUT, and GiBUU), NUTMEG learns a unified, continuous physics-model representation that generates events at GPU speeds, supports exact event-level likelihood-ratio reweighting and gradient-based inference, **adapts directly to real experimental cross-section data releases**, generalizes across nuclei and beamlines, and propagates calibrated **experimental and nuclear-model uncertainties** all the way to downstream oscillation analyses.

> **Interactive Explorer:** Trace real sampled events step by step—through `C`'s DP conservation mask, continuous two-body BRC kinematics, and live K91 phase-space sampling—in the **[NUTMEG Event-Flow Explorer](https://nutmeg-generator.github.io/nutmeg/nutmeg-explorer/)**.

---

## Key Capabilities

- **Exact physical conservation by construction:** Enforces electric charge, baryon number, lepton-flavor conservation, on-shell particle masses, and exact four-momentum closure ($\max|\Delta P_{\mathrm{lab}}| < 10^{-13}\text{ GeV}$), including unrestricted recoiling nuclear remnants.
- **Exact, differentiable per-event likelihood:** Unlike diffusion, GAN, or implicit generative models, NUTMEG computes the exact, closed-form, differentiable joint log-likelihood $`\log p_\theta(\text{event} \mid E_\nu, \text{channel}, z') = \log p_C + \log p_K + \log|\det J|`$ for every exclusive final state without variational ELBO approximations — enabling exact event-by-event likelihood-ratio reweighting, analytic Fisher/score uncertainty propagation, and direct gradient-based experimental and theory optimization.
- **Multi-channel & broadband energy coverage:** A single unified model spanning 18 neutrino–nucleus reaction channels ($`\nu_\mu, \bar{\nu}_\mu, \nu_e, \bar{\nu}_e`$ on $^{40}\mathrm{Ar}$, $^{12}\mathrm{C}$, $^{16}\mathrm{O}$, $p$, $n$) from $0.11\text{ GeV}$ to $50\text{ GeV}$ (up to 120 final-state particles per event).
- **Continuous multi-generator latent space & built-in cross sections:** Embeds multiple interaction generators and nuclear-model tunes (GENIE, NuWro, NEUT, GiBUU) into a smooth, physically calibrated latent manifold paired with a native total cross-section head — allowing direct navigation in latent space for smooth generator interpolation, zero-shot transfer to unseen generators, Riemannian geodesic extrapolation, and modular physics surgery.
- **Direct adaptation to experimental data releases:** Fine-tune pretrained checkpoints directly on published or custom differential cross-section measurements (`nutmeg adapt`) via latent-space, parameter-efficient LoRA, or full-weight adaptation — with built-in loaders for **MicroBooNE**, **T2K ND280**, and **MINERvA LE**, plus a simple custom-dataset API for any experiment.
- **Theory-guided adaptation & weak-scattering constraints:** Enforces model-independent scattering physics during both training and experimental adaptation — including Born one-boson-exchange energy scaling, finite-lepton-mass response-tensor positivity, lepton-flavor universality ($\nu_\mu \leftrightarrow \nu_e$), and charge symmetry ($\nu \leftrightarrow \bar{\nu}$) — preventing unphysical drift on narrow-beam fits while improving blind holdout and cross-energy generalization. Penalties are enforced softly allowing the model to learn departures from approximate rules.
- **Calibrated experimental + nuclear-model uncertainties:** Combines experimental statistical and systematic covariances with nuclear-model uncertainty learned across the generator ensemble, enabling reliable uncertainty propagation to unseen observables, cross-nucleus transfers ($^{40}\mathrm{Ar} \to \mathrm{CH}$), and long-baseline oscillation contours without retraining.
- **Generator-to-HDF5 data toolkit & macOS/Linux portability:** CLI tools convert **GENIE GST** and **NUISANCE flat ROOT trees** (NuWro, NEUT, GiBUU, GENIE) into validated HDF5 event shards. Pure-Python wheel installation works out of the box on macOS (CPU) and Linux (CPU & multi-GPU NVIDIA CUDA) with zero `PYTHONPATH` setup.

---

## At a Glance

| 1. Exclusive Kinematics | 2. Cross-Generator Fidelity | 3. Generator Manifold | 4. Latent Navigation |
| :---: | :---: | :---: | :---: |
| [<img src="assets/showcase/01_multichannel_kinematics.png" width="195" alt="Multi-channel exclusive kinematics">](assets/showcase/01_multichannel_kinematics.png) | [<img src="assets/showcase/02_multigenerator_fidelity.png" width="195" alt="Single shared model across diverse generators">](assets/showcase/02_multigenerator_fidelity.png) | [<img src="assets/showcase/03_generator_latent_manifold.png" width="195" alt="Multi-generator latent manifold">](assets/showcase/03_generator_latent_manifold.png) | [<img src="assets/showcase/04_latent_space_navigation.png" width="195" alt="Moving in latent physics space">](assets/showcase/04_latent_space_navigation.png) |

| 5. MicroBooNE Adaptation | 6. Cross-Nucleus Transfer | 7. Oscillation Impact | 8. Theory-Guided Adaptation |
| :---: | :---: | :---: | :---: |
| [<img src="assets/showcase/05_experimental_adaptation_microboone.png" width="195" alt="MicroBooNE experimental adaptation">](assets/showcase/05_experimental_adaptation_microboone.png) | [<img src="assets/showcase/06_cross_experiment_transfer.png" width="195" alt="Cross-nucleus generalization">](assets/showcase/06_cross_experiment_transfer.png) | [<img src="assets/showcase/07_oscillation_uncertainty_coverage.png" width="195" alt="Long-baseline oscillation coverage">](assets/showcase/07_oscillation_uncertainty_coverage.png) | [<img src="assets/showcase/08_theory_constrained_adaptation.png" width="195" alt="Theory-guided adaptation">](assets/showcase/08_theory_constrained_adaptation.png) |

<details open>
<summary><strong>Slide 1 / 8 — Multi-Channel Exclusive Event Fidelity &amp; Narrow Decay Features</strong></summary>

Compared directly against held-out GENIE, NuWro, NEUT, and GiBUU Monte Carlo truth, a single unified NUTMEG model reproduces lepton, hadronic, resonance ($\Delta(1232)$), and transverse kinematic imbalance distributions across neutrino flavors and nuclear targets ($^{40}\mathrm{Ar}$, $^{12}\mathrm{C}$, $^{16}\mathrm{O}$) — as well as razor-sharp narrow features such as the $0.25\text{ MeV}$ $\pi^0 \to \gamma\gamma$ decay line ($400\times$ above continuum) — while satisfying exact energy-momentum and quantum-number conservation on every event.

<p align="center">
  <img src="assets/showcase/01_multichannel_kinematics.png" width="96%" alt="Multi-channel exclusive neutrino-nucleus kinematics">
</p>

</details>

<details open>
<summary><strong>Slide 2 / 8 — Single Shared Model Across Diverse Generators ($\delta p_T$ &amp; Pion Momentum)</strong></summary>

Evaluating the **same shared 21.5M-parameter model** at each generator's 16-dimensional $`z'`$ embedding accurately reproduces a wide range of physics models and nuclear tunes — showcased here across representative GENIE (`hA`, `hN`, `INCL++`, `CRPA21`), NEUT (`5.8 default`, `5.8 DCC`), and NuWro (`25.3`, `19.02 LFG+RPA`) configurations on both $`\nu_\mu`$–$`^{40}\mathrm{Ar}`$ transverse momentum imbalance ($`\delta p_T`$) and $`\bar{\nu}_\mu`$–$`^{12}\mathrm{C}`$ leading pion momentum ($`p_\pi`$) with `KS = 0.003–0.014` across 131,072 held-out events per generator.

<p align="center">
  <img src="assets/showcase/02_multigenerator_fidelity.png" width="96%" alt="Cross-generator fidelity showcase across diverse neutrino event generators">
</p>

</details>

<details>
<summary><strong>Slide 3 / 8 — Continuous Multi-Generator Physics Latent Space (11 Models)</strong></summary>

NUTMEG organizes GENIE tunes, NEUT, NuWro, and GiBUU into a smooth latent manifold whose pairwise Euclidean distances track physical observable divergences across all 55 generator pairs ($r = 0.967$, $\rho = 0.944$).

<p align="center">
  <img src="assets/showcase/03_generator_latent_manifold.png" width="96%" alt="Continuous multi-generator latent space">
</p>

</details>

<details open>
<summary><strong>Slide 4 / 8 — Moving in Latent Physics Space: Interpolation, Zero-Shot Transfer, Extrapolation &amp; Surgery</strong></summary>

Because NUTMEG learns a smooth, calibrated latent manifold paired with an exact per-event likelihood, moving in latent space enables four distinct capabilities: (A) continuous interpolation between generators without dead valleys (tracking exact mixtures within $\pm 0.15\text{ nats/event}$), (B) zero-shot adaptation to a completely unseen generator (held-out GiBUU fitted on 384 $`\nu_\mu`$–$`^{40}\mathrm{Ar}`$ events, transferring blindly across $`\bar{\nu}_\mu`$, $`\nu_e`$, $`^{12}\mathrm{C}`$, and $`^{16}\mathrm{O}`$), (C) Riemannian geodesic extrapolation pushing the QE binding peak from $+30\text{ MeV}$ to $+173\text{ MeV}$ past all 17 training models at $100\%$ validity, and (D) modular physics surgery grafting GiBUU final-state interactions onto GENIE G18\_10a while keeping the QE peak invariant.

<p align="center">
  <img src="assets/showcase/04_latent_space_navigation.png" width="96%" alt="Moving in latent physics space">
</p>

</details>

<details>
<summary><strong>Slide 5 / 8 — Direct Adaptation to Real Experimental Data (MicroBooNE BNB)</strong></summary>

Jointly adapted on MicroBooNE $\mathrm{CC}0\pi N_p$ (`arXiv:2609.40237`) and 1D CC-inclusive (`arXiv:2402.19216`, `238` DoF) with Born consistency constraints and evaluated **blindly** on `520` DoF of MicroBooNE energy-transfer (`E_nu`, `E_avail`, `nu`) and 2D/3D multi-differential releases, NUTMEG cuts blind `520`-DoF $\chi^2 / \mathrm{ndf}$ from `985.7 / 520` (GENIE μB tune) to **`501.4 / 520`** (`0.96/ndf`, `75.2%` / `90.8%` empirical coverage) — and cuts full 14-block correlated $\chi^2 / \mathrm{ndf}$ (`621` DoF) from `1652.8 / 621` to **`628.5 / 621`** (`90.7%` coverage at 90% CL).

<p align="center">
  <img src="assets/showcase/05_experimental_adaptation_microboone.png" width="96%" alt="Direct experimental adaptation on MicroBooNE">
</p>

</details>

<details>
<summary><strong>Slide 6 / 8 — Cross-Nucleus Transfer (Ar → CH) &amp; Out-of-Distribution Coverage</strong></summary>

Evaluated **zero-shot** with no hydrocarbon data in the fit, the MicroBooNE ($^{40}\mathrm{Ar}$)-adapted model transfers directly across nuclei and beamlines onto real MINERvA LE and T2K ND280 $\mathrm{CH}$ measurements (mean $\chi^2 / \mathrm{ndf} = 0.94$ on MINERvA and $0.93$ on T2K with `69.7%` / `91.6%` and `75.0%` / `91.7%` empirical coverage and `0.94–1.00` absolute cross-section rate ratios), and maintains nominal 68% / 90% frequentist coverage across completely unseen neutrino generators (GENIE HF-QEL, NEUT 5.9.2, NuWro 25.11.1).

<p align="center">
  <img src="assets/showcase/06_cross_experiment_transfer.png" width="96%" alt="Cross-nucleus transfer and out-of-distribution coverage">
</p>

</details>

<details>
<summary><strong>Slide 7 / 8 — Downstream Long-Baseline Oscillation Sensitivity &amp; Coverage (DUNE-like)</strong></summary>

In a DUNE-like ($L = 1300\text{ km}$, $^{40}\mathrm{Ar}$) near-to-far detector benchmark across 8 held-out truth generators with exact 2D profile-likelihood contours, data-only near-detector fits severely under-cover ($`\sin^2\theta_{23},\,\Delta m^2_{32}`$) (`8.4%` at 68% CL, `22.9%` at 90% CL), whereas NUTMEG's combined experimental + nuclear-model uncertainty achieves calibrated **`70.1%` / `92.0%`** frequentist 2D coverage.

<p align="center">
  <img src="assets/showcase/07_oscillation_uncertainty_coverage.png" width="96%" alt="DUNE-like oscillation contours and coverage">
</p>

</details>

<details>
<summary><strong>Slide 8 / 8 — Theory-Guided Adaptation (Weak-Scattering Constraints)</strong></summary>

Enforcing differentiable Born one-boson-exchange scaling, finite-lepton-mass response-tensor positivity, lepton-flavor universality ($`\nu_\mu \leftrightarrow \nu_e`$), and charge symmetry ($`\nu \leftrightarrow \bar{\nu}`$) during experimental adaptation cuts symmetry violations by 89–94% (eliminating positivity-cone violations completely with `0 / 12,000` false positives) while **improving** blind MicroBooNE holdout $`\chi^2 / \mathrm{ndf}`$ by `14%` and cross-energy MINERvA → T2K transfer by `32%`.

<p align="center">
  <img src="assets/showcase/08_theory_constrained_adaptation.png" width="96%" alt="Theory-guided adaptation with weak-scattering constraints">
</p>

</details>

---

## Installation

NUTMEG requires **Python 3.11–3.13** on **macOS** or **Linux**. We recommend [`uv`](https://docs.astral.sh/uv/) for fast, reproducible environments (`pip` works equally well). Core dependencies stay lightweight (`torch`, `numpy`, `scipy`, `h5py`, `PyYAML`, `huggingface-hub`), with modular extras (`[root]`, `[plot]`, `[train]`, `[parquet]`, `[jit]`, `[all]`, `[dev]`).

### Using `uv` (recommended)

```bash
git clone https://github.com/NUTMEG-Generator/nutmeg.git
cd nutmeg
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[all,dev]"
```

### Using `pip`

```bash
git clone https://github.com/NUTMEG-Generator/nutmeg.git
cd nutmeg
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .             # lean inference, HDF5 & bundled adaptation core
pip install -e ".[all]"      # include ROOT, matplotlib, tensorboard, parquet & numba extras
```

> **Linux + NVIDIA GPU:** Install a CUDA-enabled PyTorch wheel matching your cluster driver (see [`docs/installation.md`](docs/installation.md) for extras, CUDA, CERN LXPLUS, and NERSC Perlmutter instructions).

Verify your installation:

```bash
nutmeg info
```

---

## Quick Start

### 1. Browse and download official v0.1 models from Hugging Face

Official v0.1 releases are hosted at **[huggingface.co/NUTMEG-Generator](https://huggingface.co/NUTMEG-Generator)** (`NUTMEG-Generator/nutmeg-m2-50gev` foundation model and `NUTMEG-Generator/nutmeg-m2-microboone-tune` MicroBooNE tune & 112D UQ release):

```bash
# List published NUTMEG models
nutmeg models

# Download a model release from Hugging Face Hub
nutmeg download NUTMEG-Generator/nutmeg-m2-50gev --sha256
```

### 2. Sample, score, and inspect neutrino–nucleus events

Generate events directly from a Hugging Face model ID or a local checkpoint, verify exact four-momentum conservation, and save to NUTMEG v2 `.h5` or `.npz`:

```bash
# Sample 5,000 nu_mu + Ar40 events between 0.2 and 5.0 GeV
nutmeg sample \
  --model NUTMEG-Generator/nutmeg-m2-50gev \
  --channel nu14_Ar40 \
  --energy-min 0.2 --energy-max 5.0 \
  --events 5000 \
  --out numu_ar40_events.h5
```

See [`docs/h5_format.md`](docs/h5_format.md) for the complete HDF5 schema and [`examples/read_and_plot_h5.py`](examples/read_and_plot_h5.py) to inspect conservation residuals and plot generated events.

Or use the typed top-level Python API (see [`examples/quickstart_sample.py`](examples/quickstart_sample.py)):

```python
import nutmeg

gen = nutmeg.load("NUTMEG-Generator/nutmeg-m2-50gev")
events = nutmeg.sample(gen, channel="nu14_Ar40", n_events=2000, energy_gev=1.5)
lp = nutmeg.log_prob(gen, events)
sigma = nutmeg.cross_section(gen, channel="nu14_Ar40", energy_gev=1.5)
print(f"Valid: {events.valid_frac:.4%}, max |dP_lab| = {events.max_dp_lab_gev:.2e} GeV, sigma = {sigma:.3f}e-38 cm^2")
events.to_h5("numu_ar40_1p5gev.h5")
```

### 3. Adapt a pretrained model to an experimental data release

Inspect the built-in published datasets, run the instant offline CPU demo, or adapt a pretrained checkpoint directly to experimental measurements (see [`docs/experimental_adaptation.md`](docs/experimental_adaptation.md) and [`examples/adapt_to_experiment.py`](examples/adapt_to_experiment.py)):

```bash
# List built-in experimental cross-section releases (MicroBooNE, T2K ND280, MINERvA LE)
nutmeg adapt list-releases

# Run an instant offline adaptation & uncertainty demo on bundled T2K ND280 data
nutmeg adapt demo --release t2k_nd280_cc0pi_stv

# Adapt a pretrained checkpoint directly on bundled T2K ND280 data with blind MINERvA LE holdout
nutmeg adapt run \
  --model NUTMEG-Generator/nutmeg-m2-50gev \
  --release t2k_nd280_cc0pi_stv \
  --holdout-release minerva_le_cc0pi_stv \
  --mode lora \
  --out-dir ./adapted_t2k
```

### 4. Convert GENIE or NUISANCE ROOT files to NUTMEG HDF5

```bash
# Convert GENIE GST ROOT files (*.gst.root; requires `pip install "nutmeg-generator[root]"`)
nutmeg convert-gst \
  --input-dir /path/to/genie_gst_files \
  --output-dir ./h5_v2/genie_ar40 \
  --prefix numu_ar40 \
  --workers 4

# Convert NUISANCE flat trees (NuWro, NEUT, GiBUU, GENIE NUISFLAT)
nutmeg convert-nuisflat \
  --input-dir /path/to/nuisflat_files \
  --output-dir ./h5_v2/nuwro_ar40 \
  --prefix nuwro_ar40 \
  --workers 4

# Verify the HDF5 schema contract on any generated shard
nutmeg h5-contract ./h5_v2/genie_ar40/train/numu_ar40_train_0000.h5 --strict --require-known
```

### 5. Verify everything offline (no external downloads required)

```bash
python examples/smoke_synthetic_m2.py
python examples/adapt_to_experiment.py
```

---

## Command-Line Tools

Every tool is available both as `nutmeg <command>` and as a standalone `nutmeg-<command>` binary:

| Command | Standalone Alias | Purpose |
| --- | --- | --- |
| `nutmeg info` | `nutmeg-info` | Inspect installation, PyTorch/CUDA backend, and supported channels |
| `nutmeg models` | `nutmeg-models` | List models on [huggingface.co/NUTMEG-Generator](https://huggingface.co/NUTMEG-Generator) |
| `nutmeg download` | `nutmeg-download` | Download a model snapshot from Hugging Face Hub |
| `nutmeg sample` | `nutmeg-sample` | Generate events to `.h5` or `.npz` with conservation audit |
| `nutmeg adapt` | `nutmeg-adapt` | Adapt pretrained models to published or custom experimental releases |
| `nutmeg convert-gst` | `nutmeg-convert-gst` | Convert GENIE GST ROOT files to validated v2 HDF5 shards |
| `nutmeg convert-nuisflat` | `nutmeg-convert-nuisflat` | Convert NUISANCE flat ROOT files (NuWro/NEUT/GiBUU/GENIE) |
| `nutmeg build-shards` | `nutmeg-build-shards` | Build multi-channel training shards and world registry (`worlds.json`) |
| `nutmeg h5-contract` | `nutmeg-h5-contract` | Validate and inspect an HDF5 event shard contract |
| `nutmeg h5-explorer` | `nutmeg-h5-explorer` | Describe HDF5 shards and cache physics observables |
| `nutmeg train` | `nutmeg-train` | Train a multi-channel NUTMEG event generator (single GPU or DDP) |
| `nutmeg validate` | `nutmeg-validate` | Run physics validation and generate `master_plots.pdf` + CSVs |
| `nutmeg validate-matrix` | `nutmeg-validate-matrix` | Run full multi-channel, multi-world validation matrix |
| `nutmeg uq` | `nutmeg-uq` | Run uncertainty quantification and 112D JVP release-bundle pipelines |
| `nutmeg check-defaults` | `nutmeg-check-defaults` | Preflight packaged training, inference, and UQ default JSON profiles |
| `nutmeg config-dump` | `nutmeg-config-dump` | Resolve and print nested YAML/JSON configuration files |
| `nutmeg log` | `nutmeg-log` | Inspect and follow a training log CSV |
| `nutmeg banner` | `nutmeg-banner` | Display the Ouroboros Chipmunk terminal banner |

> **Scripting & batch logs:** Interactive terminals display the Ouroboros Chipmunk banner (auto-sizing between full and compact half-block sprites, or strict 7-bit ASCII when `NO_COLOR` is set). Non-TTY batch logs automatically fall back to a clean single-line header. Pass `--no-banner` or set `NUTMEG_NO_BANNER=1` to silence it completely.

---

## Documentation

| Topic | Guide |
| --- | --- |
| macOS & Linux install, extras, CUDA setup, runnable examples | [`docs/installation.md`](docs/installation.md) |
| Adapting NUTMEG to published or custom experimental releases | [`docs/experimental_adaptation.md`](docs/experimental_adaptation.md) |
| Full CLI & generator-to-HDF5 conversion guide | [`docs/cli_guide.md`](docs/cli_guide.md) |
| Multi-channel generator architecture, cross-section head & Born constraints | [`docs/architecture.md`](docs/architecture.md) |
| NUTMEG HDF5 schema & 545-particle registry | [`docs/h5_format.md`](docs/h5_format.md) & [`docs/h5_contracts/`](docs/h5_contracts/README.md) |
| Experimental + nuclear-model uncertainty quantification | [`docs/uq_framework.md`](docs/uq_framework.md) |
| Physics validation suite & fine-structure diagnostics | [`docs/physics_validation.md`](docs/physics_validation.md) |
| CERN LXPLUS (HTCondor) community templates | [`docs/cluster_guides/lxplus.md`](docs/cluster_guides/lxplus.md) & [`clusters/lxplus/`](clusters/lxplus/README.md) |
| NERSC Perlmutter (Slurm) community templates | [`docs/cluster_guides/nersc.md`](docs/cluster_guides/nersc.md) & [`clusters/nersc/`](clusters/nersc/README.md) |
| Model releases, versioning & reproducibility | [`docs/releases.md`](docs/releases.md) |
| Interactive showcase & physics explainer webpage | [`website/index.html`](website/index.html) |

---

## Logos & Brand Assets

All NUTMEG logos and brand assets live under [`assets/`](assets/):

- [`assets/logos/`](assets/logos/) — transparent chipmunk logos (Marquee, Hoard, and Tumble, in gold and blue) for talks, posters, and papers. Each comes without a subtitle and with a subtitle for light backgrounds (`-subtitle-on-light`), dark backgrounds (`-subtitle-on-dark`), or either (`-subtitle-on-any`, outlined text for pages that follow light/dark mode).
- [`assets/logos/square/`](assets/logos/square/) — square, padded versions for avatars and profile pictures.
- [`assets/banners/`](assets/banners/) — the README banners (2400×800 pixel-art event displays around the Tumble logo), one for dark mode and one for light mode.
- [`assets/showcase/`](assets/showcase/) — the showcase figures used above and in `website/`.

---

## License & Citation

NUTMEG is released under the [MIT License](LICENSE). If you use NUTMEG in scientific work, please cite the software metadata in [`CITATION.cff`](CITATION.cff) along with the exact Hugging Face model revision used.
