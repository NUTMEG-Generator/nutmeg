<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logos/nutmeg-marquee-gold.png">
    <img src="assets/logos/nutmeg-marquee-blue.png" width="480" alt="NUTMEG — A Neural Neutrino Event Generator">
  </picture>
</p>

<h1 align="center">A Neural Neutrino Event Generator</h1>

<p align="center">
  <a href="#installation">Installation</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="https://huggingface.co/NUTMEG-Generator">Models (Hugging Face)</a> ·
  <a href="docs/cli_guide.md">CLI Guide</a> ·
  <a href="docs/architecture.md">Architecture</a> ·
  <a href="docs/uq_framework.md">UQ Framework</a> ·
  <a href="docs/cluster_guides/nersc.md">NERSC &amp; LXPLUS</a>
</p>

**NUTMEG** is a generative deep-learning framework for simulating exclusive neutrino–nucleus and electron–nucleus interactions. Given an incoming projectile, target nucleus, and energy, NUTMEG samples complete final-state particle lists, four-momenta, recoiling nuclear remnants, and total cross-section rates with **exact physical conservation** by construction.

Existing Monte Carlo event generators (such as GENIE, NuWro, NEUT, and GiBUU) serve as physics priors spanning a continuous model latent space ($z'$). NUTMEG learns a unified multi-channel, multi-world representation that can generate events at GPU speeds, adapt smoothly to experimental cross-section measurements, transfer across nuclei and detectors, and propagate calibrated **$\mathrm{T1} \times \mathrm{T2}$ structural and experimental uncertainties**.

---

## Key Capabilities

- **Exact conservation by construction:** Strict electric charge, baryon number, lepton family number, on-shell particle masses, and four-momentum closure ($\max|\Delta P_{\mathrm{lab}}| \lesssim 10^{-13}\text{ GeV}$) including unrestricted nuclear remnants.
- **Multi-channel & broad energy coverage:** Unified M2 architecture across 18 neutrino–nucleus channels ($\nu_\mu, \bar{\nu}_\mu, \nu_e, \bar{\nu}_e$ on $^{40}\mathrm{Ar}$, $^{12}\mathrm{C}$, $^{16}\mathrm{O}$, $p$, $n$) from $0.11\text{ GeV}$ up to $50\text{ GeV}$ (dynamic slot capacity up to 120 final-state particles).
- **Continuous physics-model space ($z'$) & rate head:** Conditions jointly on multiple generator families and systematic tunes with a native log-spline total cross-section head and analytic Born soft-theory regularization ($\mathrm{T1}$ / $\mathrm{T3}$).
- **Unified $\mathrm{T1} \times \mathrm{T2}$ uncertainty quantification:** Combines prior structural uncertainty ($\mathrm{T1}$) and experimental data uncertainty ($\mathrm{T2}$) via 112D universal tangent JVP release bundles, Fisher-whitened priors, and Woodbury profiling.
- **Generator-to-HDF5 data toolkit:** First-class CLI tools to convert **GENIE GST** and **NUISANCE flat trees** (NuWro, NEUT, GiBUU, GENIE) into validated v2 HDF5 event shards.
- **macOS & Linux ready:** Pure-Python standalone package with zero custom `PYTHONPATH` setup; runs on macOS (Apple Silicon / CPU) and Linux (CPU & multi-GPU NVIDIA CUDA).

---

## Installation

NUTMEG requires **Python 3.11 or 3.12** on **macOS** or **Linux**. We recommend [`uv`](https://docs.astral.sh/uv/) for fast, reproducible environments (`pip` works equally well).

### Using `uv` (recommended)

```bash
git clone https://github.com/NUTMEG-Generator/nutmeg.git
cd nutmeg
uv venv --python 3.12
uv pip install -e ".[dev]"
```

### Using `pip`

```bash
git clone https://github.com/NUTMEG-Generator/nutmeg.git
cd nutmeg
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .
```

> **Linux + NVIDIA GPU:** Install a CUDA-enabled PyTorch wheel matching your cluster driver (see [`docs/installation.md`](docs/installation.md) for CUDA, CERN LXPLUS, and NERSC Perlmutter details).

Verify your installation:

```bash
nutmeg info
```

---

## Quick Start

### 1. Browse and download pretrained models from Hugging Face

Released checkpoints and experimental tunes are hosted at **[huggingface.co/NUTMEG-Generator](https://huggingface.co/NUTMEG-Generator)** (starting with the `0.11–50 GeV` multi-channel foundation model and MicroBooNE experimental tunes):

```bash
# List published and planned NUTMEG models
nutmeg models

# Download a model release from Hugging Face Hub
nutmeg download NUTMEG-Generator/nutmeg-m2-50gev --sha256
```

### 2. Sample neutrino–nucleus events

Generate events directly from a Hugging Face model ID or a local checkpoint, audit exact four-momentum conservation, and save to `.npz` or NUTMEG v2 `.h5`:

```bash
# Sample 5,000 nu_mu + Ar40 events between 0.2 and 5.0 GeV
nutmeg sample \
  --model NUTMEG-Generator/nutmeg-m2-50gev \
  --channel nu14_Ar40 \
  --energy-min 0.2 --energy-max 5.0 \
  --events 5000 \
  --out numu_ar40_events.h5
```

Or from Python (see [`examples/quickstart_sample.py`](examples/quickstart_sample.py)):

```python
from nutmeg.cli.sample import load_m2_generator, sample_events

gen = load_m2_generator("NUTMEG-Generator/nutmeg-m2-50gev")
events = sample_events(gen, channel="nu14_Ar40", n_events=2000, energy_gev=1.5)
print(f"Valid: {events['valid_frac']:.4%}, max |dP_lab| = {events['max_dp_lab_gev']:.2e} GeV")
```

### 3. Convert GENIE or NUISANCE ROOT files to NUTMEG v2 HDF5

```bash
# Convert GENIE GST ROOT files (*.gst.root)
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

# Verify the v2 HDF5 contract on any generated shard
nutmeg h5-contract ./h5_v2/genie_ar40/train/numu_ar40_train_0000.h5
```

### 4. Verify everything offline (no external data required)

Run the self-contained CPU smoke script on macOS or Linux:

```bash
python examples/smoke_synthetic_m2.py
```

---

## Command-Line Tools

Every tool is available both as `nutmeg <command>` and as a standalone `nutmeg-<command>` binary:

| Command | Standalone Alias | Purpose |
| --- | --- | --- |
| `nutmeg info` | `nutmeg-info` | Inspect installation, PyTorch backend, and channels |
| `nutmeg models` | `nutmeg-models` | List models on [huggingface.co/NUTMEG-Generator](https://huggingface.co/NUTMEG-Generator) |
| `nutmeg download` | `nutmeg-download` | Download a model snapshot from Hugging Face Hub |
| `nutmeg sample` | `nutmeg-sample` | Generate events to `.h5` or `.npz` with conservation audit |
| `nutmeg convert-gst` | `nutmeg-convert-gst` | Convert GENIE GST ROOT files to v2 HDF5 shards |
| `nutmeg convert-nuisflat` | `nutmeg-convert-nuisflat` | Convert NUISANCE flat ROOT files (NuWro/NEUT/GiBUU/GENIE) |
| `nutmeg build-shards` | `nutmeg-build-shards` | Build multi-channel M2 training shards and `worlds.json` |
| `nutmeg h5-contract` | `nutmeg-h5-contract` | Validate and inspect a v2 HDF5 event shard contract |
| `nutmeg h5-explorer` | `nutmeg-h5-explorer` | Compute and cache physics observables from v2 HDF5 files |
| `nutmeg train` | `nutmeg-train` | Train a multi-channel M2 event generator (single GPU or DDP) |
| `nutmeg validate` | `nutmeg-validate` | Run physics validation and generate `master_plots.pdf` + CSVs |
| `nutmeg uq` | `nutmeg-uq` | Run $\mathrm{T1} \times \mathrm{T2}$ UQ and JVP release pipelines |
| `nutmeg check-defaults` | `nutmeg-check-defaults` | Preflight registered M2 and UQ default JSON profiles |
| `nutmeg banner` | `nutmeg-banner` | Display the Ouroboros Chipmunk terminal banner |

> **Scripting & batch logs:** Interactive terminals display the Ouroboros Chipmunk banner (auto-sizing between 77×15 and 49×9 half-block sprites, or 7-bit ASCII when `NO_COLOR` is set). Non-TTY batch logs automatically fall back to a clean single-line header. Pass `--no-banner` or set `NUTMEG_NO_BANNER=1` to silence it completely.

---

## Documentation

| Topic | Guide |
| --- | --- |
| macOS & Linux install, CUDA setup, runnable examples | [`docs/installation.md`](docs/installation.md) |
| Full CLI & generator-to-HDF5 conversion guide | [`docs/cli_guide.md`](docs/cli_guide.md) |
| M2 multi-channel architecture, rate head & Born constraints | [`docs/architecture.md`](docs/architecture.md) |
| NUTMEG v2 HDF5 schema & particle registry | [`docs/h5_format.md`](docs/h5_format.md) & [`docs/h5_contracts/`](docs/h5_contracts/README.md) |
| $\mathrm{T1} \times \mathrm{T2}$ uncertainty quantification & JVP releases | [`docs/uq_framework.md`](docs/uq_framework.md) |
| Physics validation suite & fine-structure diagnostics | [`docs/physics_validation.md`](docs/physics_validation.md) |
| CERN LXPLUS (HTCondor) community templates | [`docs/cluster_guides/lxplus.md`](docs/cluster_guides/lxplus.md) & [`clusters/lxplus/`](clusters/lxplus/README.md) |
| NERSC Perlmutter (Slurm) community templates | [`docs/cluster_guides/nersc.md`](docs/cluster_guides/nersc.md) & [`clusters/nersc/`](clusters/nersc/README.md) |
| Model releases, versioning & reproducibility | [`docs/releases.md`](docs/releases.md) |
| Interactive physics explainer webpage | [`website/index.html`](website/index.html) |

---

## Logos & Brand Assets

Final transparent NUTMEG chipmunk logos (Marquee, Hoard, and Tumble in gold and blue, with and without subtitle for light and dark backgrounds) are included in [`assets/logos/`](assets/logos/) for talks, posters, and papers.

---

## License & Citation

NUTMEG is released under the [MIT License](LICENSE). If you use NUTMEG in scientific work, please cite the software metadata in [`CITATION.cff`](CITATION.cff) along with the exact Hugging Face model revision used.
