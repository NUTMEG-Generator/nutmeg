# Installation & Run Guide (macOS and Linux)

This guide covers installing **NUTMEG** on macOS (Apple Silicon / Intel) and Linux (CPU or NVIDIA CUDA GPUs), choosing optional dependency extras, verifying the installation offline, downloading checkpoints from Hugging Face Hub, sampling events, converting generator ROOT files to HDF5, and launching training.

---

## Requirements

- **OS:** macOS 13+ (Apple Silicon M-series or Intel) or Linux (x86_64 / aarch64)
- **Python:** 3.11, 3.12, or 3.13 (`>=3.11,<3.14`)
- **PyTorch:** `>=2.3`
- **Disk:** ~1.0–1.5 GB for the Python environment; ~100–300 MB per M2 model checkpoint

---

## Optional Dependency Extras

NUTMEG's core package (`pip install .`) keeps runtime dependencies lean (`torch`, `numpy`, `scipy`, `h5py`, `PyYAML`, `huggingface-hub`) so inference, HDF5 writing, exact likelihood evaluation, and bundled experimental adaptation work out of the box without ROOT or plotting libraries:

| Extra | Installed Packages | When to Install |
| :--- | :--- | :--- |
| *(core)* | `torch`, `numpy`, `scipy`, `h5py`, `PyYAML`, `huggingface-hub` | Event sampling, `.h5`/`.npz` I/O, `log_prob`, `cross_section`, bundled `nutmeg adapt` |
| `[root]` | `uproot`, `awkward` | Converting GENIE GST / NUISANCE flat `.root` files or reading external ROOT data releases |
| `[plot]` | `matplotlib` | Running `nutmeg validate` (`master_plots.pdf`) or plotting scripts |
| `[train]` | `tensorboard` | Live TensorBoard scalar logging during `nutmeg train` |
| `[parquet]` | `pandas`, `pyarrow` | Mock-experiment Parquet export (`nutmeg.mockexp`) |
| `[jit]` | `numba` | Accelerated CPU sidecar parsing helpers |
| `[all]` | `[root,plot,train,parquet,jit]` | Full research & cluster production workstation |
| `[dev]` | `[root,plot,train]` + `pytest`, `ruff`, `pyright` | Contributors, linting, type checking, and unit tests |

---

## 1. Install on macOS

### Option A: `uv` (fastest, recommended)

```bash
# Install uv if needed: https://docs.astral.sh/uv/
curl -LsSf https://astral.sh/uv/install.sh | sh

git clone https://github.com/NUTMEG-Generator/nutmeg.git
cd nutmeg
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[all,dev]"
```

### Option B: standard `venv` + `pip`

```bash
git clone https://github.com/NUTMEG-Generator/nutmeg.git
cd nutmeg
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[all]"
```

> **Apple Silicon (MPS) note:** PyTorch MPS does not support `float64`, whereas NUTMEG's exact-closure kinematics uses `float64` for machine-precision four-momentum conservation ($\sim 10^{-14}\text{ GeV}$). Therefore `nutmeg sample --device auto` automatically selects `cpu` on macOS (exact and fast for thousands of events) and `cuda` on NVIDIA GPU systems.

---

## 2. Install on Linux (CPU or NVIDIA CUDA)

### CPU-only Linux

```bash
git clone https://github.com/NUTMEG-Generator/nutmeg.git
cd nutmeg
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[all,dev]"
```

### Linux with NVIDIA GPU (CUDA 12.x / A100 / H100 / L40S)

First install a CUDA-matched PyTorch build (adjust `cu124` to match your driver's CUDA version from `nvidia-smi`), then install NUTMEG:

```bash
git clone https://github.com/NUTMEG-Generator/nutmeg.git
cd nutmeg
uv venv --python 3.12
source .venv/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cu124
uv pip install -e ".[all,dev]"
```

Verify CUDA visibility and architecture compatibility:

```bash
nutmeg info --check-cuda
```

For HPC clusters, see the dedicated community templates:
- [CERN LXPLUS (HTCondor + EOS)](cluster_guides/lxplus.md)
- [NERSC Perlmutter (Slurm + 4×/8×A100 DDP)](cluster_guides/nersc.md)

---

## 3. Add `nutmeg` to Your `PATH` & Verify Installation

After installing into `.venv`, the `nutmeg` and `nutmeg-*` commands live inside `.venv/bin/`. If you open a new terminal and see `command not found: nutmeg`, choose one of the three options below:

```bash
# 1) Activate the environment for the current shell session
source .venv/bin/activate

# 2) Or run directly through uv without activating
uv run nutmeg info

# 3) Or add nutmeg permanently to your PATH (works from any directory)
uv tool install --python 3.12 -e .
```

Confirm the CLI, standalone runtime, and unit tests work before downloading any models:

```bash
# Inspect environment and supported channels
nutmeg info

# Run the self-contained synthetic M2 + Born theory + UQ smoke test (~3s on CPU)
python examples/smoke_synthetic_m2.py

# Run the fast unit test suite
pytest -m "not slow"
```

---

## 4. Download Models from Hugging Face & Sample Events

Pretrained NUTMEG models are hosted under **[https://huggingface.co/NUTMEG-Generator](https://huggingface.co/NUTMEG-Generator)**.

### Download a model explicitly

```bash
# Inspect official v0.1 releases
nutmeg models

# Download a full model snapshot (weights + worlds.json + model card)
nutmeg download NUTMEG-Generator/nutmeg-m2-50gev --local-dir ./models/nutmeg-m2-50gev --sha256
```

### Sample events from the CLI

```bash
# 1) Uniform energy spectrum nu_mu + Ar40, saved to NUTMEG v2 HDF5
nutmeg sample \
  --model NUTMEG-Generator/nutmeg-m2-50gev \
  --channel nu14_Ar40 \
  --world 0 \
  --energy-min 0.2 --energy-max 5.0 \
  --events 5000 \
  --out ./samples/numu_ar40.h5

# 2) Mono-energetic 1.5 GeV anti-nu_mu + C12, saved to compressed NumPy (.npz)
nutmeg sample \
  --model NUTMEG-Generator/nutmeg-m2-50gev \
  --channel nu-14_C12 \
  --energy 1.5 \
  --events 2000 \
  --out ./samples/antinumu_c12_1p5gev.npz
```

### Sample & score events from Python

See [`examples/quickstart_sample.py`](../examples/quickstart_sample.py) for a complete runnable script using `nutmeg.load`, `nutmeg.sample`, `nutmeg.log_prob`, and `nutmeg.cross_section`.

---

## 5. Convert GENIE / NuWro / NEUT / GiBUU Data to v2 HDF5

Install the `[root]` extra (`uv pip install -e ".[root]"`), then convert ROOT trees into standardized v2 HDF5 event shards (`gst_event_shard` v2.0.0):

```bash
# Convert GENIE GST ROOT files (*.gst.root)
nutmeg convert-gst \
  --input-dir /path/to/gst_root_dir \
  --output-dir ./h5_v2/genie_ar40 \
  --prefix genie_g18_10a_ar40 \
  --target-events-per-shard 500000 \
  --workers 4

# Convert NUISANCE flat ROOT files (NuWro, NEUT, GiBUU, GENIE NUISFLAT)
nutmeg convert-nuisflat \
  --input-dir /path/to/nuisflat_root_dir \
  --output-dir ./h5_v2/nuwro_ar40 \
  --prefix nuwro_ar40 \
  --nuisflat-rate auto \
  --workers 4

# Validate the output HDF5 contract
nutmeg h5-contract ./h5_v2/genie_ar40/train/genie_g18_10a_ar40_train_0000.h5
```

See [`docs/cli_guide.md`](cli_guide.md) and [`examples/convert_generators_to_h5.sh`](../examples/convert_generators_to_h5.sh) for all conversion options.

---

## 6. Train & Validate a Multi-Channel M2 Model

Once you have converted v2 HDF5 banks and built multi-channel training shards (`nutmeg build-shards`):

```bash
# Single-GPU training
nutmeg train \
  --data-dir /path/to/m2_shards \
  --run-dir ./runs/my_m2_run \
  --k-backbone base \
  --updates 80000 \
  --global-batch 4096 \
  --microbatch 1024 \
  --theory-penalty-mode t1

# Multi-GPU DDP training (4x GPU node)
torchrun --standalone --nproc_per_node=4 \
  -m nutmeg.m2.trainer \
  --data-dir /path/to/m2_shards \
  --run-dir ./runs/my_m2_run \
  --k-backbone base \
  --updates 80000 \
  --global-batch 8192 \
  --microbatch 1024 \
  --theory-penalty-mode t1

# Physics validation (writes master_plots.pdf, plot_data/manifest.csv, summary.json)
nutmeg validate \
  --model ./runs/my_m2_run/checkpoints/step_0080000.pt \
  --data-dir /path/to/m2_shards \
  --out-dir ./validation/step_0080000
```
