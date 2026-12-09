# NUTMEG CLI Reference

Every tool can be invoked either through the unified dispatcher `nutmeg <command>` or directly via its standalone console script `nutmeg-<command>`.

---

## Terminal Banner Options

Interactive terminal sessions display the **Ouroboros Chipmunk** banner using Unicode half-block cells (`▀`/`▄`) with 24-bit ANSI truecolor (77×15 columns on wide terminals, 49×9 compact sprite below 78 columns). In `NO_COLOR` / `TERM=dumb` environments it renders a strict 7-bit ASCII chipmunk; in piped or Slurm/HTCondor batch logs it emits a single plain-text line on `stderr` so `stdout` pipelines stay machine-readable.

| Flag / Environment Variable | Effect |
| --- | --- |
| `--no-banner` or `NUTMEG_NO_BANNER=1` | Suppress the banner completely |
| `--banner full` or `NUTMEG_BANNER=full` | Force 77×15 half-block truecolor banner |
| `--banner compact` or `NUTMEG_BANNER=compact` | Force 49×9 compact truecolor banner |
| `--banner ascii` or `NUTMEG_BANNER=ascii` | Force strict 7-bit printable ASCII chipmunk |
| `--banner plain` or `NUTMEG_BANNER=plain` | Single-line plain ASCII header |

Preview any banner style:

```bash
nutmeg banner --style full
nutmeg banner --style compact
nutmeg banner --style ascii
```

---

## Model Discovery, Download & Sampling

### `nutmeg info` / `nutmeg-info`
Reports package version, Python/OS, PyTorch version, available hardware backends (`cuda`, `mps`, `cpu`), and supported channels. Pass `--json` for machine-readable output.

### `nutmeg models` / `nutmeg-models`
Lists models published under [`https://huggingface.co/NUTMEG-Generator`](https://huggingface.co/NUTMEG-Generator) (with `--offline` fallback showing the curated catalog and `--json` output).

### `nutmeg download` / `nutmeg-download`
Downloads a Hugging Face model release into the local cache or `--local-dir`:

```bash
nutmeg download NUTMEG-Generator/nutmeg-m2-50gev --local-dir ./models/m2_50gev --sha256
```

### `nutmeg sample` / `nutmeg-sample`
Samples neutrino–nucleus events using EMA weights by default, runs an exact conservation audit, and writes `.h5` (NUTMEG v2 HDF5) or `.npz`:

```bash
nutmeg sample \
  --model NUTMEG-Generator/nutmeg-m2-50gev \
  --channel nu14_Ar40 \
  --world 0 \
  --energy-min 0.2 --energy-max 5.0 \
  --events 10000 \
  --out numu_ar40.h5
```

Key flags:
- `--model` / `--checkpoint`: local `.pt` file, directory containing `model.pt` + `worlds.json`, or Hugging Face repo ID (`NUTMEG-Generator/...`)
- `--channel`: one of the 18 channels (`nu14_Ar40`, `nu-14_Ar40`, `nu12_Ar40`, `nu-12_Ar40`, `nu14_C12`, `nu-14_C12`, `nu12_C12`, `nu-12_C12`, `nu14_O16`, `nu-14_O16`, `nu12_O16`, `nu-12_O16`, `nu14_p`, `nu-14_p`, `nu12_p`, `nu-12_p`, `nu14_n`, `nu-14_n`)
- `--world`: world integer index, name/tune substring, `adapted`, `centroid` (family-balanced mean), or `centroid-uniform` (defaults to `adapted` on tuned models, or reference tune `0` on base models)
- `--zprime`: explicit latent $z'$ vector (comma-separated floats, JSON list, or `.npy`/`.npz`/`.json` path)
- `--list-worlds`: list unique generator worlds and special selectors for a model and exit
- `--device`: `auto`, `cpu`, `mps` (hybrid Apple Silicon Metal NN + FP64 CPU closure), or `cuda`
- `--energy` (fixed GeV) or `--energy-min` / `--energy-max` (uniform GeV)
- `--use-raw`: evaluate raw weights instead of default EMA weights

### `nutmeg adapt` / `nutmeg-adapt`
Adapts a pretrained NUTMEG model directly to published or custom experimental cross-section releases (MicroBooNE, T2K ND280, MINERvA LE, or user-defined datasets) and propagates combined experimental + nuclear-model uncertainties. See [`docs/experimental_adaptation.md`](experimental_adaptation.md).

```bash
# List built-in experimental data releases
nutmeg adapt list-releases

# Run an instant offline CPU demo on bundled T2K ND280 data
nutmeg adapt demo --release t2k_nd280_cc0pi_stv

# Adapt a pretrained model with LoRA + blind cross-experiment transfer (bundled T2K/MINERvA data)
# (For MicroBooNE, download DataRelease.root per data/experimental/microboone_2609_40237/README.md and use --release microboone_cc0pi_np)
nutmeg adapt run \
  --model NUTMEG-Generator/nutmeg-m2-50gev \
  --release t2k_nd280_cc0pi_stv \
  --holdout-release minerva_le_cc0pi_stv \
  --mode lora \
  --out-dir ./adapted_t2k
```

---

## Generator-to-HDF5 Conversion & Data Tools

### `nutmeg convert-gst` / `nutmeg-convert-gst`
Converts **GENIE GST** ROOT files (`*.gst.root`) into sharded NUTMEG v2 HDF5 files (`train/`, `val/`, `test/`) with particle signature tables, AME2020 nuclear masses, coherent target recoil separation (`diagnostics/target_recoil_*`), and stamped `gst_event_shard` v2.0.0 contracts.

```bash
nutmeg convert-gst \
  --input-dir /path/to/gst_files \
  --output-dir /path/to/h5_v2/genie_ar40 \
  --prefix genie_g18_10a \
  --target-events-per-shard 500000 \
  --train-fraction 0.80 --val-fraction 0.10 \
  --workers 8
```

### `nutmeg convert-nuisflat` / `nutmeg-convert-nuisflat`
Converts **NUISANCE flat ROOT trees** produced by **NuWro, NEUT, GiBUU, or GENIE** into the exact same NUTMEG v2 HDF5 contract, automatically extracting cross-section rate tables (`--nuisflat-rate auto|on|off`), handling composite targets (e.g., $\mathrm{CH}$ split into $^{12}\mathrm{C}$ and $p$), isolating truth-only pre-FSI fields under `truth_only/`, and filtering non-physical pseudo-remnants (e.g. INCL++ `999990010`).

```bash
nutmeg convert-nuisflat \
  --input-dir /path/to/nuisflat_files \
  --output-dir /path/to/h5_v2/neut_c12 \
  --prefix neut_580_c12 \
  --nuisflat-rate auto \
  --split-mode event \
  --workers 8
```

### `nutmeg h5-contract` / `nutmeg-h5-contract`
Validates any NUTMEG v2 HDF5 shard against the canonical `gst_event_shard` v2.0.0 schema and reports its hash, splits, event counts, and rate contract:

```bash
nutmeg h5-contract /path/to/shard.h5
```

### `nutmeg h5-explorer` / `nutmeg-h5-explorer`
Computes and caches standard neutrino-scattering kinematic and TKI observables from v2 HDF5 shards.

### `nutmeg build-shards` / `nutmeg-build-shards`
Builds multi-channel M2 training/validation shard sets (`shards/`, `parse/`, `worlds.json`, `m2_receipt.json`) from converted v2 HDF5 banks.

---

## Training, Validation & Uncertainty Quantification

### `nutmeg train` / `nutmeg-train`
Launches multi-channel M2 training (`nutmeg.m2.trainer`) with EMA tracking, native `RateHeadM2`, ObservableMDS v3, 10% $z'$ convex mixture supervision, and default Born `T1` soft-theory regularization (`--theory-penalty-mode t1`, opt-out `--theory-penalty-mode none`).

### `nutmeg validate` / `nutmeg-validate` & `nutmeg validate-matrix`
Runs high-statistics physics validation using EMA weights at $T=1.0$, auditing exact four-momentum and quantum-number conservation and writing:
- `master_plots.pdf` (compact vector PDF with truth & generated event counts on every page)
- `plot_data/manifest.csv` and per-plot CSV sidecars
- `summary.json`

### `nutmeg uq` / `nutmeg-uq` & `nutmeg check-defaults`
Runs the $\mathrm{T1} \times \mathrm{T2}$ JVP release pipeline and validates registered default JSON profiles:

```bash
nutmeg check-defaults m2-train --tier exact
nutmeg check-defaults uq eval --print-profile
```

### `nutmeg config-dump` & `nutmeg log`
Resolves nested YAML/JSON configuration files (`nutmeg config-dump config.yaml`) and formats training CSV logs (`nutmeg log training_log.csv`).
