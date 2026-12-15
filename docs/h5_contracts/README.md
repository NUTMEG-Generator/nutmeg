# H5 Data Contracts

This directory records the versioned data contracts for NUTMEG HDF5 files (packaged inside wheels under `nutmeg/data/reference/h5_contracts/` and resolved via `importlib.resources` in `nutmeg.data.h5_contract`).
The goal is to make file compatibility and physics semantics inspectable without guessing from filenames or external run notes.

## Versioning Policy

Contracts use `MAJOR.MINOR.PATCH`.

- Bump `MAJOR` for any reader-incompatible or semantics-incompatible change.
  This includes dataset renames, shape changes, dtype changes, target encoding
  changes, final-state ordering changes, remnant semantics changes, rate-weight
  estimator changes, or any required-field change that old readers cannot safely
  interpret.
- Bump `MINOR` for backward-compatible additions. Examples: optional metadata,
  optional diagnostics, or a new optional rate sidecar that old readers can
  ignore safely.
- Bump `PATCH` for clarifications that do not change how a file is interpreted.
  Examples: spelling fixes, examples, validator wording, or provenance text.

Use the version to answer "can this reader interpret this file?" Use canonical
spec hashes (`nutmeg h5-contract --strict --require-known`) to answer "is this
exactly the contract I expected?"

## Stamping Policy

HDF5 v2 files carry required root attributes named with the
`nutmeg_h5_` prefix. Legacy v1 files remain readable as
`legacy_unstamped`; that compatibility does not permit a v2 writer (or `nutmeg sample --out events.h5`) to omit its v2 stamp.

## Current Contracts

- [`gst_event_shard/1.0.0.yaml`](gst_event_shard/1.0.0.yaml): legacy GST-derived event-shard layout retained
  for explicit historical reproduction and reader compatibility.
- [`gst_event_shard/2.0.0.yaml`](gst_event_shard/2.0.0.yaml): canonical stamped, lossless raw-PDG layout with
  an exact 545-species particle-signature ledger (`particle_signatures/`), per-instance masses, and fail-closed
  coherent-target-recoil factorization. The global registry retains
  `DYNAMIC_NUCLEUS` for initial targets and genuine final nuclear fragments,
  but an explicit coherent recoil identical to the initial target is not an
  ordinary final class: it is separated before final counting, ranking,
  signatures, conservation ledgers, and closure (`diagnostics/target_recoil_*`).

## Production Conversion

All GST and NUISANCE flat-tree conversions use `nutmeg convert-gst` and
`nutmeg convert-nuisflat` (`nutmeg.data.gst_shards`), defaulting to
`--particle-contract-version 2.0.0`. The converter performs a single parallel
catalogue pass for initial and final-state PDGs, initializes each conversion
worker with the immutable v2 signature table once, and writes batched,
shuffled LZF HDF5 shards.

If a production bank is defined only on a restricted event support, pass that
support with `--selection-conditions-json <path-or-inline-json>`. The converter
canonicalizes the payload and stamps `selection_conditions_json` on both the
HDF5 root and split group.

The coherent-target-recoil factorization of the `2.0.0` contract
(`target_recoil_policy = coherent_exact_initial_target_ion_v1`) is on by default
for v2 output of both input formats (`--target-recoil-policy auto`).

### Truth-Only Content (Forbidden in Training)

Generator-internal truth that is not an input-output observable lives under
one structurally labelled group per split:

```text
<split>/truth_only_not_for_training/            training_use = "forbidden", description = ...
    pre_fsi/{pdg, p4, mask, n_raw, valid}        pre-FSI primary-vertex hadrons (GST pdgi analogue)
    struck_nucleon/{pdg, p4, count}              struck nucleon(s) / GENIE MEC cluster (GST hitnuc)
```

Every subgroup carries `training_use = "forbidden"` and a one-line
`description`. `nutmeg/data/truth_only.py` is the single definition. Standard
training loaders (`nutmeg build-shards` and `nutmeg train`) never read
`truth_only_not_for_training/*`. It is written with `--include-truth-only`
(alias `--include-pre-fsi`), which defaults to on for NUISFLAT and off for GST.

### NUISANCE Flat Trees (NUISFLAT)

`nutmeg convert-nuisflat` reads NUISANCE `FlatTree_VARS` files (GENIE, NEUT,
NuWro, GiBUU) through `nutmeg/data/nuisflat.py`. The output is the stamped
`gst_event_shard` `2.0.0` layout with `nutmeg_source_format = nuisflat` on the
root and split group.

**Splits.** NUISFLAT splits are event-level by default (`--split-mode event`).
Every source file is split 90/5/5 by event using a deterministic per-file seed
`sha256(f"{seed}:{basename}")` indexed by original entry (`metadata/iev`), so
every file and monoenergetic grid point reaches `train`, `val`, and `test`.
Whole-file splits remain available via `--split-mode file`.

**Optional additions:**
- `<split>/metadata/{nuis_mode, nuis_cc_label, nuis_config_id, source_file_index}`.
- `<split>/truth_only_not_for_training/`.
- Root `/source_files` provenance and normalization table (`fScaleFactor`, flux/event-rate histograms, `n_rows_kept`, `sum_weight_kept`, and split shares).
- Event-intensity `/rate` contract (`event_intensity_v1`, `--nuisflat-rate auto|on|off`).

#### NUISFLAT `/rate` Contract

- **Normalization source:** Derived directly from NUISANCE `fScaleFactor` and `FlatTree_FLUX` (`sigma_f [cm^2] = fScaleFactor * sum(Weight)` over kept rows), converted to GENIE spline units ($\mathrm{GeV}^{-2}$ per target nucleus).
- **Reference cells:** Monoenergetic banks record `discrete_energy_points_unit_fluence`; broadband flux banks record `flux_histogram_with_bin_widths`.
- **Event weight (`nuisance_fscale_wght`):** Scales `metadata/wght` by `fScaleFactor * (A_formula / n_t) / 0.3893793721e-27 * q_c * (W_f / W_{f,split}) / F_{c,split}` so every split's weighted row sum reproduces the full-bank cross section at each cell.
- **Process coverage:** CC-only banks (such as GiBUU CC) carry `process_coverage = CC_only` and a `_CConly` group suffix.

### `contract_extensions`

Optional v2 additions present in a shard are recorded as a JSON list in the root
`contract_extensions` attribute:

```text
contract_extensions = ["source_files_v1", "truth_only_not_for_training_v1", "nuisance_fscale_rate_v1"]
```

Field mapping and converter examples are documented in [`docs/h5_format.md`](../h5_format.md).
