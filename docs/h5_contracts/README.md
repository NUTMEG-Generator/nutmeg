# H5 Data Contracts

This directory records the versioned data contracts for NUTMEG HDF5 files.
The goal is to make file compatibility and physics semantics inspectable without
guessing from filenames, run notes, or whatever repair script happened to be
fresh in memory.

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
spec hashes to answer "is this exactly the contract I expected?"

## Stamping Policy

HDF5 v2 files carry required root attributes named with the
`nutmeg_h5_` prefix. Legacy v1 files remain readable as
`legacy_unstamped`; that compatibility does not permit a v2 writer to omit its
stamp.

The initial reader/inspector treats unstamped files as `legacy_unstamped`. That
status means "opened without a root H5 contract stamp", not "known bad".

## Current Contracts

- `gst_event_shard/1.0.0.yaml`: legacy GST-derived event-shard layout retained
  for explicit reproduction and reader compatibility.
- `gst_event_shard/2.0.0.yaml`: current stamped, lossless raw-PDG layout with
  an exact particle-signature ledger, per-instance masses, and fail-closed
  coherent-target-recoil factorization. The global registry retains
  `DYNAMIC_NUCLEUS` for initial targets and genuine final nuclear fragments,
  but an explicit coherent recoil identical to the initial target is not an
  ordinary final class: it is separated before final counting, ranking,
  signatures, conservation ledgers, and closure. Its GENIE four-vector is
  retained only as a diagnostic equality check on the closure-derived
  anonymous remnant.

## Production conversion

New GST production should use `scripts/preprocess_gst_shards.py`, whose default
is `--particle-contract-version 2.0.0`. It performs one parallel catalogue pass
for both the full and final-state PDG sets, initializes each conversion worker
with the immutable signature table once, retains the existing bounded
out-of-order worker buffer and batched serialized HDF5 writer, and defaults to
LZF compression plus shuffle. This is the optimized route; do not fan out a
new serial per-file converter.

If a production bank is defined only on a restricted event support, pass that
support with `--selection-conditions-json <path-or-inline-json>`. The converter
canonicalizes the payload and stamps `selection_conditions_json` on both the
HDF5 root and split group. This metadata is distinct from `/rate` support: the
generator selection/context encoder consumes the event-side selection
contract, so a rate-only Q2 bound is insufficient for joint support-conditioned
training.
The standard LXPLUS one-shard wrapper forwards this as
`NUTMEG_SELECTION_CONDITIONS_JSON`.

The coherent-target-recoil factorization of the 2.0.0 contract
(`target_recoil_policy = coherent_exact_initial_target_ion_v1`,
`final_state_truncation = ..._v2`) is on by default for v2 output of both
input formats (`--target-recoil-policy auto`). It is off only for deliberate
legacy `--particle-contract-version 1.0.0` reproduction or with
`--target-recoil-policy none`. `FullEventCMBank` refuses shards without it.

### Truth-only content (forbidden in training)

Generator-internal truth that is not an input-output observable lives under
one structurally labelled group per split:

```text
<split>/truth_only_not_for_training/            training_use = "forbidden", description = ...
    pre_fsi/{pdg, p4, mask, n_raw, valid}        pre-FSI primary-vertex hadrons (GST pdgi analogue)
    struck_nucleon/{pdg, p4, count}              struck nucleon(s) / GENIE MEC cluster (GST hitnuc)
```

Every subgroup carries `training_use = "forbidden"` and a one-line
`description`; `audit_h5_tree.py` flags an unstamped group as an issue.
`nutmeg/data/truth_only.py` is the single definition. Standard training loaders
never read `truth_only/*`, and configurable dataset paths refuse it unless the
caller explicitly opts in (`require_truth_only_opt_in`). It is written with
`--include-truth-only` (alias `--include-pre-fsi`), which is on for NUISFLAT
and off for GST.

### NUISANCE flat trees (NUISFLAT)

`--input-format nuisflat` reads NUISANCE `FlatTree_VARS` files (GENIE, NEUT,
NuWro, GiBUU) through `nutmeg/data/nuisflat.py`. The output is the same
stamped `gst_event_shard/2.0.0` layout, written by the same writer, with
`nutmeg_source_format = nuisflat` on the root and split group. No
projectile-energy region is dropped unless ranges are passed explicitly
(`--exclude-projectile-energy-ranges-GeV`, `--projectile-energy-ranges-GeV`).
**Splits.** NUISFLAT splits are event-level by default (`--split-mode event`).
Every source file is split 90/5/5 by event with the GST path's
`_split_labels`. The seed is per file, `sha256(f"{seed}:{basename}")`, and
labels are indexed by the original entry (`metadata/iev`). Every file and
every monoenergetic grid point therefore reaches train, val and test, and
row filters or entry-range pieces never move an event between splits. One
task reads its file group once and writes that group's
`train`/`val`/`test`/`audit` shards (`audit` repeats `test`). Whole-file
splits remain available with `--split-mode file`. The split group records
`nutmeg_split_mode`.

**Optional additions.** These are ignored by existing readers:

- `<split>/metadata/{nuis_mode, nuis_cc_label, nuis_config_id, source_file_index}`.
- The truth-only group above.
- A root `/source_files` table, one row per contributing source file. It
  holds:
  - the full-file record: provenance (generator, version, tune, flux, target,
    file name), the NUISANCE normalization (`fScaleFactor`, flux/event-rate
    histograms), `n_rows_kept`, `sum_weight_kept` and the drop counts;
  - this split's share: `n_rows_this_split` and `sum_weight_this_split`.

  It sits at the root so that every split dataset stays row-aligned.
- An event-intensity `/rate` contract (`event_intensity_v1`), built in the
  conversion pass. See below.

#### NUISFLAT `/rate` contract

**Normalization source.** The normalization comes from NUISANCE, not from
GENIE XML splines. Per source file, the cross-section per nucleon of the
target formula unit is

    sigma_f [cm^2] = fScaleFactor x sum(Weight) over the kept rows

NUISANCE integrates FLUX/EVT with bin widths, so `FlatTree_FLUX` is a
density per GeV.

**Units.** The contract uses the GENIE spline unit: GeV^-2 per target
nucleus, and per target electron for the atomic-electron target code 11.
Each rate group is one (projectile, target nucleus) pair, so

    sigma_t = sigma_f x (A_formula / n_t) x (fraction of the file's weight on target t) / 0.3893793721e-27

Examples of A_formula / n_t: Ar40 40/1; H2O 18/1 for O16 and 18/2 for H;
C8H8 104/8.

**Reference cells.**

- *Monoenergetic bank:* every grid energy is a cell with fluence 1, so the
  flux is a discrete delta grid.
- *Experiment bank:* there is one cell, the whole `FlatTree_FLUX`. The
  reference rows are the flux bins, with `rate_ref_weight` = flux x width
  and `rate_ref_bin_volume` = width.

**`reference_measure`.** An optional, descriptive attribute on `/rate` and on
every reference table says what a reference row measures:

- `discrete_energy_points_unit_fluence` (mono): `rate_ref_bin_volume = 1` is
  not an energy width.
- `flux_histogram_with_bin_widths` (experiment).

Projectile-energy filters act on actual rows. `ExposureRateDataset` warns
when it loads a discrete reference, and loudly when an effective contract
would split reference cells by bin volume. The physics-validation H5 reader
warns and ignores the unit volume when building reference histogram edges.

**Event weight.** The kind is `nuisance_fscale_wght` (the only new
event-weight kind):

    rate_event_weight = metadata/wght x fScaleFactor_f x (A_formula/n_t) / 0.3893793721e-27
                        x q_c x (W_f / W_{f,split}) / F_{c,split}

The terms are:
- `W_f`: `/source_files/sum_weight_kept`, the file's kept weight sum.
- `W_{f,split}`: `sum_weight_this_split`. The validator recomputes it from the
  split's `metadata/wght` rows.
- `F_{c,split}`: the number of files of cell `c` with rows in the split,
  stored in the spec.

As a result, every split's weighted row sum is `q_c` times the mean full-file
sigma at every cell. This holds whatever the number of files per energy, and
for unit or generator (GiBUU) weights. With whole-file splits,
`W_f / W_{f,split} = 1`.

**Normalization row.** Per group, `integral_target` = sum over cells of
`q_c` x sigma_t, averaged over all of the bank's files.

**Hash.** The spec depends only on the bank, its split parameters (stored
under `split`) and the per-split file counts. All shards of a bank therefore
share one `rate_contract_hash`.
Single-shard tasks take the bank spec from
`scripts/plan_nuisflat_h5_campaign.py` via `--rate-campaign-spec`; without
it they refuse.

**Process coverage.** GiBUU groups carry `process_coverage = CC_only` and a
`_CConly` name suffix. Do not compare them with CC+NC totals.

**`FullEventCMBank`.** Its default `weight_dataset="rate/rate_event_weight"`
refuses these banks, because its adapter needs the `genie_wght` measure. Use
`weight_dataset="metadata/wght"`.

### `contract_extensions`

The `gst_event_shard` stamp stays `2.0.0`, because `FullEventCMBank`
requires exactly that. The optional additions present in a file are listed
in a root attribute instead:

```text
contract_extensions = ["source_files_v1", "truth_only_not_for_training_v1", "nuisance_fscale_rate_v1"]
```

The value is JSON and contains only the additions actually present.
`gst.update_contract_extensions(handle)` writes it, and the shard writer and
CLI keep it current. Readers that need an addition should test for its name
rather than for a version bump.

Field mapping and converter usage are documented in `docs/h5_format.md`.

An unregistered non-ion PDG fails before any shard is published unless
`--particle-property-overrides` supplies its complete fixed-width properties.
The override does not replace the PDG: the raw signed identity remains in the
split datasets and maps to an explicit `OTHER` model class backed by that
payload. `--particle-contract-version 1.0.0` exists only for deliberate legacy
reproduction.
