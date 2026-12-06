# NUTMEG v2 HDF5 Event Format (`gst_event_shard` v2.0.0)

NUTMEG uses a standardized, self-describing **v2 HDF5 shard contract** (`gst_event_shard`, version `2.0.0`) for all neutrino–nucleus and electron–nucleus event datasets, regardless of whether events originated from **GENIE GST**, **NUISANCE flat trees** (NuWro, NEUT, GiBUU, GENIE), or NUTMEG's own sampler (`nutmeg sample --out events.h5`).

See [`docs/h5_contracts/README.md`](h5_contracts/README.md) and [`docs/h5_contracts/gst_event_shard/2.0.0.yaml`](h5_contracts/gst_event_shard/2.0.0.yaml) for the machine-readable schema specification.

---

## Core Design Principles

1. **Registry-backed particle signatures (`particle_signatures/`):**
   - Every shard embeds a complete `particle_signatures` table derived from the 545-particle PDG registry (`nutmeg/data/reference/particle_registry_v2.json`) plus AME2020 nuclear masses (`nutmeg/data/reference/ame2020/nuclear_masses_ame2020.json`).
   - Eliminates legacy miscounting of exotic strange/charm hadrons or nuclear ions.
2. **Coherent target recoil separation:**
   - Coherent target recoils are stored in `diagnostics/target_recoil_*` rather than mixed into final-state hadron lists.
3. **Truth-only isolation (`truth_only/`):**
   - Non-observable generator internals (such as pre-FSI particles or struck-nucleon metadata) are isolated under `truth_only/` and excluded from training and observable evaluation by default.
4. **Cross-section rate contracts (`rate/`):**
   - Optional flux, spline, and exposure tables live under `/rate` with explicit `has_abs_rate` semantics so absolute-rate and shape-only datasets can be combined cleanly.
5. **Cryptographic contract stamping:**
   - Every shard stamps its schema name, version, SHA-256 contract hash, writer version, and UTC creation timestamp in HDF5 root attributes.

---

## Converting External Generators

### GENIE GST (`*.gst.root`)

```bash
nutmeg convert-gst \
  --input-dir /path/to/gst_root_files \
  --output-dir /path/to/h5_v2/genie_bank \
  --prefix genie_g18_10a \
  --target-events-per-shard 500000 \
  --workers 8
```

### NUISANCE Flat Trees (NuWro, NEUT, GiBUU, GENIE)

```bash
nutmeg convert-nuisflat \
  --input-dir /path/to/nuisflat_root_files \
  --output-dir /path/to/h5_v2/nuwro_bank \
  --prefix nuwro_bank \
  --nuisflat-rate auto \
  --split-mode event \
  --workers 8
```

> **Note on INCL++ pseudo-remnants:** Some NUISANCE flat files contain non-physical placeholder PDG `999990010` entries; `nutmeg convert-nuisflat` handles these explicitly according to the v2 particle contract.

---

## Inspecting & Validating Shards

```bash
# Verify schema contract & report event counts, splits, and rate metadata
nutmeg h5-contract /path/to/h5_v2/genie_bank/train/genie_g18_10a_train_0000.h5

# Audit an entire directory tree of v2 shards
python scripts/audit_h5_tree.py /path/to/h5_v2/genie_bank --output audit.json --workers 4

# Compute cached kinematic & TKI observables
nutmeg h5-explorer --help
```
