# NUTMEG v2 HDF5 Event Format (`gst_event_shard` v2.0.0)

NUTMEG uses a standardized, self-describing **v2 HDF5 shard contract** (`gst_event_shard`, version `2.0.0`) for all neutrino–nucleus and electron–nucleus event datasets, regardless of whether events originated from **GENIE GST**, **NUISANCE flat trees** (NuWro, NEUT, GiBUU, GENIE), or NUTMEG's own sampler (`nutmeg sample --out events.h5` / `EventBatch.to_h5()`).

See [`docs/h5_contracts/README.md`](h5_contracts/README.md) and [`docs/h5_contracts/gst_event_shard/2.0.0.yaml`](h5_contracts/gst_event_shard/2.0.0.yaml) for the machine-readable schema specification (also packaged inside wheels under `nutmeg/data/reference/h5_contracts/`).

---

## Core Design Principles

1. **Registry-backed particle signatures (`particle_signatures/`):**
   - Every shard embeds a complete `particle_signatures` table derived from the 545-particle PDG registry (`nutmeg/data/reference/particle_registry_v2.json`) plus AME2020 nuclear masses (`nutmeg/data/reference/ame2020/nuclear_masses_ame2020.json`).
   - Eliminates legacy miscounting of exotic strange/charm hadrons or nuclear ions.
2. **Coherent target recoil separation:**
   - Coherent target recoils are stored in `diagnostics/target_recoil_*` rather than mixed into final-state hadron lists.
3. **Truth-only isolation (`truth_only_not_for_training/`):**
   - Non-observable generator internals (such as pre-FSI particles or struck-nucleon metadata) are isolated under `truth_only_not_for_training/` and excluded from training and observable evaluation by default.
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
nutmeg h5-contract /path/to/h5_v2/genie_bank/train/genie_g18_10a_train_0000.h5 --strict --require-known

# Describe splits and event counts across a directory glob
nutmeg h5-explorer describe --path '/path/to/h5_v2/genie_bank/train/*.h5'

# Compute cached kinematic & TKI observables
nutmeg h5-explorer cache --path '/path/to/h5_v2/genie_bank/val/*.h5' --out val_obs.npz
```

---

## Reading & Interpreting NUTMEG HDF5 Files

### Training Shards vs. Sampled Output Files

- **Converted v2 shards (`nutmeg convert-gst`, `nutmeg convert-nuisflat`):** Contract `gst_event_shard` **`2.0.0`**. Contains split groups (`/train`, `/val`, `/test`, `/audit`), `/particle_signatures` (signature table), and optional `/rate` and `diagnostics/target_recoil_*` groups.
- **Sampler output (`nutmeg sample --out events.h5` / `EventBatch.to_h5()`):** Contract `gst_event_shard` **`2.0.0`**. Contains `/particle_signatures` and a `/train` group holding the generated events (`nutmeg_generated_sample = True`).

### Event Group Datasets (`/train`, `/val`, `/test`)

All momenta and energies use natural units ($c = 1$, **GeV** for energies/masses, **GeV/c** for 3-momenta) with four-vectors ordered **`[E, px, py, pz]`** in the lab frame:

| Dataset | Dtype | Shape | Meaning |
| :--- | :--- | :--- | :--- |
| `initial_pdg` | `int64` | `[N, 2]` | Incoming `[projectile_pdg, target_pdg]` (e.g. `[14, 1000180400]` for $\nu_\mu + {}^{40}\text{Ar}$) |
| `initial_p4` | `float32` | `[N, 2, 4]` | Initial lab `[E, px, py, pz]` for projectile and target (at rest) |
| `initial_mask` | `bool` | `[N, 2]` | Active initial-state mask |
| `final_pdg` | `int64` | `[N, K]` | Ordinary final-state particle PDG codes (lepton, nucleons, mesons, photons, fragments) |
| `final_p4` | `float32` | `[N, K, 4]` | Final lab `[E, px, py, pz]` (`GeV`) |
| `final_p3` | `float32` | `[N, K, 3]` | Final `[px, py, pz]` (`GeV/c`) |
| `final_mask` | `bool` | `[N, K]` | `True` for real ordinary particles, `False` for zero-padded slots |
| `remnant_present` | `bool` | `[N]` | `True` when a recoiling nuclear remnant is present |
| `remnant_A`, `remnant_Z`, `remnant_N` | `int64` | `[N]` | Mass number $A$, charge $Z$, neutron number $N = A - Z$ of the nuclear remnant |
| `remnant_p4` | `float32` | `[N, 4]` | Nuclear remnant lab `[E, px, py, pz]` (`0` when `remnant_present` is `False`) |
| `remnant_ground_mass` | `float32` | `[N]` | AME2020 ground-state mass of $(A, Z)$ in GeV |
| `remnant_excitation` | `float32` | `[N]` | Remnant invariant mass minus ground-state mass ($M_{\text{rem}} - M_{\text{g.s.}}$) in GeV |
| `p4_residual` | `float32` | `[N, 4]` | Exact `float64` 4-momentum closure residual recorded at generation time |

### Common PDG Codes & Conventions

- **Neutrinos:** `14` ($\nu_\mu$), `-14` ($\bar{\nu}_\mu$), `12` ($\nu_e$), `-12` ($\bar{\nu}_e$)
- **Charged leptons:** `13` ($\mu^-$), `-13` ($\mu^+$), `11` ($e^-$), `-11` ($e^+$)
- **Hadrons & photons:** `2212` ($p$), `2112` ($n$), `211` ($\pi^+$), `-211` ($\pi^-$), `111` ($\pi^0$), `22` ($\gamma$)
- **Nuclear ions:** `100ZZZAAAI` (e.g. `1000180400` = ${}^{40}_{18}\text{Ar}$, `1000060120` = ${}^{12}_6\text{C}$)
- **CC vs. NC selection:** For a $\nu_\mu$ beam (`initial_pdg[:, 0] == 14`), **CC** events have an active `final_pdg == 13` ($\mu^-$) and **NC** events have an active outgoing `14` ($\nu_\mu$).
- **Ordinary multiplicity vs. remnant:** Always filter by `final_mask` when summing or counting particles, and read `remnant_present` / `remnant_p4` separately rather than counting padding slots. (When recomputing $\sum P_{\text{final}} + P_{\text{remnant}} - \sum P_{\text{initial}}$ directly from `float32` on-disk arrays, expect `~1e-6 GeV` float32 rounding residuals, while `p4_residual` preserves the exact `< 1e-13 GeV` `float64` closure check.)

### Minimal Python Example

```python
import h5py
import numpy as np

with h5py.File("numu_ar40_events.h5", "r") as f:
    g = f["train"]  # or "val" / "test" for multi-split shards
    init_p4 = g["initial_p4"][:]          # [N, 2, 4]
    final_pdg = g["final_pdg"][:]         # [N, K]
    final_p4 = g["final_p4"][:]           # [N, K, 4]
    final_mask = g["final_mask"][:]       # [N, K]
    rem_p4 = g["remnant_p4"][:]           # [N, 4]

# Incoming neutrino energy E_nu (slot 0)
e_nu = init_p4[:, 0, 0]

# Charged-current leading muon momentum |p_mu|
is_muon = (np.abs(final_pdg) == 13) & final_mask
p3_norm = np.linalg.norm(final_p4[..., 1:4], axis=-1)
p_mu_cc = np.where(is_muon, p3_norm, -1.0).max(axis=1)[is_muon.any(axis=1)]

# Multiplicity of ordinary final-state particles (nuclear remnant is already separate)
multiplicity = final_mask.sum(axis=1)

# 4-momentum closure residual from stored float32 arrays
dp = (final_p4 * final_mask[..., None]).sum(axis=1) + rem_p4 - init_p4.sum(axis=1)
print("Max float32 closure residual [GeV]:", np.linalg.norm(dp, axis=1).max())
```

For a complete runnable script that inspects conservation, remnant properties, and generates a 4-panel PNG figure, run:

```bash
python examples/read_and_plot_h5.py --input numu_ar40_events.h5 --out events_summary.png
```
