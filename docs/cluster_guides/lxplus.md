# Running NUTMEG on CERN LXPLUS (HTCondor + EOS)

Community guide and templates for running **NUTMEG** data conversion (GENIE GST / NUISANCE flat ROOT → v2 HDF5), physics validation, and GPU training on **CERN LXPLUS / HTCondor** with EOS storage.

Ready-to-customize submission templates live in [`clusters/lxplus/`](../../clusters/lxplus/).

---

## 1. Environment Setup on LXPLUS

Install NUTMEG in an AFS work area or EOS project directory (avoid placing large virtualenvs in small AFS home quotas):

```bash
export NUTMEG_HOME="/afs/cern.ch/work/${USER:0:1}/${USER}/nutmeg"
git clone https://github.com/NUTMEG-Generator/nutmeg.git "$NUTMEG_HOME"
cd "$NUTMEG_HOME"
bash clusters/lxplus/bootstrap_env.sh
```

`bootstrap_env.sh` creates a clean Python 3.12 virtual environment at `$NUTMEG_HOME/.venv-lxplus` with CUDA-enabled PyTorch and installs `nutmeg-generator[dev]`.

---

## 2. Converting GENIE GST or NUISFLAT Trees on HTCondor

Use `clusters/lxplus/convert_gst_htcondor.sub` and `clusters/lxplus/run_convert_gst_shard.sh` to fan out ROOT → v2 HDF5 conversion across HTCondor CPU workers and write validated shards to EOS:

```bash
export NUTMEG_VENV="$NUTMEG_HOME/.venv-lxplus"
export NUTMEG_INPUT_DIR="/eos/user/${USER:0:1}/${USER}/genie_gst/numu_ar40"
export NUTMEG_OUTPUT_DIR="/eos/user/${USER:0:1}/${USER}/nutmeg_h5/numu_ar40"
export NUTMEG_PREFIX="numu_ar40"

mkdir -p logs
condor_submit clusters/lxplus/convert_gst_htcondor.sub \
  venv_dir="$NUTMEG_VENV" \
  input_dir="$NUTMEG_INPUT_DIR" \
  output_dir="$NUTMEG_OUTPUT_DIR" \
  prefix="$NUTMEG_PREFIX" \
  input_format="gst"
```

For NUISANCE flat files (NuWro, NEUT, GiBUU, GENIE NUISFLAT), pass `input_format="nuisflat"`.

> **EOS best practices:** Set `HDF5_USE_FILE_LOCKING=FALSE` and stage outputs on local worker scratch (`$_CONDOR_SCRATCH_DIR`) before copying finalized shards to EOS with `xrdcp` or `cp`.

---

## 3. GPU Training on LXPLUS HTCondor

Submit single- or multi-GPU M2 training jobs via `clusters/lxplus/train_m2_htcondor.sub`:

```bash
mkdir -p logs
condor_submit clusters/lxplus/train_m2_htcondor.sub \
  venv_dir="$NUTMEG_HOME/.venv-lxplus" \
  data_dir="/eos/user/${USER:0:1}/${USER}/nutmeg_shards/m2_data" \
  run_dir="/eos/user/${USER:0:1}/${USER}/nutmeg_runs/m2_run1" \
  job_flavour="nextweek"
```

Practical LXPLUS HTCondor tips:
- Set `+JobFlavour = "testmatch"` (3 days) or `"nextweek"` (7 days) for long runs; NUTMEG automatically resumes from `checkpoint.pt` if requeued.
- HTCondor limits concurrent top-tier GPU jobs (A100/H100) per user; check `condor_q` to monitor queue state.
- Use `export NUTMEG_NO_BANNER=1` (already set in the templates) to keep `.out`/`.err` batch logs clean.
