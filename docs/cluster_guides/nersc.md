# Running NUTMEG on NERSC Perlmutter (Slurm + Multi-Node A100 DDP)

Community guide and Slurm templates for building multi-channel shards, running 4×/8×A100 DDP training, launching physics validation, and monitoring TensorBoard on **NERSC Perlmutter**.

Ready-to-customize Slurm scripts live in [`clusters/nersc/`](../../clusters/nersc/).

---

## 1. Environment Setup on Perlmutter

Perlmutter provides optimized PyTorch modules (`module load pytorch`), or you can install a custom virtualenv in `$SCRATCH` or `$CFS`:

```bash
export NUTMEG_REPO="$SCRATCH/nutmeg"
export NUTMEG_VENV="$SCRATCH/nutmeg-venv"
git clone https://github.com/NUTMEG-Generator/nutmeg.git "$NUTMEG_REPO"
cd "$NUTMEG_REPO"

module load pytorch
python -m venv --system-site-packages "$NUTMEG_VENV"
source "$NUTMEG_VENV/bin/activate"
pip install --no-build-isolation --no-deps -e .
pip install h5py uproot awkward huggingface-hub pyyaml matplotlib tensorboard
```

Verify installation on a GPU node (never run GPU workloads on login nodes):

```bash
salloc --nodes=1 --qos=interactive --time=00:30:00 --constraint=gpu --gpus=4 --account="$SLURM_ACCOUNT"
nutmeg info --check-cuda
```

---

## 2. Building Multi-Channel M2 Shards

Generate a shard-build plan JSON, then submit `clusters/nersc/build_m2_shards.slurm` on a CPU node (which executes `nutmeg build-shards build` followed by `nutmeg build-shards finalize`):

```bash
nutmeg build-shards plan --out "$SCRATCH/nutmeg_data/plan.json"

sbatch --account="$SLURM_ACCOUNT" \
  --export=ALL,NUTMEG_VENV="$SCRATCH/nutmeg-venv",NUTMEG_PLAN="$SCRATCH/nutmeg_data/plan.json",NUTMEG_DATA_DIR="$SCRATCH/nutmeg_data/m2_shards" \
  clusters/nersc/build_m2_shards.slurm
```

---

## 3. Multi-Node 8×A100 DDP Training

`clusters/nersc/train_m2_multinode.slurm` launches 2-node (8×A100-80GB) DDP training with NUTMEG's promoted `M2_FAST_TIER=exact` speed optimizations (or `M2_FAST_TIER=bf16` for selective Tensor-Core BF16 on high-energy 50 GeV runs), persistent node-local TorchInductor cache, native `RateHeadM2`, and default Born `T1` theory regularization:

```bash
sbatch --account="$SLURM_ACCOUNT" \
  --export=ALL,NUTMEG_VENV="$SCRATCH/nutmeg-venv",NUTMEG_DATA_DIR="$SCRATCH/nutmeg_data/m2_shards",NUTMEG_RUN_DIR="$SCRATCH/nutmeg_runs/m2_8gpu" \
  clusters/nersc/train_m2_multinode.slurm
```

Key runtime tips on Perlmutter:
- Keep `TORCHINDUCTOR_CACHE_DIR` on fast local `/tmp` or `$SCRATCH` (never `$HOME`).
- Set `HDF5_USE_FILE_LOCKING=FALSE` and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- Store long-lived checkpoints and datasets on `$CFS` (Community File System); treat `$SCRATCH` as high-throughput working storage subject to purge policies.

---

## 4. Physics Validation & TensorBoard Monitoring

```bash
# Run multi-channel physics validation on a GPU node
sbatch --account="$SLURM_ACCOUNT" \
  --export=ALL,NUTMEG_VENV="$SCRATCH/nutmeg-venv",NUTMEG_CKPT="$SCRATCH/nutmeg_runs/m2_8gpu/checkpoints/step_0080000.pt",NUTMEG_DATA_DIR="$SCRATCH/nutmeg_data/m2_shards",NUTMEG_OUT_DIR="$SCRATCH/nutmeg_val/step80k" \
  clusters/nersc/validate_m2.slurm

# Watch training progress from a login node
bash clusters/nersc/watch_training_log.sh "$SCRATCH/nutmeg_runs/m2_8gpu"

# Start TensorBoard (forward port 6006 over SSH: ssh -L 6006:localhost:6006 perlmutter)
bash clusters/nersc/start_tensorboard.sh "$SCRATCH/nutmeg_runs/m2_8gpu/tensorboard" 6006
```
