#!/usr/bin/env bash
#SBATCH --job-name=nutmeg_m2_8gpu
#SBATCH --constraint=gpu&hbm80g
#SBATCH --qos=regular
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=128
#SBATCH --time=12:00:00
#SBATCH --output=nutmeg_m2_8gpu_%j.out
#SBATCH --error=nutmeg_m2_8gpu_%j.err
#
# Multi-node 8xA100-80GB DDP training template for NUTMEG M2.
# Submit with:
#   sbatch --account=<YOUR_GPU_ACCOUNT> \
#     --export=ALL,NUTMEG_VENV=$SCRATCH/nutmeg-venv,NUTMEG_DATA_DIR=$SCRATCH/nutmeg_data/m2_shards,NUTMEG_RUN_DIR=$SCRATCH/nutmeg_runs/m2_run1 \
#     clusters/nersc/train_m2_multinode.slurm

set -euo pipefail

: "${NUTMEG_VENV:?Set NUTMEG_VENV to your NUTMEG virtualenv path}"
: "${NUTMEG_DATA_DIR:?Set NUTMEG_DATA_DIR to your built M2 shard directory}"
: "${NUTMEG_RUN_DIR:?Set NUTMEG_RUN_DIR to your output training run directory}"

UPDATES=${NUTMEG_UPDATES:-100000}
GLOBAL_BATCH=${NUTMEG_GLOBAL_BATCH:-8192}
MICROBATCH=${NUTMEG_MICROBATCH:-1024}
LR_K=${NUTMEG_LR_K:-2.828e-3}
LR_C=${NUTMEG_LR_C:-1.414e-3}
WARMUP_STEPS=${NUTMEG_WARMUP_STEPS:-600}
THEORY_MODE=${NUTMEG_THEORY_MODE:-t1}

mapfile -t NODES < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
MASTER_ADDR=${NODES[0]}
MASTER_PORT=$((29500 + (${SLURM_JOB_ID:-4321} % 10000)))
NNODES=${#NODES[@]}

mkdir -p "$NUTMEG_RUN_DIR/tensorboard" "$NUTMEG_RUN_DIR/checkpoints"
echo "[$(date -Is)] NUTMEG M2 DDP: nodes=$NNODES master=${MASTER_ADDR}:${MASTER_PORT} data=$NUTMEG_DATA_DIR run=$NUTMEG_RUN_DIR"

srun --nodes="$NNODES" --ntasks="$NNODES" --ntasks-per-node=1 \
  --cpus-per-task=128 --gpus-per-task=4 --cpu-bind=cores --kill-on-bad-exit=1 --exact \
  bash -lc '
    set -euo pipefail
    source "'"$NUTMEG_VENV"'/bin/activate"
    CACHE="/tmp/nutmeg_inductor_'"${SLURM_JOB_ID:-local}"'_n${SLURM_NODEID:-0}"
    mkdir -p "$CACHE"
    export TORCHINDUCTOR_CACHE_DIR="$CACHE"
    export TORCHINDUCTOR_FX_GRAPH_CACHE=1
    export TORCHINDUCTOR_AUTOGRAD_CACHE=1
    export M2_FAST_TIER="${M2_FAST_TIER:-exact}"
    export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    export HDF5_USE_FILE_LOCKING=FALSE
    export NUTMEG_NO_BANNER=1
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1

    if [[ "${SLURM_PROCID:-0}" -eq 0 ]]; then
      nvidia-smi --query-gpu=index,name,memory.total --format=csv
    fi

    torchrun \
      --nnodes="'"$NNODES"'" \
      --nproc_per_node=4 \
      --node_rank="${SLURM_PROCID}" \
      --master_addr="'"$MASTER_ADDR"'" \
      --master_port="'"$MASTER_PORT"'" \
      -m nutmeg.m2.trainer \
      --data-dir "'"$NUTMEG_DATA_DIR"'" \
      --run-dir "'"$NUTMEG_RUN_DIR"'" \
      --k-backbone base \
      --updates "'"$UPDATES"'" \
      --global-batch "'"$GLOBAL_BATCH"'" \
      --microbatch "'"$MICROBATCH"'" \
      --lr-k "'"$LR_K"'" \
      --lr-c "'"$LR_C"'" \
      --warmup-steps "'"$WARMUP_STEPS"'" \
      --theory-penalty-mode "'"$THEORY_MODE"'"
  '
