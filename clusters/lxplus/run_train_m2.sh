#!/usr/bin/env bash
# HTCondor GPU worker wrapper for NUTMEG multi-channel M2 training.
set -euo pipefail

if [[ $# -lt 3 ]]; then
    echo "Usage: $0 VENV_DIR DATA_DIR RUN_DIR" >&2
    exit 2
fi

VENV_DIR=$1
DATA_DIR=$2
RUN_DIR=$3

# shellcheck source=/dev/null
source "$VENV_DIR/bin/activate"

export HDF5_USE_FILE_LOCKING=FALSE
export NUTMEG_NO_BANNER=1
export M2_FAST_TIER=${M2_FAST_TIER:-exact}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="${_CONDOR_SCRATCH_DIR:-/tmp}/nutmeg_inductor_$$"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1

mkdir -p "$RUN_DIR/tensorboard" "$RUN_DIR/checkpoints" "$TORCHINDUCTOR_CACHE_DIR"
nvidia-smi --query-gpu=index,name,memory.total --format=csv || true

NGPUS=$(python -c "import torch; print(max(1, torch.cuda.device_count()))")
UPDATES=${NUTMEG_UPDATES:-100000}
GLOBAL_BATCH=${NUTMEG_GLOBAL_BATCH:-4096}
MICROBATCH=${NUTMEG_MICROBATCH:-1024}

torchrun --standalone --nproc_per_node="$NGPUS" \
    -m nutmeg.m2.trainer \
    --data-dir "$DATA_DIR" \
    --run-dir "$RUN_DIR" \
    --k-backbone base \
    --updates "$UPDATES" \
    --global-batch "$GLOBAL_BATCH" \
    --microbatch "$MICROBATCH" \
    --theory-penalty-mode t1
