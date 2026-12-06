#!/usr/bin/env bash
#SBATCH --job-name=nutmeg_validate
#SBATCH --constraint=gpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=32
#SBATCH --time=02:00:00
#SBATCH --output=nutmeg_validate_%j.out
#SBATCH --error=nutmeg_validate_%j.err
#
# Submit with:
#   sbatch --account=<YOUR_GPU_ACCOUNT> \
#     --export=ALL,NUTMEG_VENV=$SCRATCH/nutmeg-venv,NUTMEG_CKPT=/path/to/step_0100000.pt,NUTMEG_DATA_DIR=/path/to/m2_shards,NUTMEG_OUT_DIR=/path/to/val_out \
#     clusters/nersc/validate_m2.slurm

set -euo pipefail

: "${NUTMEG_VENV:?Set NUTMEG_VENV to your NUTMEG virtualenv path}"
: "${NUTMEG_CKPT:?Set NUTMEG_CKPT to the checkpoint .pt path}"
: "${NUTMEG_DATA_DIR:?Set NUTMEG_DATA_DIR to the M2 shard directory}"
: "${NUTMEG_OUT_DIR:?Set NUTMEG_OUT_DIR to the validation output directory}"

# shellcheck source=/dev/null
source "$NUTMEG_VENV/bin/activate"

export HDF5_USE_FILE_LOCKING=FALSE
export NUTMEG_NO_BANNER=1

mkdir -p "$NUTMEG_OUT_DIR"
nutmeg validate \
    --checkpoint "$NUTMEG_CKPT" \
    --data-dir "$NUTMEG_DATA_DIR" \
    --out-dir "$NUTMEG_OUT_DIR" \
    --channels "${NUTMEG_CHANNELS:-nu14_Ar40,nu-14_Ar40,nu12_Ar40,nu14_C12,nu-12_O16,nu14_p}"
