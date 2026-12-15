#!/usr/bin/env bash
#SBATCH --job-name=nutmeg_build_shards
#SBATCH --constraint=cpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --time=04:00:00
#SBATCH --output=nutmeg_build_shards_%j.out
#SBATCH --error=nutmeg_build_shards_%j.err
#
# Submit with:
#   sbatch --account=<YOUR_CPU_ACCOUNT> \
#     --export=ALL,NUTMEG_VENV=$SCRATCH/nutmeg-venv,NUTMEG_PLAN=/path/to/plan.json,NUTMEG_DATA_DIR=$SCRATCH/nutmeg_data/m2_shards \
#     clusters/nersc/build_m2_shards.slurm

set -euo pipefail

: "${NUTMEG_VENV:?Set NUTMEG_VENV to your NUTMEG virtualenv path}"
: "${NUTMEG_PLAN:?Set NUTMEG_PLAN to your shard-build plan JSON}"
: "${NUTMEG_DATA_DIR:?Set NUTMEG_DATA_DIR to the output shard directory}"

# shellcheck source=/dev/null
source "$NUTMEG_VENV/bin/activate"

export HDF5_USE_FILE_LOCKING=FALSE
export NUTMEG_NO_BANNER=1
export OMP_NUM_THREADS=1

mkdir -p "$NUTMEG_DATA_DIR"
nutmeg build-shards build \
    --plan "$NUTMEG_PLAN" \
    --outdir "$NUTMEG_DATA_DIR" \
    --workers "${NUTMEG_WORKERS:-16}"
nutmeg build-shards finalize \
    --plan "$NUTMEG_PLAN" \
    --outdir "$NUTMEG_DATA_DIR"
