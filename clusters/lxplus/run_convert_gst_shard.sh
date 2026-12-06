#!/usr/bin/env bash
# HTCondor worker wrapper: convert GENIE GST or NUISFLAT ROOT trees into v2 HDF5 shards.
set -euo pipefail

if [[ $# -lt 4 ]]; then
    echo "Usage: $0 VENV_DIR INPUT_DIR OUTPUT_DIR PREFIX [gst|nuisflat]" >&2
    exit 2
fi

VENV_DIR=$1
INPUT_DIR=$2
OUTPUT_DIR=$3
PREFIX=$4
INPUT_FORMAT=${5:-gst}
WORKERS=${NUTMEG_WORKERS:-4}
TARGET_EVENTS=${NUTMEG_TARGET_EVENTS_PER_SHARD:-500000}

# shellcheck source=/dev/null
source "$VENV_DIR/bin/activate"

export HDF5_USE_FILE_LOCKING=FALSE
export NUTMEG_NO_BANNER=1
export OMP_NUM_THREADS=1

STAGE_OUT="${_CONDOR_SCRATCH_DIR:-/tmp}/nutmeg_stage_${PREFIX}_$$"
mkdir -p "$STAGE_OUT" "$OUTPUT_DIR"

if [[ "$INPUT_FORMAT" == "nuisflat" ]]; then
    nutmeg convert-nuisflat \
        --input-dir "$INPUT_DIR" \
        --output-dir "$STAGE_OUT" \
        --prefix "$PREFIX" \
        --target-events-per-shard "$TARGET_EVENTS" \
        --nuisflat-rate auto \
        --workers "$WORKERS"
else
    nutmeg convert-gst \
        --input-dir "$INPUT_DIR" \
        --output-dir "$STAGE_OUT" \
        --prefix "$PREFIX" \
        --target-events-per-shard "$TARGET_EVENTS" \
        --workers "$WORKERS"
fi

echo "Copying finalized v2 HDF5 shards to $OUTPUT_DIR..."
cp -a "$STAGE_OUT"/. "$OUTPUT_DIR"/
rm -rf "$STAGE_OUT"
echo "Conversion complete: $OUTPUT_DIR"
