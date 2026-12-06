#!/usr/bin/env bash
# Watch the latest NUTMEG Slurm log or training_log.csv in a run directory.
# Usage: bash clusters/nersc/watch_training_log.sh /path/to/run_dir
set -euo pipefail

RUN_DIR=${1:?Usage: $0 RUN_DIR}
if [[ -f "$RUN_DIR/training_log.csv" ]]; then
    exec tail -n 30 -f "$RUN_DIR/training_log.csv"
fi
LATEST_OUT=$(ls -t "$RUN_DIR"/slurm_*.out "$RUN_DIR"/*.out 2>/dev/null | head -n 1 || true)
if [[ -n "$LATEST_OUT" ]]; then
    echo "Following $LATEST_OUT..."
    exec tail -n 40 -f "$LATEST_OUT"
fi
echo "No training_log.csv or *.out logs found yet in $RUN_DIR" >&2
exit 1
