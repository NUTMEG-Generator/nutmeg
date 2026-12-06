#!/usr/bin/env bash
# Launch TensorBoard on a Perlmutter login node for SSH port forwarding.
# Usage: bash clusters/nersc/start_tensorboard.sh /path/to/tensorboard_dir [port]
set -euo pipefail

LOGDIR=${1:?Usage: $0 LOGDIR [PORT]}
PORT=${2:-6006}

echo "Starting TensorBoard on 127.0.0.1:${PORT} for ${LOGDIR}"
echo "Forward from your laptop with: ssh -L ${PORT}:127.0.0.1:${PORT} <user>@perlmutter.nersc.gov"
exec tensorboard --logdir "$LOGDIR" --host 127.0.0.1 --port "$PORT"
