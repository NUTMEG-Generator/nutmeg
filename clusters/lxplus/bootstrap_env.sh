#!/usr/bin/env bash
# Bootstrap a standalone NUTMEG Python environment on CERN LXPLUS.
set -euo pipefail

REPO_DIR=${NUTMEG_REPO:-$(cd -- "$(dirname -- "$0")/../.." && pwd)}
VENV_DIR=${NUTMEG_VENV:-"$REPO_DIR/.venv-lxplus"}
PY_VER=${NUTMEG_PYTHON:-3.12}
CUDA_INDEX=${NUTMEG_TORCH_INDEX:-https://download.pytorch.org/whl/cu124}

if ! command -v uv >/dev/null 2>&1; then
    echo "Installing uv into ~/.local/bin..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

echo "Creating virtualenv at $VENV_DIR (Python $PY_VER)..."
uv venv --python "$PY_VER" "$VENV_DIR"
# shellcheck source=/dev/null
source "$VENV_DIR/bin/activate"

echo "Installing CUDA PyTorch from $CUDA_INDEX..."
uv pip install torch --index-url "$CUDA_INDEX"

echo "Installing NUTMEG from $REPO_DIR..."
uv pip install -e "$REPO_DIR[dev]"

NUTMEG_NO_BANNER=1 nutmeg info
echo "Bootstrap complete. Activate with: source $VENV_DIR/bin/activate"
