#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_NAME="${1:-pommerman311}"
PLAYGROUND_COMMIT="5315f6da378f495737dfe34a4ba7f50c84423ce7"
PLAYGROUND_DIR="$PROJECT_DIR/.vendor/playground-py311"
PATCH="$PROJECT_DIR/scripts/playground-py311.patch"

source "$HOME/miniconda3/etc/profile.d/conda.sh"
if ! conda env list | awk '{print $1}' | grep -Fxq "$ENV_NAME"; then
    conda create -n "$ENV_NAME" python=3.11 pip -y
fi
conda activate "$ENV_NAME"
if [[ "$(python -c 'import sys; print(sys.version_info[:2] == (3, 11))')" != "True" ]]; then
    echo "Use a separate Python 3.11 environment." >&2
    exit 1
fi

python -m pip install -r "$PROJECT_DIR/requirements.txt"
python -m pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu126

mkdir -p "$PROJECT_DIR/.vendor"
if [[ ! -d "$PLAYGROUND_DIR/.git" ]]; then
    git clone https://github.com/MultiAgentLearning/playground.git "$PLAYGROUND_DIR"
    git -C "$PLAYGROUND_DIR" checkout --detach "$PLAYGROUND_COMMIT"
fi
if [[ "$(git -C "$PLAYGROUND_DIR" rev-parse HEAD)" != "$PLAYGROUND_COMMIT" ]]; then
    echo "Expected Playground at $PLAYGROUND_COMMIT in $PLAYGROUND_DIR" >&2
    exit 1
fi

if git -C "$PLAYGROUND_DIR" apply --check "$PATCH" 2>/dev/null; then
    git -C "$PLAYGROUND_DIR" apply "$PATCH"
else
    git -C "$PLAYGROUND_DIR" apply --reverse --check "$PATCH"
fi
python -m pip install --no-deps --no-build-isolation "$PLAYGROUND_DIR"
python -m pip check
python -c "import pommerman, torch; print('Pommerman:', pommerman.REGISTRY[0]); print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available())"
