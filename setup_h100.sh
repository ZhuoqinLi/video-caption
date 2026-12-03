#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export TORCH_CUDA_ARCH_LIST="9.0"
export PYTHONNOUSERSITE=1
if [[ -z ${PLANEFUSE_PYTHON:-} ]]; then
    python3 -m venv .venv
    PLANEFUSE_PYTHON="$PWD/.venv/bin/python"
fi
python="$PLANEFUSE_PYTHON"
if [[ ${PLANEFUSE_USE_EXISTING_ENV:-0} != 1 ]]; then
    "$python" -m pip install --upgrade pip
    "$python" -m pip install 'torch==2.9.1' --index-url "${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
    "$python" -m pip install -r requirements.txt
fi
"$python" engine/build_planefuse_rowpack.py
"$python" check_env.py --rowpack-only
printf '%s\n' 'Setup complete. Run bash run_h100_all.sh --gpus 0,1,2,3,4,5,6,7'
