#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export TORCH_CUDA_ARCH_LIST="9.0" PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec "${PLANEFUSE_PYTHON:-$PWD/.venv/bin/python}" -u run_h100.py "$@"
