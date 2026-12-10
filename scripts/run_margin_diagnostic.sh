#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/project_env.sh"
cd "$BENCH_PROJECT_ROOT"
gpu_memory_used="$(nvidia-smi -i 4 --query-gpu=memory.used --format=csv,noheader,nounits)"
if (( gpu_memory_used > 128 )); then
  printf 'GPU 4 is occupied; defer the diagnostic.\n' >&2
  exit 2
fi
export CUDA_VISIBLE_DEVICES=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
.venvs/wfd/bin/python scripts/diagnose_greedy_margin.py
