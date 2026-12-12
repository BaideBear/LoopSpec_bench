#!/bin/bash
# Run from the directory containing this script. External files are read-only.
set -euo pipefail
: "${LOOP_ROOT:?point LOOP_ROOT to the existing H800 assets}"
: "${LOOPMAX_SRC:?point LOOPMAX_SRC to a clean LoopMax 4b63e10 checkout}"
cd "$(dirname "$0")"
export PYTHONPATH="$LOOPMAX_SRC:$PWD"
export VIRTUAL_ENV="$LOOP_ROOT/runtime/.venvs/loopmax"
export PATH="$LOOP_ROOT/toolchains/cuda-13.0.88/bin:$VIRTUAL_ENV/bin:/usr/bin:/bin"
export LD_LIBRARY_PATH="$LOOP_ROOT/cuda-13.0/compat"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LOOPMAX_BLOCKS=1 OMP_NUM_THREADS=2
export TMPDIR="$PWD/tmp" TRITON_CACHE_DIR="$PWD/tmp/triton" CUDA_CACHE_PATH="$PWD/tmp/cuda"
mkdir -p "$TMPDIR"
exec "$VIRTUAL_ENV/bin/python" -Bu guard.py "$@"
