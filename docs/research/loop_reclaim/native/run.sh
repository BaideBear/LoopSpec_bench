#!/bin/bash
# From repo root. Pass the physical GPU ID, seconds, then the Python entry point.
set -euo pipefail
: "${LOOP_ROOT:?point LOOP_ROOT to the n33 Huginn assets}"
export VIRTUAL_ENV="$LOOP_ROOT/runtime/.venvs/loopspec"
export PATH="$LOOP_ROOT/toolchains/cuda-13.0.88/bin:$VIRTUAL_ENV/bin:/usr/bin:/bin"
export LD_LIBRARY_PATH="$LOOP_ROOT/cuda-13.0/compat"
export PYTHONPATH="$PWD"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2
exec "$VIRTUAL_ENV/bin/python" -Bu "$(dirname "$0")/../gpu/guard.py" "$@"
