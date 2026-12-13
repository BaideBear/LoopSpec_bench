#!/bin/bash
# CPU compilation on n33 only. Run from project root.
set -euo pipefail
: "${LOOP_ROOT:?set cluster root}"
D=$(cd "$(dirname "$0")" && pwd)
C="$LOOP_ROOT/toolchains/cuda-13.0.88"
export CUDA_VISIBLE_DEVICES=""
"$C/bin/nvcc" -std=c++17 -O3 -arch=sm_90 --shared --cudart shared -Xcompiler -fPIC \
    -I"$C/include/cccl" -Xlinker -rpath -Xlinker "$C/lib64" "$D/wire_frames.cu" -o "${1:-wire_frames.so}"
