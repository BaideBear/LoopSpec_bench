#!/usr/bin/env bash
# Source after preparing the project-local CUDA 13.0 compiler.
source "$(dirname -- "${BASH_SOURCE[0]}")/project_env.sh"
export CUDA_HOME="$BENCH_PROJECT_ROOT/local/ifm/cuda130/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST=8.0
export MAX_JOBS=2
export HF_HUB_DISABLE_XET=1
export HF_XET_CHUNK_CACHE_SIZE_BYTES=0
export NO_PROXY=127.0.0.1,localhost
export no_proxy=127.0.0.1,localhost
