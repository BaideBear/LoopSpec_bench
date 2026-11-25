#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/project_env.sh"
cd "$BENCH_PROJECT_ROOT"
root="$BENCH_PROJECT_ROOT/results/wfd_cuda_graph_smoke"
.venvs/tools/bin/python -m bench.run --config configs/wfd_cuda_graph.json \
  --methods wfd --models ouro-1.4b --depths 1 --batches 1 --tokens 8 --repeats 1 \
  --model-root "$BENCH_MODEL_ROOT" --samples "$BENCH_DATA_ROOT/loopspec_bench/fixed_samples.json" \
  --output "$root/main" --gpus 0 --execute
.venvs/tools/bin/python -m bench.report "$root/main" \
  --reference results/a800_20261125/smoke/reference
