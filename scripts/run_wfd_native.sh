#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/project_env.sh"
cd "$BENCH_PROJECT_ROOT"
phase="${1:-smoke}"
case "$phase" in
  smoke) tokens=8; repeats=1 ;;
  full) tokens=128; repeats=5 ;;
  *) printf 'Expected smoke or full\n' >&2; exit 2 ;;
esac
run_root="$BENCH_PROJECT_ROOT/results/a800_20261125/${phase}_wfd_torch"
mkdir -p "$run_root"
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used,driver_version --format=csv > "$run_root/hardware.csv"
uv pip check --python .venvs/wfd/bin/python
uv pip freeze --python .venvs/wfd/bin/python > "$run_root/wfd.freeze.txt"
.venvs/tools/bin/python -m bench.run --config configs/native_matrix.json --methods wfd \
  --model-root "$BENCH_MODEL_ROOT" --samples "$BENCH_DATA_ROOT/loopspec_bench/fixed_samples.json" \
  --output "$run_root/main" --gpus 4,5,6,7 --tokens "$tokens" --repeats "$repeats" --execute --retry-failed
.venvs/tools/bin/python -m bench.report "$run_root/main" \
  --reference "results/a800_20261125/$phase/reference"
