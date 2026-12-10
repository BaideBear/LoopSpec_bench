#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/project_env.sh"
cd "$BENCH_PROJECT_ROOT"
.venvs/tools/bin/python scripts/configure_cuda_toolkits.py
.venvs/tools/bin/python - <<'PY'
from bench.common import read_json, write_json
config = read_json('configs/matrix.json')
config.update(methods=['loopspec', 'copyloop'], server_max_total_tokens=8192)
write_json('local/preparation/server_matrix_8192.json', config)
PY
run_root="$BENCH_PROJECT_ROOT/results/a800_20261125/full_servers_8192"
mkdir -p "$run_root"
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used,driver_version --format=csv > "$run_root/hardware.csv"
for method in loopspec copyloop; do
  uv pip check --python ".venvs/$method/bin/python"
  uv pip freeze --python ".venvs/$method/bin/python" > "$run_root/$method.freeze.txt"
done
.venvs/tools/bin/python -m bench.run --config local/preparation/server_matrix_8192.json \
  --model-root "$BENCH_MODEL_ROOT" --samples "$BENCH_DATA_ROOT/loopspec_bench/fixed_samples.json" \
  --output "$run_root/main" --gpus 4,5,6,7 --execute --retry-failed
.venvs/tools/bin/python -m bench.report "$run_root/main" \
  --reference results/a800_20261125/full/reference
