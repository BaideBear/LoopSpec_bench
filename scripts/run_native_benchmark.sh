#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/project_env.sh"
cd "$BENCH_PROJECT_ROOT"

phase="${1:-smoke}"
devices="${2:-0,1,2,3,4,5,6,7}"
read -r -a native_methods <<< "${3:-wfd loopcache loopspec copyloop}"
suffix="${4:-}"
if [[ -n "$suffix" && ! "$suffix" =~ ^[a-zA-Z0-9_-]+$ ]]; then
  printf 'Run suffix must contain only letters, digits, underscores or hyphens.\n' >&2
  exit 2
fi
case "$phase" in
  smoke) tokens=8; repeats=1 ;;
  full) tokens=128; repeats=5 ;;
  *) printf 'Usage: bash scripts/run_native_benchmark.sh [smoke|full] [GPU list] [methods]\n' >&2; exit 2 ;;
esac

run_root="$BENCH_PROJECT_ROOT/results/a800_20261125/$phase${suffix:+_$suffix}"
mkdir -p "$run_root"
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used,driver_version --format=csv > "$run_root/hardware.csv"
for method in "${native_methods[@]}"; do
  uv pip check --python ".venvs/$method/bin/python"
  uv pip freeze --python ".venvs/$method/bin/python" > "$run_root/$method.freeze.txt"
  CUDA_VISIBLE_DEVICES="${devices%%,*}" ".venvs/$method/bin/python" - <<'PY'
import torch, transformers, triton
from torch.nn.attention import SDPBackend, sdpa_kernel
assert torch.cuda.is_available(), 'CUDA is unavailable'
x = torch.randn(1, 16, 16, 128, device='cuda', dtype=torch.float16)
with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
    y = torch.nn.functional.scaled_dot_product_attention(x, x, x, is_causal=True)
torch.cuda.synchronize()
assert torch.isfinite(y).all()
print('CUDA/Flash SDPA OK:', torch.cuda.get_device_name(), torch.__version__,
      torch.version.cuda, transformers.__version__, triton.__version__, flush=True)
PY
done

common=(--model-root "$BENCH_MODEL_ROOT" --samples "$BENCH_DATA_ROOT/loopspec_bench/fixed_samples.json"
        --tokens "$tokens" --gpus "$devices" --execute --retry-failed)
.venvs/tools/bin/python -m bench.run --config configs/reference.json "${common[@]}" \
  --repeats 1 --output "$run_root/reference"
.venvs/tools/bin/python -m bench.run "${common[@]}" --repeats "$repeats" --output "$run_root/main" \
  --methods "${native_methods[@]}"
.venvs/tools/bin/python -m bench.report "$run_root/main" --reference "$run_root/reference"
