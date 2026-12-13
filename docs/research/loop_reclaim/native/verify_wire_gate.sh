#!/bin/bash
# Run only on the cluster. The following are CPU checks and the original prefix retrospective.
set -euo pipefail
: "${LOOP_ROOT:?set LOOP_ROOT on n33}"
D=$(cd "$(dirname "$0")" && pwd)
P="${VIRTUAL_ENV:-$LOOP_ROOT/runtime/.venvs/loopspec}/bin/python"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$D:$D/../../../..:$LOOP_ROOT"
unset PYTHONOPTIMIZE
cd "${1:-$D}"
"$P" -B "$D/gate_inputs.py" . | cmp - gate_inputs.json
"$P" -B "$D/gate_test.py" . | cmp - gate_test.json
"$P" -B "$D/gate_value.py" --test
"$P" -B "$D/gate_envelope.py" --test
for k in value clock envelope; do
    "$P" -B "$D/gate_$k.py" . wire101_0 | cmp - "gate_$k.json"
    "$P" -B "$D/gate_$k.py" . wire101_0 --table | cmp - "gate_$k.md"
done
tmp=$(mktemp -d)
trap 'rm -f "$tmp/figure.png"; rmdir "$tmp"' EXIT
"$P" -B "$D/gate_plot.py" . "$tmp/figure.png"
cmp "$tmp/figure.png" gate_example.png
echo "Verified gate eligibility tests, retrospective clocks and request illustration."
