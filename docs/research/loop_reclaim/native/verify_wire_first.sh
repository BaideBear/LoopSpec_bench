#!/bin/bash
# Independent of pending counterbalanced runs. CPU on n33 only.
set -euo pipefail
: "${LOOP_ROOT:?set LOOP_ROOT on n33}"
D=$(cd "$(dirname "$0")" && pwd)
P="${VIRTUAL_ENV:-$LOOP_ROOT/runtime/.venvs/loopspec}/bin/python"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$D:$D/../../../..:$LOOP_ROOT"
unset PYTHONOPTIMIZE
cd "${1:-$D}"
"$P" -B "$D/wire_live_audit.py" . 101 0 | cmp - wire101_0_audit.json
"$P" -B "$D/wire_live_audit.py" . 101 0 --edits
"$P" -B "$D/wire_first.py" . | cmp - wire_first.json
"$P" -B "$D/wire_first.py" . --table | cmp - wire_first.md
"$P" -B "$D/wire_demand.py" --test
"$P" -B "$D/wire_demand.py" . 101_0 | cmp - wire_demand.json
"$P" -B "$D/wire_demand.py" . 101_0 --table | cmp - wire_demand.md
"$P" -B "$D/wire_limit.py" --test
"$P" -B "$D/wire_limit.py" . 101_0 | cmp - wire_limit.json
"$P" -B "$D/wire_limit.py" . 101_0 --table | cmp - wire_limit.md
"$P" -B "$D/wire_early.py" . 101_0 | cmp - wire_early.json
"$P" -B "$D/wire_early.py" . 101_0 --table | cmp - wire_early.md
tmp=$(mktemp -d)
trap 'rm -f "$tmp/figure.png"; rmdir "$tmp"' EXIT
"$P" -B "$D/wire_first_plot.py" . "$tmp/figure.png"
cmp "$tmp/figure.png" wire_first.png
echo "Validated first order, fixed-calendar bounds and figure."
