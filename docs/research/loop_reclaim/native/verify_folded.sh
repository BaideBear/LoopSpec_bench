#!/bin/bash
set -euo pipefail
: "${LOOP_ROOT:?set LOOP_ROOT on n33}"
D=$(cd "$(dirname "$0")" && pwd)
P="${VIRTUAL_ENV:-$LOOP_ROOT/runtime/.venvs/loopspec}/bin/python"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONPATH="$D:$D/../../../..:$LOOP_ROOT"
unset PYTHONOPTIMIZE
cd "${1:-$D}"
if [[ ${2:-all} != new ]]; then
    bash "$D/verify_pace.sh" "$PWD" 96
fi
"$P" -B "$D/folded_report.py" . | cmp - folded_report.json
"$P" -B "$D/folded_report.py" . --table | cmp - folded_tables.md
head -3 folded_tables.md
echo "Checked recorded reconstruction results."
