#!/bin/bash
# Run on n33 after checking the mapped logs. No accelerator is necessary.
set -euo pipefail
: "${LOOP_ROOT:?set LOOP_ROOT on n33}"
D=$(cd "$(dirname "$0")" && pwd)
P="${VIRTUAL_ENV:-$LOOP_ROOT/runtime/.venvs/loopspec}/bin/python"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONPATH="$D:$D/../../../..:$LOOP_ROOT"
unset PYTHONOPTIMIZE
cd "${1:-$D}"
if [[ ${2:-all} != gaps ]]
then
    bash "$D/verify_mapped_checks.sh" "$PWD" "${2:-all}"
fi
for name in live_gaps live_capacity
do
    "$P" -B "$D/$name.py" . | cmp - "$name.json"
    "$P" -B "$D/$name.py" . --table | cmp - "$name.md"
done
echo "Reproduced step dependencies and simultaneous fixed-clock capacity."
