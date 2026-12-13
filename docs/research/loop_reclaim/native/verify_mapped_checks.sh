#!/bin/bash
# Supplementary fixed-clock diagnostics, swapped order, and rejection fixtures.
set -euo pipefail
: "${LOOP_ROOT:?set LOOP_ROOT on n33}"
D=$(cd "$(dirname "$0")" && pwd)
P="${VIRTUAL_ENV:-$LOOP_ROOT/runtime/.venvs/loopspec}/bin/python"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONPATH="$D:$D/../../../..:$LOOP_ROOT"
unset PYTHONOPTIMIZE
cd "${1:-$D}"
if [[ ${2:-all} != extra ]]
then
    bash "$D/verify_mapped.sh" "$PWD" 84 "${2:-all}"
fi
for name in mapped_grid mapped_ceiling
do
    "$P" -B "$D/$name.py" . | cmp - "$name.json"
    "$P" -B "$D/$name.py" . --table | cmp - "$name.md"
done
"$P" -B "$D/audit_mapped_order.py" . order01 | cmp - order01_audit.json
"$P" -B "$D/audit_mapped_order.py" . order01 --table | cmp - order01.md
"$P" -B "$D/test_mapped_log.py" order01.json
"$P" -B "$D/audit_mapped_fault.py" . mapped_fault01 | cmp - mapped_fault01_audit.json
echo "Matched deadline sensitivity, decision times, order control and rejection fixtures."
