#!/bin/bash
# Pass the final matched queue, with both measured orders present.
set -euo pipefail
: "${LOOP_ROOT:?set LOOP_ROOT on n33}"
D=$(cd "$(dirname "$0")" && pwd)
P="${VIRTUAL_ENV:-$LOOP_ROOT/runtime/.venvs/loopspec}/bin/python"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$D:$D/../../../..:$LOOP_ROOT"
unset PYTHONOPTIMIZE
cd "${1:-$D}"
last=${2:-102}
[[ "$last" -ge 101 && "$last" -le 102 ]]
bash "$D/verify_wire.sh" "$PWD" "${3:--}"
for ((n=101;n<=last;n++)); do
    for o in 0 1; do
        "$P" -B "$D/wire_live_audit.py" . "$n" "$o" | cmp - "wire${n}_${o}_audit.json"
        "$P" -B "$D/wire_live_audit.py" . "$n" "$o" --edits
    done
done
for k in live_report sensitivity; do
    "$P" -B "$D/wire_$k.py" . "$last" | cmp - "wire_$k.json"
    "$P" -B "$D/wire_$k.py" . "$last" --table | cmp - "wire_$k.md"
done
head -4 wire_live_report.md
echo "Verified live packet recovery through $last."
