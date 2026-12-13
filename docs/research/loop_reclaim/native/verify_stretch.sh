#!/bin/bash
# n33 only. Reconstruct both horizons without touching any CUDA device.
set -euo pipefail
: "${LOOP_ROOT:?set LOOP_ROOT on n33}"
D=$(cd "$(dirname "$0")" && pwd)
P="${VIRTUAL_ENV:-$LOOP_ROOT/runtime/.venvs/loopspec}/bin/python"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONPATH="$D:$D/../../../..:$LOOP_ROOT"
unset PYTHONOPTIMIZE
cd "${1:-$D}"
last="${2:-93}"
[[ $last == 92 || $last == 93 ]]
if [[ ${3:-all} != new ]]; then
    bash "$D/verify_spend.sh" "$PWD" 93
fi
"$P" -B "$D/test_stretch.py"
for ((n=92;n<=last;n++)); do
    "$P" -B "$D/audit_stretch.py" . "$n" | cmp - "stretch${n}_audit.json"
    "$P" -B "$D/audit_stretch.py" . "$n" --edits
done
"$P" -B "$D/stretch_report.py" . "$last" | cmp - stretch_report.json
"$P" -B "$D/stretch_report.py" . "$last" --table | cmp - stretch_tables.md
"$P" -B "$D/stretch_floor.py" --test
"$P" -B "$D/stretch_floor.py" . "$last" | cmp - stretch_floor.json
"$P" -B "$D/stretch_floor.py" . "$last" --table | cmp - stretch_floor.md
if [[ "$last" == 93 ]]; then
    "$P" -B "$D/stretch_bandwidth.py" . | cmp - stretch_bandwidth.json
    "$P" -B "$D/stretch_bandwidth.py" . --table | cmp - stretch_bandwidth.md
fi
head -7 stretch_report.json
echo "Verified paired arrival clocks, emissions and frame ownership."
