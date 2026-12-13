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
    bash "$D/verify_stretch.sh" "$PWD" 93
fi
"$P" -B "$D/test_cap.py"
for ((n=92;n<=last;n++)); do
    "$P" -B "$D/audit_cap.py" . "$n" | cmp - "caps${n}_audit.json"
    "$P" -B "$D/audit_cap.py" . "$n" --edits
done
"$P" -B "$D/cap_report.py" . "$last" | cmp - cap_report.json
"$P" -B "$D/cap_report.py" . "$last" --table | cmp - cap_tables.md
if [[ $last == 93 ]]; then
    "$P" -B "$D/cap_plot.py" . | cmp - cap_summary.png
fi
head -7 cap_report.json
echo "Verified every recovery threshold and matched timing."
