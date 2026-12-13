#!/bin/bash
# Run in the n33 archive or a reconstruction of it. All checks here are CPU-only.
set -euo pipefail
: "${LOOP_ROOT:?set LOOP_ROOT on n33}"
D=$(cd "$(dirname "$0")" && pwd)
P="${VIRTUAL_ENV:-$LOOP_ROOT/runtime/.venvs/loopspec}/bin/python"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONPATH="$D:$D/../../../..:$LOOP_ROOT"
unset PYTHONOPTIMIZE
cd "${1:-$D}"
last="${2:-96}"
[[ $last -eq 95 || $last -eq 96 ]]
if [[ ${3:-all} != new ]]; then
    bash "$D/verify_eot.sh" "$PWD" 96
fi
"$P" -B "$D/test_pace.py"
for ((n=95;n<=last;n++)); do
    "$P" -B "$D/audit_pace.py" . "$n" | cmp - "pace${n}_audit.json"
    "$P" -B "$D/audit_pace.py" . "$n" --edits
done
"$P" -B "$D/pace_report.py" . "$last" | cmp - pace_report.json
"$P" -B "$D/pace_report.py" . "$last" --table | cmp - pace_tables.md
if [[ "$last" -eq 96 ]]; then
    "$P" -B "$D/pace_floor.py" --test
    "$P" -B "$D/pace_floor.py" . | cmp - pace_floor.json
    "$P" -B "$D/pace_floor.py" . --table | cmp - pace_floor.md
    "$P" -B "$D/pace_plot.py" . | cmp - pace_summary.png
fi
head -3 pace_tables.md
echo "Checked measured FIFO rate controls through $last."
