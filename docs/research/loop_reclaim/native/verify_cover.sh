#!/bin/bash
# Verify the two diagnostic repeats after verifying the primary results.
set -euo pipefail
: "${LOOP_ROOT:?set LOOP_ROOT on n33}"
D=$(cd "$(dirname "$0")" && pwd)
P="${VIRTUAL_ENV:-$LOOP_ROOT/runtime/.venvs/loopspec}/bin/python"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONPATH="$D:$D/../../../..:$LOOP_ROOT"
unset PYTHONOPTIMIZE
cd "${1:-$D}"
last="${2:-90}"
[[ "$last" == 89 || "$last" == 90 ]]
if [[ ${3:-all} != new ]]; then
    bash "$D/verify_lease.sh" "$PWD" 90
fi
"$P" -B "$D/test_cover.py"
for ((n=89;n<=last;n++)); do
    "$P" -B "$D/audit_cover.py" . "$n" | cmp - "cover${n}_audit.json"
    "$P" -B "$D/audit_cover.py" . "$n" --edits
done
"$P" -B "$D/cover_report.py" . "$last" | cmp - cover_report.json
"$P" -B "$D/cover_report.py" . "$last" --table | cmp - cover_tables.md
if [[ "$last" == 90 ]]; then
    "$P" -B "$D/cover_margin.py" . | cmp - cover_margin.json
    "$P" -B "$D/cover_margin.py" . --table | cmp - cover_margin.md
    tmp=$(mktemp -d)
    trap 'rm -f "$tmp/continuity.png" && rmdir "$tmp"' EXIT
    "$P" -B "$D/lease_plot.py" . "$tmp/continuity.png"
    cmp "$tmp/continuity.png" lease_continuity.png
fi
head -5 cover_report.json
echo "Matched compact schedules, stall intervals, physical histories, R32 outputs and tables."
