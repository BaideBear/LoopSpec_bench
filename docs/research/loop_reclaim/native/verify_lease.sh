#!/bin/bash
# Run on n33 with the same checkout and assets as the measurements.
set -euo pipefail
: "${LOOP_ROOT:?point LOOP_ROOT at the n33 project}"
D=$(cd "$(dirname "$0")" && pwd)
P="${VIRTUAL_ENV:-$LOOP_ROOT/runtime/.venvs/loopspec}/bin/python"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONPATH="$D:$D/../../../..:$LOOP_ROOT"
unset PYTHONOPTIMIZE
cd "${1:-$D}"
last="${2:-90}"
[[ $last -ge 88 && $last -le 90 ]]
if [[ ${3:-all} != new ]]; then
    bash "$D/verify_pool_analysis.sh" "$PWD"
fi
"$P" -B "$D/test_lease.py"
"$P" -B "$D/lease_inputs.py" . | cmp - lease_inputs.json
"$P" -B "$D/lease_index.py" . | cmp - lease_index.json
"$P" -B "$D/lease_index.py" . --table | cmp - lease_index.md
for ((n=88;n<=last;n++)); do
    "$P" -B "$D/audit_lease.py" . "$n" | cmp - "traffic${n}_audit.json"
    "$P" -B "$D/test_lease_log.py" "traffic$n.json"
done
"$P" -B "$D/lease_report.py" . "$last" | cmp - lease_report.json
"$P" -B "$D/lease_report.py" . "$last" --table | cmp - lease_tables.md
"$P" -B "$D/lease_bound.py" . "$last" | cmp - lease_bound.json
"$P" -B "$D/lease_bound.py" . "$last" --table | cmp - lease_bound.md
head -5 lease_report.json
echo "Verified history identities, active loans, every repair, clocks, greedy outputs and paired summaries."
