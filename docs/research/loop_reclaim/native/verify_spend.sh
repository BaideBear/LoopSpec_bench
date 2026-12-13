#!/bin/bash
# n33 only, CPU tests and archive reconstruction.
set -euo pipefail
: "${LOOP_ROOT:?set LOOP_ROOT on n33}"
D=$(cd "$(dirname "$0")" && pwd)
P="${VIRTUAL_ENV:-$LOOP_ROOT/runtime/.venvs/loopspec}/bin/python"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONPATH="$D:$D/../../../..:$LOOP_ROOT"
unset PYTHONOPTIMIZE
cd "${1:-$D}"
last="${2:-93}"
[[ $last -ge 91 && $last -le 93 ]]
if [[ ${3:-all} != new ]]; then
    bash "$D/verify_cover.sh" "$PWD" 90
fi
"$P" -B "$D/test_spend.py"
"$P" -B "$D/spend_inputs.py" . | cmp - spend_inputs.json
"$P" -B "$D/spend_sim.py" . | cmp - spend_sim.json
"$P" -B "$D/spend_sim.py" . --table | cmp - spend_sim.md
for ((n=91;n<=last;n++)); do
    "$P" -B "$D/audit_spend.py" . "$n" | cmp - "traffic${n}_audit.json"
    "$P" -B "$D/audit_spend.py" . "$n" --edits
done
"$P" -B "$D/spend_report.py" . "$last" | cmp - spend_report.json
"$P" -B "$D/spend_report.py" . "$last" --table | cmp - spend_tables.md
"$P" -B "$D/spend_decisions.py" . "$last" | cmp - spend_decisions.json
"$P" -B "$D/spend_decisions.py" . "$last" --table | cmp - spend_decisions.md
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$P" -B "$D/spend_bound.py" . "$last" | cmp - spend_bound.json
"$P" -B "$D/spend_bound.py" . "$last" --table | cmp - spend_bound.md
head -5 spend_report.json
echo "Verified all bounded transfers, timing and output paths."
