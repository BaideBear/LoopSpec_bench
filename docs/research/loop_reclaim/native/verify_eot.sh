#!/bin/bash
# n33 only. Check frozen inputs, all legal transitions, physical histories and timing.
set -euo pipefail
: "${LOOP_ROOT:?set LOOP_ROOT on n33}"
D=$(cd "$(dirname "$0")" && pwd)
P="${VIRTUAL_ENV:-$LOOP_ROOT/runtime/.venvs/loopspec}/bin/python"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONPATH="$D:$D/../../../..:$LOOP_ROOT"
unset PYTHONOPTIMIZE
cd "${1:-$D}"
last="${2:-96}"
[[ $last -ge 94 && $last -le 96 ]]
if [[ ${3:-all} != new ]]; then
    bash "$D/verify_cap.sh" "$PWD" 93
fi
"$P" -B "$D/test_eot.py"
"$P" -B "$D/eot_inputs.py" . | cmp - eot_inputs.json
"$P" -B "$D/eot_bound.py" | cmp - eot_bound.json
for ((n=94;n<=last;n++)); do
    "$P" -B "$D/audit_eot.py" . "$n" | cmp - "eot${n}_audit.json"
    "$P" -B "$D/audit_eot.py" . "$n" --edits
done
"$P" -B "$D/eot_report.py" . "$last" | cmp - eot_report.json
"$P" -B "$D/eot_report.py" . "$last" --table | cmp - eot_tables.md
if [[ "$last" -ge 95 ]]; then
    for v in origin slo; do
        "$P" -B "$D/eot_$v.py" . "$last" | cmp - "eot_$v.json"
        "$P" -B "$D/eot_$v.py" . "$last" --table | cmp - "eot_$v.md"
    done
fi
if [[ "$last" == 96 ]]; then
    "$P" -B "$D/eot_plot.py" . | cmp - eot_summary.png
fi
tail -4 eot_report.json
echo "Verified the natural-stop pilot and validation through $last."
