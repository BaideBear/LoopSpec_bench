#!/bin/bash
# No GPU for replay. Supply a directory containing the frozen raw records.
set -euo pipefail
: "${LOOP_ROOT:?set LOOP_ROOT on n33}"
D=$(cd "$(dirname "$0")" && pwd)
P="${VIRTUAL_ENV:-$LOOP_ROOT/runtime/.venvs/loopspec}/bin/python"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONPATH="$D:$D/../../../..:$LOOP_ROOT"
unset PYTHONOPTIMIZE
cd "${1:-$D}"
last="${2:-99}"
[[ $last -ge 97 && $last -le 99 ]]
if [[ ${3:-all} != new ]]; then
    bash "$D/verify_folded.sh" "$PWD"
fi
"$P" -B "$D/test_weave.py"
"$P" -B "$D/weave_policy.py" . | cmp - weave_inputs.json
for ((n=97;n<=last;n++)); do
    if [[ "$n" -gt 97 ]]; then
        "$P" -B "$D/weave_join.py" . "$n" | cmp - "weave${n}.json"
    fi
    "$P" -B "$D/audit_weave.py" . "$n" | cmp - "weave${n}_audit.json"
    "$P" -B "$D/audit_weave.py" . "$n" --edits
done
"$P" -B "$D/weave_report.py" . "$last" | cmp - weave_report.json
"$P" -B "$D/weave_report.py" . "$last" --table | cmp - weave_tables.md
"$P" -B "$D/weave_clock.py" . "$last" | cmp - weave_clock.json
"$P" -B "$D/weave_clock.py" . "$last" --table | cmp - weave_clock.md
"$P" -B "$D/weave_bound.py" . "$last" | cmp - weave_bound.json
"$P" -B "$D/weave_bound.py" . "$last" --table | cmp - weave_bound.md
if [[ "$last" -ge 98 ]]; then
    export OPENBLAS_NUM_THREADS=1
    "$P" -B "$D/weave_order.py" --test
    "$P" -B "$D/weave_order.py" . "$last" | cmp - weave_order.json
    "$P" -B "$D/weave_order.py" . "$last" --table | cmp - weave_order.md
    "$P" -B "$D/weave_sensitivity.py" . "$last" | cmp - weave_sensitivity.json
    "$P" -B "$D/weave_sensitivity.py" . "$last" --table | cmp - weave_sensitivity.md
fi
if [[ "$last" -eq 99 ]]; then
    "$P" -B "$D/weave_plot.py" . | cmp - weave_summary.png
fi
head -3 weave_tables.md
echo "Checked nine-slot recovery through $last."
