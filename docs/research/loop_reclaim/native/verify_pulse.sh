#!/bin/bash
# CPU audit only on n33. No training or CUDA imports.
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
    bash "$D/verify_weave.sh" "$PWD" 99 new
fi
"$P" -B "$D/pulse_tests.py"
for ((n=97;n<=last;n++)); do
    for o in 0 1; do
        "$P" -B "$D/audit_pulse.py" . "$n" "$o" | cmp - "pulse${n}_${o}_audit.json"
        "$P" -B "$D/audit_pulse.py" . "$n" "$o" --edits
    done
done
for part in report ledger pairs; do
    "$P" -B "$D/pulse_$part.py" . "$last" | cmp - "pulse_$part.json"
    table=$part
    if [[ $part == report ]]; then table=tables; fi
    "$P" -B "$D/pulse_$part.py" . "$last" --table | cmp - "pulse_$table.md"
done
if [[ "$last" -eq 99 ]]; then
    "$P" -B "$D/pulse_plot.py" . | cmp - pulse_summary.png
fi
head -3 pulse_tables.md
echo "Checked grouped KV projection through $last."
