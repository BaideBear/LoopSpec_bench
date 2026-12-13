#!/bin/bash
# Cluster CPU checks only, from the archived evidence directory.
set -euo pipefail
: "${LOOP_ROOT:?set LOOP_ROOT on n33}"
D=$(cd "$(dirname "$0")" && pwd)
P="${VIRTUAL_ENV:-$LOOP_ROOT/runtime/.venvs/loopspec}/bin/python"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$D:$D/../../../..:$LOOP_ROOT"
unset PYTHONOPTIMIZE
cd "${1:-$D}"
last=${2:-106}
[[ "$last" == 105 || "$last" == 106 ]]
bash "$D/verify_cutoff_screen.sh" .
for ((n=105;n<=last;n++)); do
    for o in 0 1; do
        "$P" -B "$D/cutoff_audit.py" . "$n" "$o" | cmp - "cutoff${n}_${o}_audit.json"
        "$P" -B "$D/cutoff_audit.py" . "$n" "$o" --edits
    done
done
"$P" -B "$D/cutoff_pair.py" . "$last" | cmp - cutoff_pair.json
"$P" -B "$D/cutoff_pair.py" . "$last" --table | cmp - cutoff_pair.md
if [[ "$last" == 106 ]]; then
    "$P" -B "$D/cutoff_choice.py" . | cmp - cutoff_choice.json
    "$P" -B "$D/cutoff_choice.py" . --table | cmp - cutoff_choice.md
fi
echo "Verified physical issue order, decisions, outputs and paired results through $last."
