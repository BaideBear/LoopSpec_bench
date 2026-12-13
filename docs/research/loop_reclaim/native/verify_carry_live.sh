#!/bin/bash
# Cluster CPU checks only, from the archived evidence directory.
set -euo pipefail
: "${LOOP_ROOT:?set LOOP_ROOT on n33}"
D=$(cd "$(dirname "$0")" && pwd)
P="${VIRTUAL_ENV:-$LOOP_ROOT/runtime/.venvs/loopspec}/bin/python"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$D:$D/../../../..:$LOOP_ROOT"
unset PYTHONOPTIMIZE
cd "${1:-$D}"
last=${2:-108}
[[ "$last" == 107 || "$last" == 108 ]]
"$P" -B "$D/carry_inputs.py" . | cmp - carry_inputs.json
"$P" -B "$D/carry_test.py" . | cmp - carry_test.json
for ((n=107;n<=last;n++)); do
    for o in 0 1; do
        "$P" -B "$D/carry_audit.py" . "$n" "$o" | cmp - "carry${n}_${o}_audit.json"
        "$P" -B "$D/carry_audit.py" . "$n" "$o" --edits
    done
done
"$P" -B "$D/carry_pair.py" . "$last" | cmp - carry_pair.json
"$P" -B "$D/carry_pair.py" . "$last" --table | cmp - carry_pair.md
echo "Verified retained state, physical uploads, per-user order, outputs and paired results through $last."
