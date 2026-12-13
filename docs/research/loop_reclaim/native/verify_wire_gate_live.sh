#!/bin/bash
# Require both measured orders per queue. Cluster CPU only.
set -euo pipefail
: "${LOOP_ROOT:?set LOOP_ROOT on n33}"
D=$(cd "$(dirname "$0")" && pwd)
P="${VIRTUAL_ENV:-$LOOP_ROOT/runtime/.venvs/loopspec}/bin/python"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$D:$D/../../../..:$LOOP_ROOT"
unset PYTHONOPTIMIZE
cd "${1:-$D}"
last=${2:-104}
[[ "$last" == 103 || "$last" == 104 ]]
bash "$D/verify_wire_gate.sh" .
for ((n=103;n<=last;n++)); do
    for o in 0 1; do
        "$P" -B "$D/gate_audit.py" . "$n" "$o" | cmp - "gate${n}_${o}_audit.json"
        "$P" -B "$D/gate_audit.py" . "$n" "$o" --edits
    done
done
"$P" -B "$D/gate_pair.py" . "$last" | cmp - gate_pair.json
"$P" -B "$D/gate_pair.py" . "$last" --table | cmp - gate_pair.md
"$P" -B "$D/gate_effects.py" . "$last" | cmp - gate_effects.json
"$P" -B "$D/gate_effects.py" . "$last" --table | cmp - gate_effects.md
"$P" -B "$D/gate_figure.py" . - | cmp - gate_pair.png
echo "Verified online eligibility arms through queue $last."
