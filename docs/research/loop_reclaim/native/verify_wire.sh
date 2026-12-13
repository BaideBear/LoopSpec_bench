#!/bin/bash
# CPU on n33. Optional second argument points to the n33 sample folders.
set -euo pipefail
: "${LOOP_ROOT:?set LOOP_ROOT on n33}"
D=$(cd "$(dirname "$0")" && pwd)
P="${VIRTUAL_ENV:-$LOOP_ROOT/runtime/.venvs/loopspec}/bin/python"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$D:$D/../../../..:$LOOP_ROOT"
unset PYTHONOPTIMIZE
cd "${1:-$D}"
"$P" -B "$D/wire_inputs.py" . | cmp - wire_inputs.json
"$P" -B "$D/wire_audit.py" wire100.json | cmp - wire_audit.json
"$P" -B "$D/wire_audit.py" wire100.json --table | cmp - wire_tables.md
if [[ $# -ge 2 && "$2" != "-" ]]; then
    "$P" -B "$D/wire_check.py" . "$2/wire_words"
    "$P" -B "$D/wire_audit.py" wire100.json "$2/wire_samples" | cmp - wire_audit.json
    echo "Matched 48 packet examples across full histories."
fi
"$P" -B "$D/wire_live_audit.py" . --test
echo "Checked the GPU codec and timing tables."
