#!/bin/bash
# Recalculate the screening data and the deterministic fixtures on the cluster.
set -euo pipefail
: "${LOOP_ROOT:?set LOOP_ROOT on n33}"
D=$(cd "$(dirname "$0")" && pwd)
P="${VIRTUAL_ENV:-$LOOP_ROOT/runtime/.venvs/loopspec}/bin/python"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$D:$D/../../../..:$LOOP_ROOT"
unset PYTHONOPTIMIZE
cd "${1:-$D}"
"$P" -B "$D/cutoff_inputs.py" . | cmp - cutoff_inputs.json
"$P" -B "$D/cutoff_test.py" | cmp - cutoff_test.json
"$P" -B "$D/cutoff_thread_test.py" . | cmp - cutoff_thread_test.json
"$P" -B "$D/cutoff_report.py" . | cmp - cutoff_report.json
"$P" -B "$D/cutoff_report.py" . --table | cmp - cutoff_report.md
echo "Checked cutoff schedules, worker tickets, edited fixtures, and fixed-clock screens."
