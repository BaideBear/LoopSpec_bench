#!/bin/bash
# n33 only. Without a second argument, use the published packet ledger.
set -euo pipefail
: "${LOOP_ROOT:?set LOOP_ROOT on n33}"
D=$(cd "$(dirname "$0")" && pwd)
P="${VIRTUAL_ENV:-$LOOP_ROOT/runtime/.venvs/loopspec}/bin/python"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$D:$D/../../../..:$LOOP_ROOT"
unset PYTHONOPTIMIZE
cd "${1:-$D}"
"$P" -B "$D/rank_test.py"
if [[ $# -gt 1 ]]; then
    "$P" -B "$D/rank_measure.py" "$2" | cmp - rank_packets.json
    "$P" -B "$D/rank_entropy.py" "$2" rank_packets.json | cmp - rank_entropy.json
    "$P" -B "$D/rank_order.py" rank_packets.json "$2" | cmp - rank_order.json
    "$P" -B "$D/rank_anchor.py" rank_packets.json "$2" | cmp - rank_anchor.json
    echo "Re-encoded and verified the sampled tensors."
fi
"$P" -B "$D/rank_report.py" rank_packets.json | cmp - rank_tables.md
"$P" -B "$D/rank_entropy.py" rank_entropy.json --table | cmp - rank_entropy.md
"$P" -B "$D/rank_order.py" rank_packets.json rank_order.json --table | cmp - rank_order.md
"$P" -B "$D/rank_plot.py" . | cmp - rank_summary.png
"$P" -B "$D/rank_anchor.py" rank_packets.json rank_anchor.json --verify
echo "Checked packet ledger and tables."
