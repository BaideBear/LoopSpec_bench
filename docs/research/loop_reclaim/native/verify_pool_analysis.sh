#!/bin/bash
# On n33 only. Rebuild the tables in the current archive.
set -euo pipefail
: "${LOOP_ROOT:?set LOOP_ROOT on n33}"
D=$(cd "$(dirname "$0")" && pwd)
P="${VIRTUAL_ENV:-$LOOP_ROOT/runtime/.venvs/loopspec}/bin/python"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONPATH="$D:$D/../../../..:$LOOP_ROOT"
unset PYTHONOPTIMIZE
cd "${1:-$D}"
if [[ ${2:-all} != extra ]]
then
    bash "$D/verify_pool.sh" "$PWD" 87 "${2:-all}"
fi
for name in pool_residency pool_users
do
    "$P" -B "$D/$name.py" . 87 | cmp - "$name.json"
    "$P" -B "$D/$name.py" . 87 --table | cmp - "$name.md"
done
if [[ ${3:-all} != primary ]]
then
    for stem in confirm01 confirm02
    do
        "$P" -B "$D/pool_confirm.py" . "$stem" | cmp - "${stem}_audit.json"
        "$P" -B "$D/pool_confirm.py" . "$stem" --table | cmp - "$stem.md"
        "$P" -B "$D/test_pool_log.py" "$stem.json"
    done
    for name in pool_comparison pool_stability
    do
        "$P" -B "$D/$name.py" . | cmp - "$name.json"
        "$P" -B "$D/$name.py" . --table | cmp - "$name.md"
    done
fi
tmp=$(mktemp -d)
trap 'rm -f "$tmp/plot.png" && rmdir "$tmp"' EXIT
"$P" -B "$D/pool_plot.py" . "$tmp/plot.png"
cmp "$tmp/plot.png" pool_budget.png
echo "Matched physical page, user, and timing diagnostics."
