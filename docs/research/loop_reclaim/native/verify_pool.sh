#!/bin/bash
# On n33, hide GPUs for all log replays and scheduler tests.
set -euo pipefail
: "${LOOP_ROOT:?set LOOP_ROOT on n33}"
D=$(cd "$(dirname "$0")" && pwd)
P="${VIRTUAL_ENV:-$LOOP_ROOT/runtime/.venvs/loopspec}/bin/python"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONPATH="$D:$D/../../../..:$LOOP_ROOT"
unset PYTHONOPTIMIZE
cd "${1:-$D}"
last="${2:-87}"
[[ $last -ge 85 && $last -le 87 ]]
if [[ ${3:-all} != new ]]
then
    bash "$D/verify_live_gaps.sh" "$PWD"
fi
"$P" -B "$D/test_pool.py"
"$P" -B "$D/pool_replay.py" . | cmp - pool_replay.json
"$P" -B "$D/pool_replay.py" . --table | cmp - pool_replay.md
for ((n=85;n<=last;n++))
do
    "$P" -B "$D/audit_pool.py" . "$n" | cmp - "traffic${n}_audit.json"
    "$P" -B "$D/test_pool_log.py" "traffic$n.json"
done
"$P" -B "$D/pool_report.py" . "$last" | cmp - pool_report.json
"$P" -B "$D/pool_report.py" . "$last" --table | cmp - pool_tables.md
"$P" -B - "$last" <<'PY'
from pathlib import Path
from frontier_bench import history
import json,sys
report=json.loads(Path("pool_report.json").read_text())
for n in range(85,int(sys.argv[1])+1):
    d=json.loads(Path(f"traffic{n}.json").read_text())
    batch,origins=history(48,1024,d["cfg"]["seed"])
    batch.validate(64)
    assert batch.ids==d["ids"] and batch.fingerprints()==d["inputs"] and origins==d["origins"]
assert report["through"]==n and report["online"]==1152+48*(n-85)
assert report["runs"]==1370+16*(n-84)
print({k:report[k] for k in ("through","online","with_micro","prior","runs","outputs")})
PY
