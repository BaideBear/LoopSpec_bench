#!/bin/bash
# Recompute all traces on n33 CPU. Pass "new" as third argument to skip 1-62.
set -euo pipefail
: "${LOOP_ROOT:?set LOOP_ROOT to the n33 project containing the original corpus}"
D=$(cd "$(dirname "$0")" && pwd)
V="${VIRTUAL_ENV:-$LOOP_ROOT/runtime/.venvs/loopspec}"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
export PYTHONPATH="$D:$D/../../../..:$LOOP_ROOT"
unset PYTHONOPTIMIZE
cd "${1:-$D}"
last="${2:-66}"
[[ $last == 65 || $last == 66 ]]
if [[ ${3:-all} != new ]]
then
    bash "$D/verify_issue_horizon.sh" "$PWD" 62
fi
"$V/bin/python" -B "$D/test_suspend.py"
"$V/bin/python" -B "$D/suspend_deficit.py" . | cmp - suspend_deficit.json
"$V/bin/python" -B "$D/suspend_prefix.py" . "$last" | cmp - suspend_prefix.json
"$V/bin/python" -B "$D/suspend_prefix.py" . "$last" --table | cmp - suspend_prefix.md
for ((i=63;i<=last;i++))
do
    "$V/bin/python" -B "$D/audit_suspend.py" "traffic$i.json" | cmp - "traffic${i}_audit.json"
done
"$V/bin/python" -B "$D/suspend_report.py" . "$last" | cmp - suspend_report.json
"$V/bin/python" -B "$D/suspend_report.py" . "$last" --table | cmp - suspend_tables.md
"$V/bin/python" -B - "$last" <<'PY'
from collections import Counter
from pathlib import Path
import json
import os
import sys
from frontier_bench import history

assert not os.environ["CUDA_VISIBLE_DEVICES"]
total=Counter()
recent=Counter()
seen=set()
last=int(sys.argv[1])
for n in range(1,last+1):
    key=f"traffic{n:02}"
    d=json.loads(Path(key+".json").read_text())
    a=json.loads(Path(key+"_audit.json").read_text())
    assert d["status"]=="ok"
    total.update(runs=a["runs"],outputs=a["outputs"])
    if n>=63:
        assert not seen.intersection(d["inputs"])
        recent.update(runs=a["runs"],outputs=a["outputs"])
        b,origins=history(24,d["cfg"]["length"],d["cfg"]["seed"])
        b.validate(64)
        assert b.ids==d["ids"] and b.fingerprints()==d["inputs"] and origins==d["origins"]
        assert a["runs"]==len(d["runs"])==16
        assert a["outputs"]==sum(d["work"])*a["runs"]
    seen.update(d["inputs"])
assert len(seen)==json.loads(Path("suspend_report.json").read_text())["histories"]
print(json.dumps(dict(batches=last,input_fingerprints=len(seen),recent=recent,**total),indent=2))
PY
