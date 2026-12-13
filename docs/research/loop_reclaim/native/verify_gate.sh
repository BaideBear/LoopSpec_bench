#!/bin/bash
# n33 CPU replay. Disable GPU visibility even when launched from a GPU shell.
set -euo pipefail
: "${LOOP_ROOT:?set LOOP_ROOT to n33 Huginn assets}"
D=$(cd "$(dirname "$0")" && pwd)
V="${VIRTUAL_ENV:-$LOOP_ROOT/runtime/.venvs/loopspec}"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
export PYTHONPATH="$D:$D/../../../..:$LOOP_ROOT"
unset PYTHONOPTIMIZE
cd "${1:-$D}"
last="${2:-74}"
[[ $last -ge 71 && $last -le 74 ]]
if [[ ${3:-all} != new ]]
then
    bash "$D/verify_split.sh" "$PWD" 70
fi
"$V/bin/python" -B "$D/test_split_window.py"
"$V/bin/python" -B "$D/test_gate_window.py"
for ((i=71;i<=last;i++))
do
    "$V/bin/python" -B "$D/audit_gate.py" "traffic$i.json" | cmp - "traffic${i}_audit.json"
    "$V/bin/python" -B "$D/test_gate_audit.py" "traffic$i.json"
done
"$V/bin/python" -B "$D/gate_report.py" . "$last" | cmp - gate_report.json
"$V/bin/python" -B "$D/gate_report.py" . "$last" --table | cmp - gate_tables.md
"$V/bin/python" -B "$D/gate_deadlines.py" . "$last" | cmp - gate_deadlines.json
"$V/bin/python" -B "$D/gate_deadlines.py" . "$last" --table | cmp - gate_deadlines.md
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
    stem=f"traffic{n:02}"
    d=json.loads(Path(stem+".json").read_text())
    a=json.loads(Path(stem+"_audit.json").read_text())
    assert d["status"]=="ok"
    total.update(runs=a["runs"],outputs=a["outputs"])
    if n>=71:
        assert (seen.issuperset(d["inputs"]) if n<=72 else seen.isdisjoint(d["inputs"]))
        recent.update(runs=a["runs"],outputs=a["outputs"])
        b,origins=history(48,1024,d["cfg"]["seed"])
        b.validate(64)
        assert b.ids==d["ids"] and b.fingerprints()==d["inputs"] and origins==d["origins"]
        assert a["runs"]==len(d["runs"])==16
        assert a["outputs"]==sum(d["work"])*a["runs"]
    seen.update(d["inputs"])
assert len(seen)==json.loads(Path("gate_report.json").read_text())["histories"]
print(json.dumps(dict(batches=last,input_fingerprints=len(seen),recent=recent,**total),indent=2))
PY
