#!/bin/bash
# Run on n33 from the experiment folder with the existing model repository.
set -euo pipefail
: "${LOOP_ROOT:?set LOOP_ROOT to the n33 project containing the original corpus}"
D=$(cd "$(dirname "$0")" && pwd)
V="${VIRTUAL_ENV:-$LOOP_ROOT/runtime/.venvs/loopspec}"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
export PYTHONPATH="$D:$D/../../../..:$LOOP_ROOT"
unset PYTHONOPTIMIZE
cd "${1:-$D}"
last="${2:-70}"
[[ $last == 69 || $last == 70 ]]
if [[ ${3:-all} != new ]]
then
    bash "$D/verify_suspend.sh" "$PWD" 66
fi
"$V/bin/python" -B "$D/test_window.py"
"$V/bin/python" -B "$D/test_split_window.py"
for ((i=67;i<=last;i++))
do
    method=rolling
    if [[ $i -ge 69 ]]
    then
        method=split
    fi
    "$V/bin/python" -B "$D/audit_$method.py" "traffic$i.json" | cmp - "traffic${i}_audit.json"
done
"$V/bin/python" -B "$D/test_split_audit.py" traffic69.json
"$V/bin/python" -B "$D/split_timeline.py" . split_timeline.png --check
"$V/bin/python" -B "$D/split_impact.py" . "$last" | cmp - split_impact.json
if [[ $last == 70 ]]
then
    "$V/bin/python" -B "$D/split_queue.py" . | cmp - split_queue.json
fi
for method in rolling split
do
    n=68
    if [[ $method == split ]]
    then
        n=$last
    fi
    "$V/bin/python" -B "$D/${method}_report.py" . "$n" | cmp - "${method}_report.json"
    "$V/bin/python" -B "$D/${method}_report.py" . "$n" --table | cmp - "${method}_tables.md"
done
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
    if n>=67:
        assert (seen.issuperset(d["inputs"]) if n<=68 else seen.isdisjoint(d["inputs"]))
        recent.update(runs=a["runs"],outputs=a["outputs"])
        b,origins=history(48,1024,d["cfg"]["seed"])
        b.validate(64)
        assert b.ids==d["ids"] and b.fingerprints()==d["inputs"] and origins==d["origins"]
        assert a["runs"]==len(d["runs"])==(12 if n<=68 else 16)
        assert a["outputs"]==sum(d["work"])*a["runs"]
    seen.update(d["inputs"])
assert len(seen)==json.loads(Path("split_report.json").read_text())["histories"]
print(json.dumps(dict(batches=last,input_fingerprints=len(seen),recent=recent,**total),indent=2))
PY
