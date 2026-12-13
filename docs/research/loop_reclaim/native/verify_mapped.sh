#!/bin/bash
# Check probe geometry, the same-input control, all wave rows, transfers and tokens on n33.
set -euo pipefail
: "${LOOP_ROOT:?set LOOP_ROOT on n33}"
D=$(cd "$(dirname "$0")" && pwd)
V="${VIRTUAL_ENV:-$LOOP_ROOT/runtime/.venvs/loopspec}"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONPATH="$D:$D/../../../..:$LOOP_ROOT"
unset PYTHONOPTIMIZE
cd "${1:-$D}"
last="${2:-84}"
[[ $last -ge 82 && $last -le 84 ]]
if [[ ${3:-all} != new ]]
then
    bash "$D/verify_retiring.sh" "$PWD"
fi
"$V/bin/python" -B "$D/test_mapped.py"
for ((n=82;n<=last;n++))
do
    "$V/bin/python" -B "$D/audit_mapped.py" . "$n" | cmp - "traffic${n}_audit.json"
    "$V/bin/python" -B "$D/test_mapped_log.py" "traffic$n.json"
done
"$V/bin/python" -B "$D/mapped_report.py" . "$last" | cmp - mapped_report.json
"$V/bin/python" -B "$D/mapped_report.py" . "$last" --table | cmp - mapped_tables.md
"$V/bin/python" -B - "$last" <<'PY'
from collections import Counter
from pathlib import Path
from frontier_bench import history
import json,sys
previous=set()
for stem in ("sweep01","sweep02"):
    previous.update(json.loads(Path(stem+".json").read_text())["inputs"])
total=Counter()
new=Counter()
online=set()
for n in range(1,int(sys.argv[1])+1):
    stem=f"traffic{n:02}"
    d=json.loads(Path(stem+".json").read_text())
    a=json.loads(Path(stem+"_audit.json").read_text())
    assert d["status"]=="ok" and not previous.intersection(d["inputs"])
    total.update(runs=a["runs"],outputs=a["outputs"])
    if n>=82:
        b,origins=history(48,1024,d["cfg"]["seed"])
        b.validate(64)
        assert b.fingerprints()==d["inputs"] and b.ids==d["ids"] and origins==d["origins"]
        assert a["runs"]==16 and a["outputs"]==16*sum(d["work"])
        assert online.issuperset(d["inputs"]) if n==82 else online.isdisjoint(d["inputs"])
        new.update(runs=a["runs"],outputs=a["outputs"])
    online.update(d["inputs"])
assert len(previous|online)==json.loads(Path("mapped_report.json").read_text())["histories_with_micro"]
print(json.dumps(dict(through=n,online=len(online),micro=len(previous),new=new,**total),indent=2))
PY
