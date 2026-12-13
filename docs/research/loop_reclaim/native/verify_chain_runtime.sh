#!/bin/bash
# Raw n33 runs, proposal replay, corruption checks and matched serving effects.
set -euo pipefail
: "${LOOP_ROOT:?set LOOP_ROOT to the n33 project holding the corpus}"
D=$(cd "$(dirname "$0")" && pwd)
V="${VIRTUAL_ENV:-$LOOP_ROOT/runtime/.venvs/loopspec}"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONPATH="$D:$D/../../../..:$LOOP_ROOT"
unset PYTHONOPTIMIZE
cd "${1:-$D}"
last="${2:-77}"
[[ $last -ge 75 && $last -le 77 ]]
if [[ ${3:-all} != new ]]
then
    bash "$D/verify_gate.sh" "$PWD" 74
    for stem in sweep01 sweep02
    do
        bash "$D/verify_sweep.sh" "$PWD" "$stem"
    done
    "$V/bin/python" -B "$D/sweep_pairs.py" . | cmp - sweep_pairs.json
fi
"$V/bin/python" -B "$D/test_chain.py"
"$V/bin/python" -B "$D/test_chain_runtime.py"
"$V/bin/python" -B "$D/test_chain_capacity.py"
for ((i=75;i<=last;i++))
do
    "$V/bin/python" -B "$D/audit_chain_runtime.py" "traffic$i.json" | cmp - "traffic${i}_audit.json"
    "$V/bin/python" -B "$D/test_chain_log.py" "traffic$i.json"
done
for name in report handoff capacity bound
do
    "$V/bin/python" -B "$D/chain_$name.py" . "$last" | cmp - "chain_$name.json"
    out=$name
    if [[ $name == report ]]
    then
        out=tables
    fi
    "$V/bin/python" -B "$D/chain_$name.py" . "$last" --table | cmp - "chain_$out.md"
done
"$V/bin/python" -B - "$last" <<'PY'
from collections import Counter
import json
import os
from pathlib import Path
import sys
from frontier_bench import history
assert not os.environ["CUDA_VISIBLE_DEVICES"]
last=int(sys.argv[1])
seen=set()
micro=set()
total=Counter()
new=Counter()
for stem in ("sweep01","sweep02"):
    micro.update(json.loads(Path(stem+".json").read_text())["inputs"])
for n in range(1,last+1):
    stem=f"traffic{n:02}"
    d=json.loads(Path(stem+".json").read_text())
    a=json.loads(Path(stem+"_audit.json").read_text())
    assert d["status"]=="ok"
    total.update(runs=a["runs"],outputs=a["outputs"])
    if n>=75:
        b,origins=history(48,1024,d["cfg"]["seed"])
        b.validate(64)
        assert b.ids==d["ids"] and b.fingerprints()==d["inputs"] and origins==d["origins"]
        assert a["runs"]==len(d["runs"])==18 and a["outputs"]==18*sum(d["work"])
        assert seen.issuperset(d["inputs"]) if n==75 else seen.isdisjoint(d["inputs"])
        new.update(runs=a["runs"],outputs=a["outputs"])
    seen.update(d["inputs"])
assert seen.isdisjoint(micro)
assert len(seen|micro)==json.loads(Path("chain_report.json").read_text())["histories_including_micro"]
print(json.dumps(dict(through=last,traffic_histories=len(seen),micro_histories=len(micro),
                      new=new,**total),indent=2))
PY
