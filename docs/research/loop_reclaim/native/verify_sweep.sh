#!/bin/bash
set -euo pipefail
: "${LOOP_ROOT:?set LOOP_ROOT to the n33 project directory}"
D=$(cd "$(dirname "$0")" && pwd)
P="$LOOP_ROOT/runtime/.venvs/loopspec/bin/python"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONPATH="$D:$D/../../../..:$LOOP_ROOT"
unset PYTHONOPTIMIZE
cd "${1:-$D}"
stem="${2:-sweep01}"
"$P" -B "$D/audit_sweep.py" "$stem.json" | cmp - "${stem}_audit.json"
"$P" -B "$D/audit_sweep.py" "$stem.json" --table | cmp - "${stem}_tables.md"
"$P" -B - "$stem" <<'PY'
import os,sys,json
from copy import deepcopy
from pathlib import Path

from audit_sweep import check
from frontier_bench import history

assert os.environ["CUDA_VISIBLE_DEVICES"]==""
d=json.loads(Path(sys.argv[1]+".json").read_text())
b,origins=history(d["count"],d["length"],d["seed"])
b.validate(64)
assert b.ids==d["ids"] and b.fingerprints()==d["inputs"] and origins==d["origins"]
seen=set()
for n in range(1,75):
    seen.update(json.loads(Path(f"traffic{n:02}.json").read_text())["inputs"])
if "stops" in d:
    seen.update(json.loads(Path("sweep01.json").read_text())["inputs"])
assert seen.isdisjoint(d["inputs"])
changes=0
for t in d["trials"]:
    for r in t["runs"][:len(d["groups"])]:
        for edit in (lambda x:x.update(host=x["host"]-1),
                     lambda x:x["steps"][0][3].append(9),
                     lambda x:x["resumed"].__setitem__(-1,-1),
                     lambda x:x["verified"].__setitem__(-1,-1),
                     lambda x:x["times"].__setitem__(0,-1),
                     lambda x:x["packs"].update(head=0)):
            z=deepcopy(r)
            edit(z)
            try:
                check(t,z,d["length"])
            except AssertionError:
                changes+=1
            else:
                raise AssertionError("corrupt record passed")
assert changes==d["count"]*len(d["groups"])*6
print("New inputs",d["count"],"rejected changes",changes)
PY
