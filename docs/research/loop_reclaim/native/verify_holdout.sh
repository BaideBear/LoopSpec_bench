#!/bin/bash
# Use n33 CPUs with the experiment's local corpus. No CUDA context is needed.
set -euo pipefail
: "${LOOP_ROOT:?point LOOP_ROOT to the n33 project with Huginn assets}"
D=$(cd "$(dirname "$0")" && pwd)
V="${VIRTUAL_ENV:-$LOOP_ROOT/runtime/.venvs/loopspec}"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
export PYTHONPATH="$D:$D/../../../..:$LOOP_ROOT"
unset PYTHONOPTIMIZE
cd "${1:-$D}"
last="${2:-56}"
[[ $last == 55 || $last == 56 ]]
bash "$D/verify_joint.sh" "$PWD"
for ((i=55;i<=last;i++))
do
    "$V/bin/python" -B "$D/audit_band.py" "traffic$i.json" | cmp - "traffic${i}_audit.json"
done
"$V/bin/python" -B "$D/holdout_report.py" . "$last" | cmp - holdout_report.json
"$V/bin/python" -B "$D/holdout_report.py" . "$last" --table | cmp - holdout_tables.md
"$V/bin/python" -B - "$last" <<'PY'
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import os
import sys
import relay
from frozen_relay import source_at_56
from frontier_bench import history

assert not os.environ["CUDA_VISIBLE_DEVICES"]
base=Path(relay.__file__).parent
total=Counter()
seen=set()
last=int(sys.argv[1])
for n in range(1,last+1):
    key=f"traffic{n:02}"
    d=json.loads(Path(key+".json").read_text())
    a=json.loads(Path(key+"_audit.json").read_text())
    assert d["status"]=="ok"
    total.update(runs=a["runs"],outputs=a["outputs"])
    seen.update(d["inputs"])
    if n<55:
        continue
    for name,digest in d["sources"].items():
        assert sha256(source_at_56(base,name)).hexdigest()==digest,name
    c=d["cfg"]
    batch,origins=history(2*c["n"],c["length"],c["seed"])
    assert batch.fingerprints()==d["inputs"] and batch.ids==d["ids"] and origins==d["origins"]
    for r in d["runs"]:
        if r["arm"]=="joint_fifo":
            total.update(joint_steps=r["stats"].get("joint",0))
assert len(seen)==json.loads(Path("holdout_report.json").read_text())["known_histories"]
print(json.dumps(dict(batches=last,input_fingerprints=len(seen),**total),indent=2))
PY
