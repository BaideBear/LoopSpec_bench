#!/bin/bash
# n33, with the staged runtime snapshots or git history.
set -euo pipefail
: "${LOOP_ROOT:?point LOOP_ROOT to the n33 project with Huginn assets}"
D=$(cd "$(dirname "$0")" && pwd)
V="${VIRTUAL_ENV:-$LOOP_ROOT/runtime/.venvs/loopspec}"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
export PYTHONPATH="$D:$D/../../../..:$LOOP_ROOT"
unset PYTHONOPTIMIZE
cd "${1:-$D}"
last="${2:-60}"
[[ $last =~ ^(57|58|59|60)$ ]]
bash "$D/verify_holdout.sh" "$PWD"
"$V/bin/python" -B "$D/joint_bounds.py" . | cmp - joint_bounds.json
for ((i=57;i<=last;i++))
do
    "$V/bin/python" -B "$D/audit_band.py" "traffic$i.json" | cmp - "traffic${i}_audit.json"
done
"$V/bin/python" -B "$D/issue_report.py" . "$last" | cmp - issue_report.json
"$V/bin/python" -B "$D/issue_report.py" . "$last" --table | cmp - issue_tables.md
"$V/bin/python" -B "$D/issue_capacity.py" . "$last" | cmp - issue_capacity.json
"$V/bin/python" -B "$D/issue_capacity.py" . "$last" --table | cmp - issue_capacity_tables.md
"$V/bin/python" -B - "$last" <<'PY'
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import os
import sys
import relay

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
    if n>=57:
        for name,digest in d["sources"].items():
            assert sha256((base/name).read_bytes()).hexdigest()==digest,name
        for r in d["runs"]:
            if r["arm"] in relay.FIFO:
                total.update(x[2] for x in r["decisions"])
assert len(seen)==480
print(json.dumps(dict(batches=last,input_fingerprints=len(seen),**total),indent=2))
PY
