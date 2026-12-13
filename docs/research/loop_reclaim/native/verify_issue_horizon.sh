#!/bin/bash
# Run from the cluster experiment folder. Full verification is CPU only.
set -euo pipefail
: "${LOOP_ROOT:?set LOOP_ROOT to the n33 project containing the original corpus}"
D=$(cd "$(dirname "$0")" && pwd)
V="${VIRTUAL_ENV:-$LOOP_ROOT/runtime/.venvs/loopspec}"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
export PYTHONPATH="$D:$D/../../../..:$LOOP_ROOT"
unset PYTHONOPTIMIZE
cd "${1:-$D}"
last="${2:-62}"
[[ $last == 61 || $last == 62 ]]
bash "$D/verify_issue.sh" "$PWD" 60
for ((i=61;i<=last;i++))
do
    "$V/bin/python" -B "$D/audit_band.py" "traffic$i.json" | cmp - "traffic${i}_audit.json"
done
"$V/bin/python" -B "$D/issue_horizon_report.py" . "$last" | cmp - issue_horizon_report.json
"$V/bin/python" -B "$D/issue_horizon_report.py" . "$last" --table | cmp - issue_horizon_tables.md
"$V/bin/python" -B "$D/issue_jitter.py" . "$last" | cmp - issue_jitter.json
"$V/bin/python" -B - "$last" <<'PY'
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import os
import sys
import relay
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
    if n>=61:
        for name,digest in d["sources"].items():
            assert sha256((base/name).read_bytes()).hexdigest()==digest,name
        b,origins=history(48,1024,d["cfg"]["seed"])
        b.validate(64)
        assert b.ids==d["ids"] and b.fingerprints()==d["inputs"] and origins==d["origins"]
        for r in d["runs"]:
            if r["arm"]=="joint_fifo":
                total.update(new_early=r["stats"].get("early",0))
assert len(seen)==json.loads(Path("issue_horizon_report.json").read_text())["histories"]
print(json.dumps(dict(batches=last,input_fingerprints=len(seen),**total),indent=2))
PY
