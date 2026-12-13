#!/bin/bash
# Rebuild the simultaneous service experiment and verify the earlier trials.
set -euo pipefail
: "${LOOP_ROOT:?set LOOP_ROOT to the n33 project with Huginn assets}"
D=$(cd "$(dirname "$0")" && pwd)
V="${VIRTUAL_ENV:-$LOOP_ROOT/runtime/.venvs/loopspec}"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
export PYTHONPATH="$D:$D/../../../..:$LOOP_ROOT"
unset PYTHONOPTIMIZE
cd "${1:-$D}"
bash "$D/verify_relay.sh" "$PWD"

for i in 53 54
do
    "$V/bin/python" -B "$D/audit_band.py" "traffic$i.json" | cmp - "traffic${i}_audit.json"
done
"$V/bin/python" -B "$D/joint_report.py" . 54 | cmp - joint_report.json
"$V/bin/python" -B "$D/joint_tables.py" . 54 | cmp - joint_tables.md

"$V/bin/python" -B - <<'PY'
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import relay
from frozen_relay import source_at_56

base=Path(relay.__file__).parent
total=Counter()
seen=set()
for n in range(1,55):
    key=f"traffic{n:02}"
    d=json.loads(Path(key+".json").read_text())
    a=json.loads(Path(key+"_audit.json").read_text())
    assert d["status"]=="ok"
    total.update(runs=a["runs"],outputs=a["outputs"])
    seen.update(d["inputs"])
    if n>=53:
        for name,digest in d["sources"].items():
            assert sha256(source_at_56(base,name)).hexdigest()==digest,name
        for r in d["runs"]:
            if r["arm"]=="joint":
                total.update(joint_steps=r["stats"].get("joint",0))
assert len(seen)==432
print(json.dumps(dict(batches=54,input_fingerprints=len(seen),**total),indent=2))
PY
