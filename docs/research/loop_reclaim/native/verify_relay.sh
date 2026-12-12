#!/bin/bash
# Check all frozen queue workloads and the independent relay experiment on n33 CPU.
set -euo pipefail
: "${LOOP_ROOT:?set LOOP_ROOT to the n33 project with Huginn assets}"
D=$(cd "$(dirname "$0")" && pwd)
V="${VIRTUAL_ENV:-$LOOP_ROOT/runtime/.venvs/loopspec}"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
export PYTHONPATH="$D:$D/../../../..:$LOOP_ROOT"
unset PYTHONOPTIMIZE
cd "${1:-$D}"
bash "$D/verify_band.sh" "$PWD"
"$V/bin/python" -B "$D/test_relay.py"
for i in 49 50 51 52
do
    "$V/bin/python" -B "$D/audit_band.py" "traffic$i.json" | cmp - "traffic${i}_audit.json"
done
for f in relay_report relay_tables relay_decisions relay_calendar
do
    ext=json
    if [[ $f == relay_tables ]]; then ext=md; fi
    "$V/bin/python" -B "$D/$f.py" . 52 | cmp - "$f.$ext"
done
"$V/bin/python" -B - <<'PY'
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import os
import subprocess
from frontier_bench import history
import relay

assert not os.environ["CUDA_VISIBLE_DEVICES"]
seen=set()
total=Counter()
base=Path(relay.__file__).parent
for n in range(1,53):
    key=f"traffic{n:02}"
    d=json.loads(Path(key+".json").read_text())
    a=json.loads(Path(key+"_audit.json").read_text())
    total.update(runs=a["runs"],outputs=a["outputs"])
    seen.update(d["inputs"])
    if n<=48:
        continue
    c=d["cfg"]
    for name,digest in d["sources"].items():
        source=(base/name).read_bytes()
        if name=="relay.py" and sha256(source).hexdigest()!=digest:
            # The three joint variants first shipped after these trials.
            frozen=Path("source_4ad16ce0")/name
            source=frozen.read_bytes() if frozen.exists() else subprocess.check_output(
                ["git","-C",str(base),"show","4ad16ce0:docs/research/loop_reclaim/native/relay.py"])
            assert digest=="b655b672130f8db1e942f21e272d9018b4571e077bd97ebea872d8ddb82201d7"
        assert sha256(source).hexdigest()==digest,name
    batch,origins=history(2*c["n"],c["length"],c["seed"])
    assert batch.fingerprints()==d["inputs"] and batch.ids==d["ids"] and origins==d["origins"]
    for r in d["runs"]:
        if r["arm"]==relay.PRIMARY:
            total.update(early=r["stats"].get("early",0),rotated=r["stats"].get("rotations",0))
assert len(seen)==json.loads(Path("relay_report.json").read_text())["known_histories"]
print(json.dumps(dict(batches=52,input_fingerprints=len(seen),**total),indent=2))
PY
