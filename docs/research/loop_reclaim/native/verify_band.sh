#!/bin/bash
# Rebuild all 48 audits and paired reports using a CPU-only process on n33.
set -euo pipefail
: "${LOOP_ROOT:?set LOOP_ROOT to the n33 project with model metadata}"
D=$(cd "$(dirname "$0")" && pwd)
V="${VIRTUAL_ENV:-$LOOP_ROOT/runtime/.venvs/loopspec}"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
export PYTHONPATH="$D:$D/../../../..:$LOOP_ROOT"
unset PYTHONOPTIMIZE
cd "${1:-$D}"
bash "$D/verify_queues.sh" "$PWD"
"$V/bin/python" -B "$D/test_band.py"

for f in traffic{39..46}
do
    "$V/bin/python" -B "$D/audit_traffic.py" "$f.json" | cmp - "${f}_audit.json"
done
for f in traffic{47..48}
do
    "$V/bin/python" -B "$D/audit_band.py" "$f.json" | cmp - "${f}_audit.json"
done
for f in need_report need_grid need_tables
do
    ext=json
    if [[ $f == need_tables ]]; then ext=md; fi
    "$V/bin/python" -B "$D/$f.py" . 46 | cmp - "$f.$ext"
done
"$V/bin/python" -B "$D/band_report.py" . 48 | cmp - band_report.json
"$V/bin/python" -B "$D/band_tables.py" . 48 | cmp - band_tables.md
"$V/bin/python" -B "$D/band_publication.py" . 48 | cmp - band_publication.json
"$V/bin/python" -B "$D/staged_deadline.py" . | cmp - staged_deadline.json
"$V/bin/python" -B "$D/audit_all_rotation.py" | cmp - rotation_manifest.json
"$V/bin/python" -B - <<'PY'
from collections import Counter
import json
from pathlib import Path
from hashlib import sha256
import band

totals=Counter()
inputs=set()
for batch in range(1,49):
    key=f"traffic{batch:02}"
    d=json.loads(Path(key+".json").read_text())
    a=json.loads(Path(key+"_audit.json").read_text())
    totals.update(runs=a["runs"],outputs=a["outputs"])
    inputs.update(d["inputs"])
    if batch in (47,48):
        for name,digest in d["sources"].items():
            src=Path(band.__file__).parent/name
            assert sha256(src.read_bytes()).hexdigest()==digest,name
        for r in d["runs"]:
            totals["early"]+=r["stats"].get("early",0) if r["arm"] in band.MODES else 0
assert len(inputs)==384
print(json.dumps(dict(batches=48,input_fingerprints=len(inputs),**totals),indent=2))
PY
