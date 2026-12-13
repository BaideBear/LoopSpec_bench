#!/bin/bash
# On n33 verify previous batches, replay the seven decisions and all R32 tokens.
set -euo pipefail
: "${LOOP_ROOT:?set LOOP_ROOT to the n33 project holding the corpus}"
D=$(cd "$(dirname "$0")" && pwd)
V="${VIRTUAL_ENV:-$LOOP_ROOT/runtime/.venvs/loopspec}"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONPATH="$D:$D/../../../..:$LOOP_ROOT"
unset PYTHONOPTIMIZE
cd "${1:-$D}"
last="${2:-80}"
[[ $last -ge 78 && $last -le 80 ]]
if [[ ${3:-all} != new ]]
then
    bash "$D/verify_chain_runtime.sh" "$PWD" 77
fi
"$V/bin/python" -B "$D/test_booking.py"
"$V/bin/python" -B "$D/test_exit_bands.py"
"$V/bin/python" -B "$D/booking_opportunities.py" . | cmp - booking_opportunities.txt
for ((i=78;i<=last;i++))
do
    "$V/bin/python" -B "$D/audit_booking.py" "traffic$i.json" | cmp - "traffic${i}_audit.json"
    "$V/bin/python" -B "$D/test_booking_log.py" "traffic$i.json"
done
"$V/bin/python" -B "$D/booking_report.py" . "$last" | cmp - booking_report.json
"$V/bin/python" -B "$D/booking_report.py" . "$last" --table | cmp - booking_tables.md
if [[ $last == 80 ]]
then
    for script in exit_bands exit_preview
    do
        "$V/bin/python" -B "$D/$script.py" . "$last" | cmp - "$script.json"
        "$V/bin/python" -B "$D/$script.py" . "$last" --table | cmp - "$script.md"
    done
fi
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
    if n>=78:
        b,origins=history(48,1024,d["cfg"]["seed"])
        b.validate(64)
        assert b.ids==d["ids"] and b.fingerprints()==d["inputs"] and origins==d["origins"]
        assert a["runs"]==len(d["runs"])==14 and a["outputs"]==14*sum(d["work"])
        assert seen.issuperset(d["inputs"]) if n==78 else seen.isdisjoint(d["inputs"])
        new.update(runs=a["runs"],outputs=a["outputs"])
    seen.update(d["inputs"])
assert seen.isdisjoint(micro)
assert len(seen|micro)==json.loads(Path("booking_report.json").read_text())["histories_including_micro"]
print(json.dumps(dict(through=last,traffic_histories=len(seen),micro_histories=len(micro),
                      new=new,**total),indent=2))
PY
