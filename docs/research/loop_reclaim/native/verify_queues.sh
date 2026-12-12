#!/bin/bash
# n33 CPU. Rebuild the first 38 traffic batches' audits without re-running the model.
set -euo pipefail
: "${LOOP_ROOT:?set LOOP_ROOT to the n33 project with the cohort and environment}"
D=$(cd "$(dirname "$0")" && pwd)
V="${VIRTUAL_ENV:-$LOOP_ROOT/runtime/.venvs/loopspec}"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
export PYTHONPATH="$D:$D/../../../..:$LOOP_ROOT"
unset PYTHONOPTIMIZE
cd "${1:-$D}"

for t in test_traffic test_first_window test_rolling test_horizon test_admission ../gpu/test_guard
do
    "$V/bin/python" -B "$D/$t.py"
done

for f in traffic{01..38}
do
    "$V/bin/python" -B "$D/audit_traffic.py" "$f.json" | cmp - "${f}_audit.json"
done

compare_report() {
    local script="$1"
    local output="$2"
    shift 2
    "$V/bin/python" -B "$D/$script.py" "$@" | cmp - "$output"
}
compare_report check_arrivals arrivals_manifest.json . 16
compare_report arrival_envelope arrival_envelope.json traffic{14..16}.json
compare_report fairness_report fairness_report.json . 20
compare_report capacity_report capacity_report.json . 22
compare_report heldout_audit heldout_summary.json . 22
compare_report audit_study study_summary.json .
compare_report check_suffix suffix_manifest.json .
compare_report pressure_report pressure_report.json . 24
compare_report first_window first_window.json .
compare_report window_report window_report.json . 28
compare_report rolling rolling.json . 28
compare_report reserve_report reserve_report.json . 32
compare_report inspect_reservation reservation_audit.json . 32
compare_report horizon horizons.json .
compare_report horizon_report horizon_report.json . 38
compare_report coverage_changes coverage_changes.json . 38
compare_report audit_forecast admission_forecast.json . 38
compare_report horizon_tables horizon_tables.md . 38

"$V/bin/python" -B - <<'PY'
from pathlib import Path
from collections import Counter
import json

def read(key):
    return json.loads(Path(key + ".json").read_text())

counts = Counter()
hashes = set()
for n in range(1, 39):
    key = f"traffic{n:02}"
    a = read(key + "_audit")
    d = read(key)
    assert d["status"] == "ok" and a["runs"] == len(d["runs"])
    counts.update({k: a[k] for k in ("runs", "outputs", "swaps")})
    hashes.update(d["inputs"])
reports = [("study_summary", "totals"), ("pressure_report", "total"),
           ("window_report", "total"), ("reserve_report", "total"),
           ("horizon_report", "total")]
assert counts == sum((Counter(read(k)[tag]) for k,tag in reports), Counter())
print(json.dumps(dict(batches=38, input_fingerprints=len(hashes), **counts), indent=2))
PY
