#!/bin/bash
# Check probe geometry, the same-input control, all wave rows, transfers and tokens on n33.
set -euo pipefail
: "${LOOP_ROOT:?set LOOP_ROOT on n33}"
D=$(cd "$(dirname "$0")" && pwd)
V="${VIRTUAL_ENV:-$LOOP_ROOT/runtime/.venvs/loopspec}"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONPATH="$D:$D/../../../..:$LOOP_ROOT"
unset PYTHONOPTIMIZE
cd "${1:-$D}"
if [[ ${2:-all} != new ]]
then
    bash "$D/verify_booking.sh" "$PWD" 80
fi
"$V/bin/python" -B "$D/test_exit_bands.py"
"$V/bin/python" -B "$D/test_retiring.py"
"$V/bin/python" -B "$D/audit_retiring.py" . | cmp - traffic81_audit.json
"$V/bin/python" -B "$D/test_retiring_log.py" traffic81.json
"$V/bin/python" -B "$D/retiring_report.py" . | cmp - retiring_report.json
"$V/bin/python" -B "$D/retiring_report.py" . --table | cmp - retiring_tables.md
"$V/bin/python" -B "$D/audit_retiring_fault.py" . fault02 | cmp - fault02_audit.json
"$V/bin/python" -B - <<'PY'
import json
totals=[]
for i in range(1,82):
    d=json.load(open(f"traffic{i:02}_audit.json"))
    totals.append({k:d[k] for k in ("runs","outputs")})
for k in ("runs","outputs"):
    print(k,totals[-1][k],sum(x[k] for x in totals))
PY
