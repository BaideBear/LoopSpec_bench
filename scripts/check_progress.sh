#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/project_env.sh"
cd "$BENCH_PROJECT_ROOT"
.venvs/tools/bin/python - <<'PY'
import csv
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import subprocess
from bench.common import ROOT, read_json, write_json

def query(fields, kind='gpu'):
    text = subprocess.check_output(['nvidia-smi', f'--query-{kind}={fields}', '--format=csv,noheader,nounits'], text=True)
    return list(csv.reader(io.StringIO(text)))

gpus = query('index,uuid,name,utilization.gpu,memory.used,memory.total')
apps = query('gpu_uuid,pid,process_name,used_gpu_memory', 'compute-apps')
own = set()
for entry in Path('/proc').iterdir():
    if not entry.name.isdigit(): continue
    try:
        args = (entry/'cmdline').read_bytes().split(b'\0')
        if (entry/'cwd').resolve().is_relative_to(ROOT) and args[0].decode().startswith(str(ROOT)):
            own.add(int(entry.name))
    except (OSError, ValueError, UnicodeDecodeError):
        continue
unrelated = [row for row in apps if int(row[1].strip()) not in own]
comparison = ROOT/'results/a800_20261125/comparison_native/summary.json'
if not comparison.exists():
    comparison = ROOT/'results/a800_20261125/comparison_8192/summary.json'
summary = read_json(comparison)
snapshot = {'utc':datetime.now(timezone.utc).isoformat(),'gpus':gpus,'compute_processes':apps,
            'unrelated_compute_processes':unrelated,'job_status_counts':summary['job_status_counts'],
            'comparison':str(comparison)}
write_json(ROOT/'local/preparation/resource_snapshot.json', snapshot)
print(json.dumps(snapshot,indent=2))
PY
