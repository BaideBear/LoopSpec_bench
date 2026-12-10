#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/project_env.sh"
cd "$BENCH_PROJECT_ROOT"
.venvs/tools/bin/python - <<'PY'
import subprocess
import time
from bench.common import ROOT,read_json

previous=ROOT/'results/huginn_humaneval_20261126/ouro_humaneval/full/batches'
while True:
    rows=[read_json(path) for path in previous.glob('*.status.json')]
    if any(row['status'] in ('failed','oom','timeout') for row in rows):
        raise SystemExit('HumanEval batch run failed; inspect before continuing')
    if len(rows)==8 and all(row['status']=='ok' for row in rows):break
    print('Waiting for HumanEval batch GPUs',flush=True)
    time.sleep(30)
python=str(ROOT/'.venvs/tools/bin/python')
directory=ROOT/'results/huginn_humaneval_20261126/ouro_math_batches'
subprocess.run([python,'-m','bench.run','--config',str(ROOT/'configs/latency_ouro_batches.json'),
    '--model-root',str(ROOT/'models'),'--samples',str(ROOT/'data/loopspec_bench/fixed_samples.json'),
    '--output',str(directory),'--gpus','0,1,2,3','--execute'],check=True)
rows=[read_json(path) for path in directory.glob('*.status.json')]
assert len(rows)==8 and all(row['status']=='ok' for row in rows)
subprocess.run([python,'-m','bench.report',str(directory),
    '--reference',str(ROOT/'results/a800_20261125/full/reference')],check=True)
print('OURO MATH BATCH LATENCY FINISHED',flush=True)
PY
