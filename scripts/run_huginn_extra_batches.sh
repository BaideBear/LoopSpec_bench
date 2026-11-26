#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/project_env.sh"
cd "$BENCH_PROJECT_ROOT"
.venvs/tools/bin/python - "$@" <<'PY'
import argparse
import subprocess
import time
from bench.common import ROOT,read_json,write_json

p=argparse.ArgumentParser()
p.add_argument('panel',choices=['huginn_bank_v2','ouro_humaneval'])
p.add_argument('--gpus',required=True)
a=p.parse_args()
base=ROOT/'results/huginn_humaneval_20261126'/a.panel
expected=8 if a.panel=='huginn_bank_v2' else 16
while True:
    paths=list((base/'full/main').glob('*.status.json'))
    statuses=[read_json(path)['status'] for path in paths]
    if any(status in ('failed','oom','timeout') for status in statuses):
        raise SystemExit('Main matrix failed; inspect it before starting batch experiments')
    if len(statuses)==expected and all(status=='ok' for status in statuses):break
    print('Waiting for main matrix',a.panel,flush=True)
    time.sleep(30)
config=read_json(ROOT/('configs/latency_huginn.json' if a.panel=='huginn_bank_v2' else 'configs/latency_ouro_humaneval.json'))
config.update(methods=['loopcache'],batch_sizes=[2,4])
path=base/'extra_batches_config.json'
write_json(path,config)
python=str(ROOT/'.venvs/tools/bin/python')
subprocess.run([python,'-m','bench.run','--config',str(path),'--model-root',str(ROOT/'models'),
    '--samples',str(ROOT/'data/loopspec_bench/fixed_samples_with_humaneval.json'),
    '--output',str(base/'full/batches'),'--gpus',a.gpus,'--execute'],check=True)
paths=list((base/'full/batches').glob('*.status.json'))
assert len(paths)==(4 if a.panel=='huginn_bank_v2' else 8)
assert all(read_json(path)['status']=='ok' for path in paths)
subprocess.run([python,'-m','bench.report',str(base/'full/batches'),'--reference',str(base/'full/reference')],check=True)
print(a.panel,'EXTRA BATCHES FINISHED',flush=True)
PY
