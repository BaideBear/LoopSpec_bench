#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/project_env.sh"
cd "$BENCH_PROJECT_ROOT"
.venvs/tools/bin/python - "$@" <<'PY'
import argparse
from pathlib import Path
import subprocess
import time
from bench.common import ROOT,read_json,write_json

parser=argparse.ArgumentParser()
parser.add_argument('panel',choices=['huginn','ouro_humaneval'])
parser.add_argument('--gpus',required=True)
parser.add_argument('--tag',default='')
args=parser.parse_args()
samples=ROOT/'data/loopspec_bench/fixed_samples_with_humaneval.json'
base=ROOT/'results/huginn_humaneval_20261126'/(args.tag or args.panel)
base.mkdir(parents=True,exist_ok=True)

def run(*arguments):
    subprocess.run([str(ROOT/'.venvs/tools/bin/python'),*arguments],check=True)

def validate(directory):
    statuses=list(directory.glob('*.status.json'))
    if not statuses or any(read_json(path)['status']!='ok' for path in statuses):
        raise RuntimeError(f'Inspect failed or missing statuses in {directory}')

def execute(config,output,*extra):
    run('-m','bench.run','--config',str(config),'--model-root',str(ROOT/'models'),
        '--samples',str(samples),'--output',str(output),'--gpus',args.gpus,
        '--execute',*extra)
    validate(output)

if args.panel=='huginn':
    manifest=ROOT/'models/Huginn-3.5B/benchmark_manifest.json'
    while not manifest.exists():
        print('Waiting for verified Huginn checkpoint',flush=True)
        time.sleep(30)
    config=ROOT/'configs/latency_huginn.json'
    reference_config=ROOT/'configs/reference_huginn.json'
else:
    config=ROOT/'configs/latency_ouro_humaneval.json'
    reference_config=ROOT/'configs/reference_ouro_humaneval.json'

# Short real-generation smoke, including independent and same-path AR validation.
execute(reference_config,base/'smoke/reference','--methods','reference','--depths','1' if args.panel!='huginn' else '8',
        '--tokens','8','--repeats','1',*(['--models','ouro-1.4b','ouro-2.6b'] if args.panel!='huginn' else []))
smoke_config=base/'smoke_config.json'
smoke=read_json(config);smoke['measure_ar']=True
write_json(smoke_config,smoke)
execute(smoke_config,base/'smoke/main','--tokens','8','--repeats','1')
run('-m','bench.report',str(base/'smoke/main'),'--reference',str(base/'smoke/reference'))

execute(reference_config,base/'full/reference','--methods','reference','--depths','1' if args.panel!='huginn' else '8',
        '--tokens','128','--repeats','1',*(['--models','ouro-1.4b','ouro-2.6b'] if args.panel!='huginn' else []))
execute(config,base/'full/main')
run('-m','bench.report',str(base/'full/main'),'--reference',str(base/'full/reference'))
print(args.panel,'FULL MATRIX FINISHED',flush=True)
PY
