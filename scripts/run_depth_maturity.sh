#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/project_env.sh"
cd "$BENCH_PROJECT_ROOT"
.venvs/tools/bin/python - "$@" <<'PY'
import argparse
import os
import subprocess
from bench.common import ROOT, project_path, read_json

parser=argparse.ArgumentParser()
parser.add_argument('--gpus',default='0,1,2,3')
parser.add_argument('--output',default='results/depth_maturity_20261126/full')
args=parser.parse_args()
gpus=args.gpus.split(',')
assert len(gpus)==len(set(gpus))==4
text=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits'],text=True)
available={line.split(',')[0].strip():int(line.split(',')[1]) for line in text.splitlines()}
assert all(available[gpu]<128 for gpu in gpus),'Select four idle GPUs'
output=project_path(args.output)
jobs=[('gsm8k',0,6),('gsm8k',6,6),('math500',0,5),('humaneval',0,5)]
running=[]
for (dataset,start,count),gpu in zip(jobs,gpus):
    directory=output/f'{dataset}_{start}'
    if (directory/'status.json').exists():
        status=read_json(directory/'status.json')
        assert status['status']=='ok','Choose a fresh output for interrupted/failed probes'
        continue
    directory.mkdir(parents=True,exist_ok=True)
    log=(directory/'launcher.log').open('a')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',HF_HUB_OFFLINE='1')
    process=subprocess.Popen([str(ROOT/'.venvs/wfd/bin/python'),'scripts/probe_huginn_depth.py',
        '--dataset',dataset,'--start-index',str(start),'--samples',str(count),'--positions','63',
        '--output',str(directory)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
    running.append((directory,process,log))
for directory,process,log in running:
    code=process.wait();log.close()
    assert code==0 and read_json(directory/'status.json')['status']=='ok',directory
PY
