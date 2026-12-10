#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/project_env.sh"
cd "$BENCH_PROJECT_ROOT"
.venvs/tools/bin/python - <<'PY'
import subprocess
from bench.common import ROOT, read_json, write_json

text=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits'],text=True)
idle=[line.split(',')[0].strip() for line in text.splitlines() if int(line.split(',')[1])<128]
if len(idle)<8:raise SystemExit('Eight idle GPUs required for these independent diagnostic queues')
queues=[
    ('ouro_humaneval_copyloop','latency_ouro_humaneval.json',['copyloop'],[1,2],None,None,idle[:4]),
    ('ouro_humaneval_dual','latency_ouro_humaneval.json',['loopspec'],[1],2,'local/speculation_audit_backends_v2/loopspec',idle[4:5]),
    ('huginn_dual','latency_huginn.json',['loopspec'],[8],16,'local/speculation_huginn_humaneval/loopspec',idle[5:6]),
    ('huginn_copyloop','latency_huginn.json',['copyloop'],[8,16],None,'local/speculation_huginn_humaneval/copyloop',idle[6:8]),
]
processes=[]
for label,source,methods,depths,second,backend,gpus in queues:
    config=read_json(ROOT/'configs'/source)
    config.update(methods=methods,draft_depths=depths,batch_sizes=[1],repeats=3,
                  measure_ar=False,measure_latency=False,diagnostic_counters=True,canonical_input_ids=True)
    if second is not None:config['second_draft_depth']=second
    if backend is not None:config['counter_backend_root']=backend
    path=ROOT/f'configs/speculation_{label}.json'
    write_json(path,config)
    directory=ROOT/'results/speculation_huginn_humaneval_20261126'/label/'main'
    directory.mkdir(parents=True,exist_ok=True)
    log=(directory.parent/'launcher.log').open('a')
    process=subprocess.Popen([str(ROOT/'.venvs/tools/bin/python'),'-m','bench.run','--config',str(path),
        '--model-root',str(ROOT/'models'),
        '--samples',str(ROOT/'data/loopspec_bench/fixed_samples_with_humaneval_canonical.json'),
        '--output',str(directory),'--gpus',','.join(gpus),'--execute'],stdout=log,stderr=subprocess.STDOUT)
    print(label,'GPUs',','.join(gpus),'PID',process.pid,flush=True)
    processes.append((label,process,log,directory))
for label,process,log,directory in processes:
    code=process.wait();log.close()
    if code:raise RuntimeError((label,code))
    statuses=[read_json(path) for path in directory.glob('*.status.json')]
    assert statuses and all(s['status']=='ok' for s in statuses),label
    print(label,'finished',flush=True)
PY
