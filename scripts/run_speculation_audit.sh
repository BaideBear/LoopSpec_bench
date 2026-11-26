#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/project_env.sh"
cd "$BENCH_PROJECT_ROOT"
.venvs/tools/bin/python - "$@" <<'PY'
from pathlib import Path
import subprocess
import sys
from bench.common import ROOT,read_json,write_json

manifests=[ROOT/'local/speculation_audit_backends'/name/'audit_manifest.json'
           for name in ('loopspec','copyloop_ouro14','copyloop_ouro26')]
if not any(path.exists() for path in manifests):
    subprocess.run([str(ROOT/'.venvs/tools/bin/python'),'scripts/prepare_speculation_audit.py'],check=True)
if not all(path.exists() for path in manifests):raise SystemExit('Partial audit backends; inspect them before running')

text=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits'],text=True)
idle=[line.split(',')[0].strip() for line in text.splitlines() if int(line.split(',')[1])<128]
if len(idle)<2:raise SystemExit('Need at least two idle GPUs for independent diagnostic queues')
split=min(2,len(idle)//2)
queues=[('loopspec_dual',['loopspec'],[1],2,idle[:split]),
        ('copyloop',['copyloop'],[1,2],None,idle[split:split+4])]
extended=len(sys.argv)>1 and sys.argv[1]=='dual_extended'
if extended:
    root=ROOT/'local/speculation_audit_backends_v2'
    if not (root/'loopspec/audit_manifest.json').exists():
        subprocess.run([str(ROOT/'.venvs/tools/bin/python'),'scripts/prepare_speculation_audit.py',
                        '--root',str(root),'--only','loopspec'],check=True)
    queues=[('loopspec_dual_extended',['loopspec'],[1],2,idle[:2])]
processes=[]
for name,methods,depths,second,gpus in queues:
    config=read_json(ROOT/'configs/native_matrix.json')
    config.update(methods=methods,draft_depths=depths,batch_sizes=[1],repeats=3,
                  measure_ar=False,measure_latency=False,diagnostic_counters=True)
    if second is not None:config['second_draft_depth']=second
    if extended:config['counter_backend_root']='local/speculation_audit_backends_v2/loopspec'
    path=ROOT/f'configs/speculation_{name}.json'
    write_json(path,config)
    directory=ROOT/f'results/speculation_audit_20261126/{name}/main'
    directory.mkdir(parents=True,exist_ok=True)
    log=(directory.parent/'launcher.log').open('a')
    process=subprocess.Popen([str(ROOT/'.venvs/tools/bin/python'),'-m','bench.run',
        '--config',str(path),'--model-root',str(ROOT/'models'),
        '--samples',str(ROOT/'data/loopspec_bench/fixed_samples.json'),
        '--output',str(directory),'--gpus',','.join(gpus),'--execute'],stdout=log,stderr=subprocess.STDOUT)
    print(name,'GPUs',','.join(gpus),'PID',process.pid,flush=True)
    processes.append((name,process,log,directory))
for name,process,log,directory in processes:
    code=process.wait();log.close()
    if code:raise SystemExit(f'{name} runner exited {code}')
    subprocess.run([str(ROOT/'.venvs/tools/bin/python'),'-m','bench.report',str(directory),
        '--reference',str(ROOT/'results/a800_20261125/full/reference')],check=True)
    for path in directory.glob('*.status.json'):
        status=read_json(path)
        if status['status']!='ok':raise RuntimeError((name,path.name,status.get('reason'),status.get('traceback')))
    print(name,'complete',flush=True)
PY
