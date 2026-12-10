import csv
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time

root = Path(sys.argv[1])
repo = root / 'repo'
skill = root / 'skill/scripts'
sys.path[:0] = [str(repo), str(skill)]
from scripts.run_shared_a800_cell import lease_idle_gpu
from strict_validation import benchmark_gate, ncu_gate, write_stop

status_path = root / 'status.json'

def status(stage, **fields):
 status_path.write_text(json.dumps(dict(stage=stage,pid=os.getpid(),**fields),indent=2)+'\n')

def run(command,name):
 print('Qualification stage:',name,flush=True);status(name)
 with (root/(name+'.log')).open('w') as out:
  result=subprocess.run(command,cwd=repo,stdout=out,stderr=subprocess.STDOUT,timeout=90)
 if result.returncode:raise RuntimeError(f'{name} failed rc={result.returncode}; see preserved log')

state_path = None
stage = 'gpu_admission'
policy_path = Path('/root/gs/cluster-policy.json')
try:
    with lease_idle_gpu(6, wait_seconds=60) as (gpu, fd):
        policy = json.loads(policy_path.read_text())
        if (policy['max_concurrent_gpus'], policy['max_resident_gpus'], policy['resident_gpu_index']) != (2, 1, 7):
            raise RuntimeError('Cluster resource contract changed')
        if policy.get('temporary_pid') or policy.get('temporary_work_pid'):
            raise RuntimeError('Another finite job is already registered')
        policy.update(temporary_pid=os.getpid(), temporary_work_pid=os.getpid(),
                      temporary_purpose='Finite typed readout baseline qualification with sanitizer and NCU evidence')
        policy_path.write_text(json.dumps(policy, indent=2) + '\n')
        os.environ['CUDA_VISIBLE_DEVICES'] = gpu
        py = sys.executable
        dims = json.dumps(dict(R=192, V=49152, D=128, dtype_code=0))
        baseline = repo / 'bench/readout_probe/baseline.py'
        ref = repo / 'bench/readout_probe/reference.py'
        stage = 'hardware'
        run([py, str(skill / 'hardware_gate.py'), '--out', str(root / 'env.json'),
             '--backend', 'triton', '--attempts', '3'], stage)
        stage = 'contract'
        run([py, str(skill / 'preflight.py'), '--baseline', str(baseline), '--ref', str(ref), '--dims', dims], stage)
        stage = 'initialize'
        run([py, str(skill / 'state.py'), 'init', '--baseline', str(baseline), '--ref', str(ref),
             '--env', str(root / 'env.json'), '--dims', dims, '--iterations', '1', '--branches', '1',
             '--timing-batches', '1', '--timing-repeats', '5', '--numerics-mode', 'reference'], stage)
        initialized = json.loads((root / 'initialize.log').read_text())
        state_path = Path(initialized['state'])
        run_dir = state_path.parent
        proof=dict(solution_sha256=__import__('hashlib').sha256((run_dir/'baseline/baseline.py').read_bytes()).hexdigest(),
          reference_sha256=__import__('hashlib').sha256(ref.read_bytes()).hexdigest(),dims=json.loads(dims),gpu_uuid=gpu.removeprefix('GPU-'),tools={})
        for tool in ('memcheck','racecheck'):
            stage='sanitizer_'+tool
            tool_log=root/(tool+'.sanitizer.log')
            cmd=['/usr/local/cuda/bin/compute-sanitizer','--tool',tool,'--error-exitcode','99','--log-file',str(tool_log),
                 py,'-m','bench.readout_probe.benchmark',str(run_dir/'baseline/baseline.py'),'--ref',str(ref),
                 '--check-only','--json-out',str(root/(tool+'-contract.json'))]+[f'--{k}={v}' for k,v in json.loads(dims).items()]
            run(cmd,stage)
            raw=tool_log.read_bytes()
            if not __import__('bench.readout_probe.benchmark',fromlist=['sanitizer_clean']).sanitizer_clean(tool,raw.decode(errors='replace')):
                raise RuntimeError('Sanitizer did not certify zero errors: '+tool)
            proof['tools'][tool]=dict(returncode=0,log=tool_log.name,log_sha256=__import__('hashlib').sha256(raw).hexdigest())
        proof_path=root/'sanitizer-proof.json';proof_path.write_text(json.dumps(proof,indent=2)+'\n')
        adapter=root/'typed-benchmark.py'
        adapter.write_text('import sys\nfrom bench.readout_probe.benchmark import main\nsys.argv += '+repr(['--sanitizer-proof',str(proof_path)])+'\nmain()\n')
        stage = 'baseline_benchmark'
        run([py, str(skill / 'run_iteration.py'), 'seed-baseline', '--state', str(state_path),
             '--benchmark',str(adapter),'--warmup','3','--repeat','5'],stage)
        checked, reason = benchmark_gate(json.loads((run_dir / 'baseline/bench.json').read_text()))
        if not checked:
            raise RuntimeError(reason)
        # Restrict collection to the explicit profiler range in profile.py;
        # initialization and random input kernels must not consume launch quota.
        wrapper = root / 'ncu-range'
        wrapper.write_text('#!/bin/sh\nexec /usr/local/cuda/bin/ncu --profile-from-start off "$@"\n')
        wrapper.chmod(0o700)
        stage = 'baseline_ncu'
        run([py, str(skill / 'profile_ncu.py'), '--state', str(state_path), '--iter', '0',
             '--which', 'baseline', '--output-dir', str(run_dir / 'baseline'),
             '--benchmark', str(repo / 'bench/readout_probe/profile.py'), '--ncu-bin', str(wrapper),
             '--strict', '--launch-count', '0', '--warmup', '1', '--repeat', '1', '--timeout-sec', '60'], stage)
        checked, reason = ncu_gate(json.loads((run_dir / 'baseline/ncu_top.json').read_text()),
                                   str(run_dir / 'baseline/baseline.ncu-rep'))
        if not checked:
            raise RuntimeError(reason)
        state = json.loads(state_path.read_text())
        state.update(run_status='baseline_qualified', generation_allowed=False,
                     baseline_ncu_rep=str(run_dir / 'baseline/baseline.ncu-rep'),
                     next_required='Inspect profiled kernel names and open iteration before generating any candidate')
        state_path.write_text(json.dumps(state, indent=2) + '\n')
        run([py, str(skill / 'summarize.py'), '--state', str(state_path), '--out', str(run_dir / 'summary.md')], 'summary')
        status('baseline_qualified_no_candidate_generated', state=str(state_path), gpu_uuid=gpu)
except BaseException as error:
    if state_path is not None:
        write_stop(str(state_path), reason='baseline_qualification_failed', stage=stage,
                   iteration=None, last_error=str(error), exit_code=3)
        subprocess.run([sys.executable, str(skill / 'summarize.py'), '--state', str(state_path),
                        '--out', str(state_path.parent / 'summary.md')], cwd=repo)
    status('stopped', failure_stage=stage, error=str(error), state=str(state_path) if state_path else None)
    raise
finally:
    policy = json.loads(policy_path.read_text())
    if policy.get('temporary_pid') == os.getpid():
        policy.update(temporary_pid=None, temporary_work_pid=None,
                      temporary_purpose='Finite readout qualification ended; see preserved result')
        policy_path.write_text(json.dumps(policy, indent=2) + '\n')

    import hashlib,tarfile,urllib.request
    archive=root/'typed-baseline-evidence.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for path in root.iterdir():
            if path.is_file() and path.suffix in ('.json','.py','.log','.md','.txt'):
                tar.add(path,arcname=path.name)
        if state_path is not None:
            for path in state_path.parent.rglob('*'):
                if path.is_file() and path.suffix in ('.json','.py','.log','.md','.txt','.ncu-rep','.csv'):
                    tar.add(path,arcname='run/'+str(path.relative_to(state_path.parent)))
    data=archive.read_bytes();sha=hashlib.sha256(data).hexdigest()
    url='http://10.0.255.254:4918/Storage(default)/MyData/LoopSpec_bench_20261203/backups/'+root.name+'-evidence.tar.gz'
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(urllib.request.Request(url,data=data,method='PUT'),timeout=45) as r:code=r.status
    with opener.open(url,timeout=45) as r:back=hashlib.sha256(r.read()).hexdigest()
    assert sha==back
    (root/'backup.json').write_text(json.dumps(dict(url=url,bytes=len(data),sha256=sha,readback_sha256=back,readback_verified=True),indent=2)+'\n')
