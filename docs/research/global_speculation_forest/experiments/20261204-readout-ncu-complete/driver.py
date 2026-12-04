import hashlib,json,os,pathlib,shutil,subprocess,sys,tarfile,urllib.request
root=pathlib.Path(sys.argv[1]);source=pathlib.Path('/root/gs/forest-readout-typed-e0aef46');repo=source/'repo';skill=source/'skill/scripts'
sys.path[:0]=[str(repo),str(skill)]
from scripts.run_shared_a800_cell import lease_idle_gpu
from strict_validation import benchmark_gate,ncu_gate,write_stop
old=repo/'bench/readout_probe/run_20261204_100330'
policy_path=pathlib.Path('/root/gs/cluster-policy.json');state_path=None
stage='gpu_admission'
def status(stage,**fields):(root/'status.json').write_text(json.dumps(dict(stage=stage,pid=os.getpid(),**fields),indent=2)+'\n')
def run(cmd,name):
 print('NCU retry stage:',name,flush=True);status(name)
 with (root/(name+'.log')).open('w') as f:p=subprocess.run(cmd,cwd=repo,stdout=f,stderr=subprocess.STDOUT,timeout=150)
 if p.returncode:raise RuntimeError(f'{name} rc={p.returncode}')
try:
 with lease_idle_gpu(6,wait_seconds=60) as (gpu,fd):
  policy=json.loads(policy_path.read_text());assert not policy.get('temporary_pid')
  assert policy['max_concurrent_gpus']==2 and policy['max_resident_gpus']==1
  policy.update(temporary_pid=os.getpid(),temporary_work_pid=os.getpid(),temporary_purpose='NCU-only readout retry; reuse valid timing, no new candidate')
  policy_path.write_text(json.dumps(policy,indent=2)+'\n');os.environ['CUDA_VISIBLE_DEVICES']=gpu
  py=sys.executable;operator=root/'operator';operator.mkdir()
  shutil.copy2(old/'baseline/baseline.py',operator/'baseline.py')
  bench=json.loads((old/'baseline/bench.json').read_text());valid,why=benchmark_gate(bench);assert valid,why
  assert bench['gpu_uuid']==gpu.removeprefix('GPU-')
  assert hashlib.sha256((operator/'baseline.py').read_bytes()).hexdigest()==bench['solution_sha256']
  ref=repo/'bench/readout_probe/reference.py'
  assert hashlib.sha256(ref.read_bytes()).hexdigest()==bench['reference_sha256']
  stage='hardware';run([py,str(skill/'hardware_gate.py'),'--out',str(root/'env.json'),'--backend','triton','--attempts','3'],stage)
  stage='initialize';run([py,str(skill/'state.py'),'init','--baseline',str(operator/'baseline.py'),'--ref',str(ref),'--env',str(root/'env.json'),
   '--dims',json.dumps(bench['dims']),'--iterations','1','--branches','1','--timing-batches','1','--timing-repeats','5'],stage)
  state_path=pathlib.Path(json.loads((root/'initialize.log').read_text())['state']);run_dir=state_path.parent
  shutil.copy2(old/'baseline/bench.json',run_dir/'baseline/bench.json')
  (root/'timing-reuse.json').write_text(json.dumps(dict(source=str(old/'baseline/bench.json'),sha256=hashlib.sha256((old/'baseline/bench.json').read_bytes()).hexdigest(),
   scope='Original five CUDA events reused unchanged; no timing rerun',gpu_uuid=gpu),indent=2)+'\n')
  stage='bind_existing_timing';run([py,str(skill/'state.py'),'set-baseline-metric','--state',str(state_path),'--bench',str(run_dir/'baseline/bench.json')],stage)
  wrapper=root/'ncu-range';wrapper.write_text('#!/bin/sh\ncase "$1" in --import) exec /usr/local/cuda/bin/ncu "$@" ;; esac\nexec /usr/local/cuda/bin/ncu --profile-from-start off "$@"\n');wrapper.chmod(0o700)
  stage='baseline_ncu';run([py,str(skill/'profile_ncu.py'),'--state',str(state_path),'--iter','0','--which','baseline','--output-dir',str(run_dir/'baseline'),
   '--benchmark',str(repo/'bench/readout_probe/profile.py'),'--ncu-bin',str(wrapper),'--strict','--launch-count','128','--warmup','1','--repeat','1','--timeout-sec','60','--full-duration-ms','0'],stage)
  top=json.loads((run_dir/'baseline/ncu_top.json').read_text());valid,why=ncu_gate(top,str(run_dir/'baseline/baseline.ncu-rep'));assert valid,why
  state=json.loads(state_path.read_text());state.update(run_status='baseline_qualified',generation_allowed=False,baseline_ncu_rep=str(run_dir/'baseline/baseline.ncu-rep'),
   next_required='Inspect actual kernel names and open iteration before candidate generation');state_path.write_text(json.dumps(state,indent=2)+'\n')
  status('baseline_qualified_no_candidate_generated',state=str(state_path),gpu_uuid=gpu)
except BaseException as e:
 if state_path:write_stop(str(state_path),reason='baseline_ncu_failed',stage=stage,iteration=None,last_error=str(e),exit_code=3)
 status('stopped',failure_stage=stage,error=str(e),state=str(state_path) if state_path else None);raise
finally:
 policy=json.loads(policy_path.read_text())
 if policy.get('temporary_pid')==os.getpid():
  policy.update(temporary_pid=None,temporary_work_pid=None,temporary_purpose='Finite NCU-only retry ended');policy_path.write_text(json.dumps(policy,indent=2)+'\n')
 archive=root/'ncu-retry-evidence.tar.gz'
 with tarfile.open(archive,'w:gz') as tar:
  for p in root.iterdir():
   if p.is_file() and p.suffix in ('.py','.json','.log'):tar.add(p,arcname=p.name)
  if state_path:
   for p in state_path.parent.rglob('*'):
    if p.is_file() and p.suffix in ('.json','.py','.log','.md','.txt','.ncu-rep','.csv'):tar.add(p,arcname='run/'+str(p.relative_to(state_path.parent)))
 data=archive.read_bytes();sha=hashlib.sha256(data).hexdigest();url='http://10.0.255.254:4918/Storage(default)/MyData/LoopSpec_bench_20261203/backups/'+root.name+'-evidence.tar.gz'
 op=urllib.request.build_opener(urllib.request.ProxyHandler({}))
 with op.open(urllib.request.Request(url,data=data,method='PUT'),timeout=45) as r:code=r.status
 with op.open(url,timeout=45) as r:back=hashlib.sha256(r.read()).hexdigest()
 assert sha==back
 (root/'backup.json').write_text(json.dumps(dict(url=url,bytes=len(data),sha256=sha,readback_sha256=back,readback_verified=True),indent=2)+'\n')
