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
  policy.update(temporary_pid=os.getpid(),temporary_work_pid=os.getpid(),temporary_purpose='Finite strict open-iteration NCU; no generated candidate')
  policy_path.write_text(json.dumps(policy,indent=2)+'\n');os.environ['CUDA_VISIBLE_DEVICES']=gpu
  complete=pathlib.Path('/root/gs/forest-readout-ncu-complete-e0aef46')
  run_dir=complete/'operator/run_20261204_101205';state_path=run_dir/'state.json'
  state=json.loads(state_path.read_text())
  top_path=run_dir/'baseline/ncu_top.json';rep=run_dir/'baseline/baseline.ncu-rep'
  good,why=ncu_gate(json.loads(top_path.read_text()),str(rep));assert good,why
  good,why=benchmark_gate(json.loads((run_dir/'baseline/bench.json').read_text()));assert good,why
  assert state['baseline_verified'] and not (run_dir/'iterv1').exists()
  shutil.copytree(source/'skill',root/'skill')
  local_profile=root/'skill/scripts/profile_ncu.py';before=local_profile.read_text()
  after=before.replace('"--launch-count", type=int, default=3','"--launch-count", type=int, default=128').replace('"--repeat", type=int, default=3','"--repeat", type=int, default=1')
  assert after!=before;local_profile.write_text(after)
  (root/'tool-adapter.json').write_text(json.dumps(dict(scope='Run-local CLI defaults only; validation gates unchanged',launch_count=128,repeat=1,before_sha256=hashlib.sha256(before.encode()).hexdigest(),after_sha256=hashlib.sha256(after.encode()).hexdigest()),indent=2)+'\n')
  bindir=root/'bin';bindir.mkdir();wrapper=bindir/'ncu'
  wrapper.write_text('#!/bin/sh\ncase "$1" in --import|--version|--query-metrics|--list-sections) exec /usr/local/cuda/bin/ncu "$@" ;; esac\nexec /usr/local/cuda/bin/ncu --profile-from-start off "$@"\n');wrapper.chmod(0o700)
  os.environ['PATH']=str(bindir)+':'+os.environ['PATH']
  state.update(baseline_ncu_rep=str(rep),baseline_ncu_top=str(top_path),run_status='ready',generation_allowed=False,ncu_full_duration_ms=0,ncu_timeout_sec=60)
  state_path.write_text(json.dumps(state,indent=2)+'\n')
  stage='open_iteration';run([sys.executable,str(root/'skill/scripts/orchestrate.py'),'open-iter','--run-dir',str(run_dir),'--iter','1','--benchmark',str(repo/'bench/readout_probe/profile.py')],stage)
  state=json.loads(state_path.read_text());assert state['generation_allowed'] and (run_dir/'iterv1/roofline.json').exists()
  status('iteration_opened_no_candidate_generated',state=str(state_path),gpu_uuid=gpu)
except BaseException as e:
 if state_path:write_stop(str(state_path),reason='open_iteration_failed',stage=stage,iteration=None,last_error=str(e),exit_code=3)
 status('stopped',failure_stage=stage,error=str(e),state=str(state_path) if state_path else None);raise
finally:
 policy=json.loads(policy_path.read_text())
 if policy.get('temporary_pid')==os.getpid():
  policy.update(temporary_pid=None,temporary_work_pid=None,temporary_purpose='Finite NCU-only retry ended');policy_path.write_text(json.dumps(policy,indent=2)+'\n')
 archive=root/'open-iteration-evidence.tar.gz'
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
