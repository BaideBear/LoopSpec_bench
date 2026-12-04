import hashlib,json,os,pathlib,subprocess,sys,tarfile,urllib.request,traceback
root=pathlib.Path(sys.argv[1]);repo=pathlib.Path('/root/gs/forest-readout-typed-e0aef46/repo');sys.path[:0]=[str(repo),'/root/gs/forest-readout-open-e0aef46/skill/scripts']
from scripts.run_shared_a800_cell import lease_idle_gpu
from strict_validation import write_stop,benchmark_gate,ncu_gate
state_path=pathlib.Path('/root/gs/forest-readout-ncu-complete-e0aef46/operator/run_20261204_101205/state.json');run_dir=state_path.parent
branch=run_dir/'iterv1/branches/b1/kernel.py';ref=repo/'bench/readout_probe/reference.py';policy_path=pathlib.Path('/root/gs/cluster-policy.json');stage='admission'
def dump(path,value):path.write_text(json.dumps(value,indent=2)+'\n')
def status(stage,**kw):dump(root/'status.json',dict(stage=stage,pid=os.getpid(),**kw))
def run(cmd,name,timeout=180):
 status(name);print(name,flush=True)
 with (root/(name+'.log')).open('w') as f:p=subprocess.run(cmd,cwd=repo,stdout=f,stderr=subprocess.STDOUT,timeout=timeout)
 if p.returncode:raise RuntimeError(f'{name} rc={p.returncode}')
try:
 with lease_idle_gpu(6,wait_seconds=60) as (gpu,fd):
  policy=json.loads(policy_path.read_text());assert not policy.get('temporary_pid');policy.update(temporary_pid=os.getpid(),temporary_work_pid=os.getpid(),temporary_purpose='Supplemental NCU for unchanged validated candidate; no model timing')
  dump(policy_path,policy);os.environ['CUDA_VISIBLE_DEVICES']=gpu;os.environ['PYTHONPATH']=str(repo)
  original=pathlib.Path('/root/gs/forest-readout-fusion-ab82faf')
  bench=json.loads((original/'bench.json').read_text());valid,why=benchmark_gate(bench);assert valid,why
  assert hashlib.sha256(branch.read_bytes()).hexdigest()==bench['solution_sha256']
  assert bench['gpu_uuid']==gpu.removeprefix('GPU-')
  (root/'kernel.py').write_bytes(branch.read_bytes())
  dump(root/'timing-reuse.json',dict(source=str(original/'bench.json'),sha256=hashlib.sha256((original/'bench.json').read_bytes()).hexdigest(),candidate_sha256=bench['solution_sha256'],scope='Unchanged candidate and original event timing; preserve prior stopped iteration'))
  py=sys.executable;skill=pathlib.Path('/root/gs/forest-readout-open-e0aef46/skill/scripts')
  stage='supplemental_candidate_ncu'
  run([py,str(skill/'profile_ncu.py'),'--state',str(state_path),'--iter','1','--which','kernel','--output-dir',str(root),'--benchmark',str(repo/'bench/readout_probe/profile.py'),'--ncu-bin','/root/gs/forest-readout-ncu-complete-e0aef46/ncu-range','--strict','--launch-count','128','--repeat','1','--timeout-sec','60','--full-duration-ms','0'],stage)
  top=json.loads((root/'ncu_top.json').read_text());valid,why=ncu_gate(top,str(root/'kernel.ncu-rep'));assert valid,why
  status('supplemental_operator_ncu_pass',benchmark=str(original/'bench.json'),gpu_uuid=gpu,prior_stopped_iteration_preserved=True)
except BaseException as e:
 # Supplemental diagnostics must not rewrite the original stopped run.
 status('stopped',failure_stage=stage,error=str(e));traceback.print_exc()
finally:
 policy=json.loads(policy_path.read_text())
 if policy.get('temporary_pid')==os.getpid():policy.update(temporary_pid=None,temporary_work_pid=None,temporary_purpose='Finite fused readout job ended');dump(policy_path,policy)
 archive=root/'evidence.tar.gz'
 with tarfile.open(archive,'w:gz') as t:
  for p in root.iterdir():
   if p.is_file() and p.name!='evidence.tar.gz':t.add(p,arcname=p.name)
 data=archive.read_bytes();sha=hashlib.sha256(data).hexdigest();url='http://10.0.255.254:4918/Storage(default)/MyData/LoopSpec_bench_20261203/backups/'+root.name+'-evidence.tar.gz'
 op=urllib.request.build_opener(urllib.request.ProxyHandler({}))
 with op.open(urllib.request.Request(url,data=data,method='PUT'),timeout=45) as r:code=r.status
 with op.open(url,timeout=45) as r:back=hashlib.sha256(r.read()).hexdigest()
 assert sha==back;dump(root/'backup.json',dict(url=url,bytes=len(data),sha256=sha,readback_sha256=back,readback_verified=True))
