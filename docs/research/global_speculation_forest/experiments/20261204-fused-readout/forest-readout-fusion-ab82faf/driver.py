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
  policy=json.loads(policy_path.read_text());assert not policy.get('temporary_pid');policy.update(temporary_pid=os.getpid(),temporary_work_pid=os.getpid(),temporary_purpose='Finite fused readout correctness, sanitizers and timing')
  dump(policy_path,policy);os.environ['CUDA_VISIBLE_DEVICES']=gpu;os.environ['PYTHONPATH']=str(repo)
  state=json.loads(state_path.read_text());assert state['generation_allowed'] and state['run_status']=='running'
  assert not branch.exists();branch.write_bytes((root/'kernel.py').read_bytes())
  dump(root/'source.json',dict(commit='ab82faf',branch=str(branch),solution_sha256=hashlib.sha256(branch.read_bytes()).hexdigest(),gpu_uuid=gpu,method='memory.kernel_fusion',block=1024,warps=4))
  py=sys.executable;benchmark=repo/'bench/readout_probe/benchmark.py';dims=dict(R=192,V=49152,D=128,dtype_code=0)
  args=[py,str(benchmark),str(branch),'--ref',str(ref)]
  stage='three_seed_check';run(args+['--check-only','--json-out',str(root/'three-seed.json')],stage)
  stage='adversarial';run([py,'-m','bench.readout_probe.validate','--solution',str(branch),'--device','cuda','--full','--output',str(root/'adversarial.json')],stage)
  tools={}
  for tool in ('memcheck','racecheck'):
   stage=tool;log=root/(tool+'.sanitizer.log')
   cmd=['/usr/local/cuda/bin/compute-sanitizer','--tool',tool,'--error-exitcode','97','--log-file',str(log)]+args+['--check-only','--json-out',str(root/(tool+'.json'))]
   run(cmd,tool)
   tools[tool]=dict(returncode=0,log=log.name,log_sha256=hashlib.sha256(log.read_bytes()).hexdigest())
  import torch
  proof=dict(solution_sha256=hashlib.sha256(branch.read_bytes()).hexdigest(),reference_sha256=hashlib.sha256(ref.read_bytes()).hexdigest(),dims=dims,gpu_uuid=str(torch.cuda.get_device_properties(0).uuid),tools=tools)
  dump(root/'sanitizer-proof.json',proof)
  stage='candidate_benchmark';run(args+['--sanitizer-proof',str(root/'sanitizer-proof.json'),'--json-out',str(root/'bench.json')],stage)
  valid,why=benchmark_gate(json.loads((root/'bench.json').read_text()));assert valid,why
  stage='candidate_ncu';skill=root.parent/'forest-readout-open-e0aef46/skill/scripts'
  run([py,str(skill/'profile_ncu.py'),'--state',str(state_path),'--iter','1','--which','kernel','--benchmark',str(repo/'bench/readout_probe/profile.py'),'--ncu-bin','/root/gs/forest-readout-ncu-complete-e0aef46/ncu-range','--strict','--launch-count','128','--repeat','1','--timeout-sec','60','--full-duration-ms','0'],stage)
  top=json.loads((run_dir/'iterv1/ncu_top.json').read_text());valid,why=ncu_gate(top,str(run_dir/'iterv1/kernel.ncu-rep'));assert valid,why
  status('operator_validated_not_integrated',benchmark=str(root/'bench.json'),gpu_uuid=gpu)
except BaseException as e:
 write_stop(str(state_path),reason='fusion_candidate_failed',stage=stage,iteration=1,last_error=str(e),exit_code=2)
 status('stopped',failure_stage=stage,error=str(e));traceback.print_exc()
finally:
 policy=json.loads(policy_path.read_text())
 if policy.get('temporary_pid')==os.getpid():policy.update(temporary_pid=None,temporary_work_pid=None,temporary_purpose='Finite fused readout job ended');dump(policy_path,policy)
 archive=root/'evidence.tar.gz'
 with tarfile.open(archive,'w:gz') as t:
  for p in root.iterdir():
   if p.is_file() and p.name!='evidence.tar.gz':t.add(p,arcname=p.name)
  for p in (run_dir/'iterv1').rglob('*'):
   if p.is_file() and p.suffix in ('.json','.log','.py','.md','.ncu-rep'):t.add(p,arcname='iteration/'+str(p.relative_to(run_dir/'iterv1')))
 data=archive.read_bytes();sha=hashlib.sha256(data).hexdigest();url='http://10.0.255.254:4918/Storage(default)/MyData/LoopSpec_bench_20261203/backups/'+root.name+'-evidence.tar.gz'
 op=urllib.request.build_opener(urllib.request.ProxyHandler({}))
 with op.open(urllib.request.Request(url,data=data,method='PUT'),timeout=45) as r:code=r.status
 with op.open(url,timeout=45) as r:back=hashlib.sha256(r.read()).hexdigest()
 assert sha==back;dump(root/'backup.json',dict(url=url,bytes=len(data),sha256=sha,readback_sha256=back,readback_verified=True))
