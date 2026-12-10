import pathlib,os,sys,json,subprocess,tarfile,hashlib,urllib.request
root=pathlib.Path(sys.argv[1]);repo=pathlib.Path('/root/gs/forest-readout-typed-e0aef46/repo');sys.path.insert(0,str(repo))
from scripts.run_shared_a800_cell import lease_idle_gpu
policy_path=pathlib.Path('/root/gs/cluster-policy.json')
def dump(path,obj):path.write_text(json.dumps(obj,indent=2)+'\n')
try:
 with lease_idle_gpu(6,wait_seconds=60) as (gpu,fd):
  policy=json.loads(policy_path.read_text());assert not policy.get('temporary_pid');policy.update(temporary_pid=os.getpid(),temporary_work_pid=os.getpid(),temporary_purpose='Untimed numerical witnesses for unchanged fused candidate')
  dump(policy_path,policy);os.environ['CUDA_VISIBLE_DEVICES']=gpu;os.environ['PYTHONPATH']=str(repo)
  dump(root/'status.json',dict(stage='untimed_gpu_witnesses',pid=os.getpid(),gpu_uuid=gpu))
  cmd=[sys.executable,str(root/'regressions.py'),'--solution','/root/gs/forest-readout-fusion-ab82faf/kernel.py','--device','cuda','--output',str(root/'witnesses.json')]
  dump(root/'command.json',dict(argv=cmd,scope='No new candidate or model timing; exact same kernel hash'))
  with (root/'validation.log').open('w') as f:r=subprocess.run(cmd,cwd=repo,stdout=f,stderr=subprocess.STDOUT,timeout=60)
  assert r.returncode==0
  report=json.loads((root/'witnesses.json').read_text());dump(root/'status.json',dict(stage='complete_witnesses_present',pid=os.getpid(),gpu_uuid=gpu,finite_contract_failures=report['finite_contract_failures'],masked_chunk_failures=report['masked_chunk_failures']))
finally:
 policy=json.loads(policy_path.read_text())
 if policy.get('temporary_pid')==os.getpid():policy.update(temporary_pid=None,temporary_work_pid=None,temporary_purpose='Finite readout witnesses ended');dump(policy_path,policy)
 archive=root/'evidence.tar.gz'
 with tarfile.open(archive,'w:gz') as t:
  for p in root.iterdir():
   if p.is_file() and p.suffix in ('.py','.log','.json'):t.add(p,arcname=p.name)
 data=archive.read_bytes();sha=hashlib.sha256(data).hexdigest();url='http://10.0.255.254:4918/Storage(default)/MyData/LoopSpec_bench_20261203/backups/'+root.name+'-evidence.tar.gz'
 op=urllib.request.build_opener(urllib.request.ProxyHandler({}))
 with op.open(urllib.request.Request(url,data=data,method='PUT'),timeout=45) as r:code=r.status
 with op.open(url,timeout=45) as r:back=hashlib.sha256(r.read()).hexdigest()
 assert sha==back;dump(root/'backup.json',dict(url=url,bytes=len(data),sha256=sha,readback_sha256=back,readback_verified=True))
