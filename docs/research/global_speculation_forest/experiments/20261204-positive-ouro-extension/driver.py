import hashlib,json,os,pathlib,subprocess,sys,tarfile,urllib.request
root=pathlib.Path(sys.argv[1]);status=root/'status.json';policy_path=pathlib.Path('/root/gs/cluster-policy.json')
policy=json.loads(policy_path.read_text());assert not policy.get('temporary_pid')
assert policy['max_concurrent_gpus']==2 and policy['max_resident_gpus']==1
policy.update(temporary_pid=os.getpid(),temporary_work_pid=os.getpid(),temporary_purpose='Finite Ouro B32/B8/B1 extension after promising B64, legacy kernels')
policy_path.write_text(json.dumps(policy,indent=2)+'\n')
try:
 status.write_text(json.dumps(dict(stage='actual_inference',pid=os.getpid()),indent=2)+'\n')
 command=[sys.executable,'-u','-m','scripts.run_forest_work_queue','--plan',str(root/'plan.json'),'--output',str(root/'repo/results/positive-ouro-extension-20261204'),'--gpus','6']
 result=subprocess.run(command,cwd=root/'repo')
 status.write_text(json.dumps(dict(stage='complete' if result.returncode==0 else 'failed',pid=os.getpid(),returncode=result.returncode),indent=2)+'\n')
 archive=root/'positive-ouro-extension-evidence.tar.gz'
 with tarfile.open(archive,'w:gz') as tar:
  for name in ('plan.json','cpu-validation.log','worker.log','worker.pid','status.json','driver.py','cpu-validation-reuse.json'):tar.add(root/name,arcname=name)
  if (root/'repo/results/positive-ouro-extension-20261204').exists():tar.add(root/'repo/results/positive-ouro-extension-20261204',arcname='receipts')
 raw=archive.read_bytes();sha=hashlib.sha256(raw).hexdigest();url='http://10.0.255.254:4918/Storage(default)/MyData/LoopSpec_bench_20261203/backups/'+root.name+'-evidence.tar.gz'
 op=urllib.request.build_opener(urllib.request.ProxyHandler({}))
 with op.open(urllib.request.Request(url,data=raw,method='PUT'),timeout=45) as r:code=r.status
 with op.open(url,timeout=45) as r:back=hashlib.sha256(r.read()).hexdigest()
 assert back==sha
 (root/'backup.json').write_text(json.dumps(dict(url=url,bytes=len(raw),sha256=sha,readback_sha256=back,readback_verified=True),indent=2)+'\n')
finally:
 policy=json.loads(policy_path.read_text())
 if policy.get('temporary_pid')==os.getpid():
  policy.update(temporary_pid=None,temporary_work_pid=None,temporary_purpose='Finite Ouro positive-confidence transfer ended')
  policy_path.write_text(json.dumps(policy,indent=2)+'\n')
