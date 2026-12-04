import hashlib,json,os,pathlib,subprocess,sys,tarfile,urllib.request
root=pathlib.Path(sys.argv[1]);policy_path=pathlib.Path('/root/gs/cluster-policy.json')
policy=json.loads(policy_path.read_text());assert not policy.get('temporary_pid')
assert policy['max_concurrent_gpus']==2 and policy['max_resident_gpus']==1
policy.update(temporary_pid=os.getpid(),temporary_work_pid=os.getpid(),temporary_purpose='Finite original-frozen B64 confidence-head candidate and nine-baseline comparison')
policy_path.write_text(json.dumps(policy,indent=2)+'\n')
def backup(phase):
 archive=root/(phase+'-evidence.tar.gz')
 with tarfile.open(archive,'w:gz') as tar:
  for name in ('launch.json','candidate-selection.json','status.json','worker.log','worker.pid','cpu-validation.log','driver.py','launcher.py','repo/results/candidate-plan.json.gz'):
   if (root/name).is_file():tar.add(root/name,arcname=name)
  if phase=='terminal' and (root/'repo/results/frozen64').exists():tar.add(root/'repo/results/frozen64',arcname='receipts')
 raw=archive.read_bytes();sha=hashlib.sha256(raw).hexdigest()
 url='http://10.0.255.254:4918/Storage(default)/MyData/LoopSpec_bench_20261203/backups/'+root.name+'-'+phase+'-evidence.tar.gz'
 op=urllib.request.build_opener(urllib.request.ProxyHandler({}))
 with op.open(urllib.request.Request(url,data=raw,method='PUT'),timeout=45) as r:code=r.status
 with op.open(url,timeout=45) as r:back=hashlib.sha256(r.read()).hexdigest()
 assert back==sha
 (root/(phase+'-backup.json')).write_text(json.dumps(dict(url=url,bytes=len(raw),sha256=sha,readback_sha256=back,readback_verified=True),indent=2)+'\n')
try:
 (root/'status.json').write_text(json.dumps(dict(stage='launch_backup',pid=os.getpid()),indent=2)+'\n')
 backup('launch')
 plan=json.loads((root/'launch.json').read_text());job=plan['jobs'][0]
 (root/'status.json').write_text(json.dumps(dict(stage='actual_inference',pid=os.getpid(),batch=64,groups=9),indent=2)+'\n')
 p=subprocess.run(job['command'],cwd=root/'repo')
 out=pathlib.Path(job['output']);complete=(out/'result.json.gz').is_file()
 (root/'status.json').write_text(json.dumps(dict(stage='complete' if p.returncode==0 and complete else 'failed',pid=os.getpid(),terminal=[dict(batch=64,returncode=p.returncode,complete=complete)]),indent=2)+'\n')
 backup('terminal')
finally:
 policy=json.loads(policy_path.read_text())
 if policy.get('temporary_pid')==os.getpid():
  policy.update(temporary_pid=None,temporary_work_pid=None,temporary_purpose='Finite frozen64 B64 gate candidate ended; retained receipts')
  policy_path.write_text(json.dumps(policy,indent=2)+'\n')
