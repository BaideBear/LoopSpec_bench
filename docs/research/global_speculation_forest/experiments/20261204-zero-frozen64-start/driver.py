import hashlib,json,os,pathlib,subprocess,sys,tarfile,urllib.request
root=pathlib.Path(sys.argv[1]);launch=json.loads((root/'launch.json').read_text());policy_path=pathlib.Path('/root/gs/cluster-policy.json')
try:
 (root/'status.json').write_text(json.dumps(dict(stage='actual_inference',pid=os.getpid(),batch=64,groups=9),indent=2)+'\n')
 job=launch['jobs'][0];p=subprocess.run(job['command'],cwd=root/'repo');out=pathlib.Path(job['output'])
 (root/'status.json').write_text(json.dumps(dict(stage='complete' if p.returncode==0 and (out/'result.json.gz').is_file() else 'failed',pid=os.getpid(),terminal=[dict(batch=64,returncode=p.returncode,complete=(out/'result.json.gz').is_file())]),indent=2)+'\n')
 archive=root/'terminal-evidence.tar.gz'
 with tarfile.open(archive,'w:gz') as tar:
  for name in ('launch.json','handover.json','cpu-validation-reuse.json','status.json','worker.log','worker.pid','driver.py','launcher.py','launch-backup.json','candidate-selection.json','repo/results/candidate-plan.json.gz'):
   if (root/name).is_file():tar.add(root/name,arcname=name)
  if (root/'repo/results/frozen64').exists():tar.add(root/'repo/results/frozen64',arcname='receipts')
 raw=archive.read_bytes();sha=hashlib.sha256(raw).hexdigest();url='http://10.0.255.254:4918/Storage(default)/MyData/LoopSpec_bench_20261203/backups/'+root.name+'-terminal-evidence.tar.gz'
 op=urllib.request.build_opener(urllib.request.ProxyHandler({}))
 with op.open(urllib.request.Request(url,data=raw,method='PUT'),timeout=45) as r:code=r.status
 with op.open(url,timeout=45) as r:back=hashlib.sha256(r.read()).hexdigest()
 assert back==sha
 (root/'terminal-backup.json').write_text(json.dumps(dict(url=url,bytes=len(raw),sha256=sha,readback_sha256=back,readback_verified=True),indent=2)+'\n')
finally:
 policy=json.loads(policy_path.read_text())
 if policy.get('active_work_pid')==os.getpid():
  policy.update(active_work_pid=None,selection='Finite zero-pause formal job ended; next actual work needed on GPU7')
  policy_path.write_text(json.dumps(policy,indent=2)+'\n')
