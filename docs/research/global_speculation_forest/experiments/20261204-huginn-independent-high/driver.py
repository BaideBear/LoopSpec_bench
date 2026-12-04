import datetime,hashlib,json,os,pathlib,subprocess,sys,tarfile,traceback,urllib.request
root=pathlib.Path(sys.argv[1]);launch=json.loads((root/'launch.json').read_text());policy_path=pathlib.Path('/root/gs/cluster-policy.json');terminal=[]
def save(stage,**extra):
 (root/'status.json').write_text(json.dumps(dict(stage=stage,pid=os.getpid(),updated=datetime.datetime.now(datetime.timezone.utc).isoformat(),terminal=terminal,**extra),indent=2)+'\n')
def backup(phase,cell=None):
 archive=root/(phase+'-evidence.tar.gz')
 with tarfile.open(archive,'w:gz') as tar:
  for name in ('launch.json','status.json','cpu-validation.log','preflight.json','closure.json','driver.py','launcher.py','recovered-original-input.json','setup-failure-000.json','preprocessing-resume.json'):
   if (root/name).is_file():tar.add(root/name,arcname=name)
  for pattern in ('setup-failure-0[0-9][1-9].json','preprocessing-resume-*.json'):
   for path in root.glob(pattern):tar.add(path,arcname=path.name)
  if phase=='launch':tar.add(root/'repo/results/candidate-plan.json.gz',arcname='candidate-plan.json.gz')
  if cell is not None:
   if cell.exists():tar.add(cell,arcname='cell/'+cell.name)
   for p in cell.parent.glob(cell.name+'.*'):
    if p.is_file():tar.add(p,arcname='cell/'+p.name)
  elif phase=='terminal':
   out=root/'repo/results/frozen64'
   if out.exists():tar.add(out,arcname='receipts')
 raw=archive.read_bytes();sha=hashlib.sha256(raw).hexdigest();url='http://10.0.255.254:4918/Storage(default)/MyData/LoopSpec_bench_20261203/backups/'+root.name+'-'+phase+'-evidence.tar.gz';op=urllib.request.build_opener(urllib.request.ProxyHandler({}))
 with op.open(urllib.request.Request(url,data=raw,method='PUT'),timeout=45):pass
 with op.open(url,timeout=45) as r:back=hashlib.sha256(r.read()).hexdigest()
 assert back==sha
 (root/(phase+'-backup.json')).write_text(json.dumps(dict(url=url,bytes=len(raw),sha256=sha,readback_sha256=back,readback_verified=True),indent=2)+'\n')
try:
 save('starting_finite_actual_work',planned_groups=15);backup('launch')
 from bench.recurrent.forest_evaluation import unseal
 for job in launch['jobs']:
  save('actual_inference',batch=job['batch'],planned_groups=15)
  p=subprocess.run(job['command'],cwd=root/'repo');out=pathlib.Path(job['output']);path=out/'result.json.gz'
  packet=unseal(path) if path.exists() else None
  stages=sorted(out.parent.glob(out.name+'.attempt-*.terminal.json'))
  raw=json.loads(stages[-1].read_text()) if stages else None
  accepted=p.returncode==0 and packet is not None and packet['status']=='ok' and len(packet['cases'])==job['groups']
  terminal.append(dict(batch=job['batch'],returncode=p.returncode,complete=path.exists(),accepted=accepted,
    groups=len(packet['cases']) if packet else 0,cell_status=packet['status'] if packet else None,
    raw_terminal=raw,failure=raw['failure'] if raw else dict(kind='no_worker_terminal')))
  save('cell_terminal',batch=job['batch'],planned_groups=15);backup('cell-b'+str(job['batch']),out)
 save('complete' if all(t['accepted'] for t in terminal) else 'complete_with_failures',planned_groups=15,accepted_groups=sum(t['groups'] for t in terminal if t['accepted']))
 backup('terminal')
except BaseException:
 (root/'failure.txt').write_text(traceback.format_exc());save('failed',exception=traceback.format_exc())
 try:backup('terminal')
 except Exception:traceback.print_exc()
 raise
finally:
 policy=json.loads(policy_path.read_text())
 if policy.get('temporary_pid')==os.getpid():
  policy.update(temporary_pid=None,temporary_work_pid=None,temporary_purpose='Finite Huginn independent high-batch queue ended; see receipts');policy_path.write_text(json.dumps(policy,indent=2)+'\n')
