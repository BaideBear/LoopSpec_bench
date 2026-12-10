import datetime,gzip,hashlib,json,os,pathlib,subprocess,sys,tarfile,time,traceback,urllib.request
root=pathlib.Path(sys.argv[1]);policy_path=pathlib.Path('/root/gs/cluster-policy.json');launch=json.loads((root/'launch.json').read_text())
status=root/'status.json';terminal=[]
def save(stage,**extra):
 status.write_text(json.dumps(dict(stage=stage,pid=os.getpid(),updated=datetime.datetime.now(datetime.timezone.utc).isoformat(),terminal=terminal,**extra),indent=2)+'\n')
def backup(phase,cell=None):
 archive=root/(phase+'-evidence.tar.gz')
 with tarfile.open(archive,'w:gz') as tar:
  for name in ('launch.json','status.json','cpu-validation.log','preflight.json','driver.py','launcher.py','dependency-receipt.json'):
   if (root/name).is_file():tar.add(root/name,arcname=name)
  if phase in ('launch','terminal'):tar.add(root/'repo/results/candidate-plan.json.gz',arcname='candidate-plan.json.gz')
  if cell is not None:
   if cell.exists():tar.add(cell,arcname='cell/'+cell.name)
   for p in cell.parent.glob(cell.name+'.*'):
    if p.is_file():tar.add(p,arcname='cell/'+p.name)
  elif phase=='terminal' and (root/'repo/results/frozen64').exists():tar.add(root/'repo/results/frozen64',arcname='receipts')
 raw=archive.read_bytes();sha=hashlib.sha256(raw).hexdigest()
 url='http://10.0.255.254:4918/Storage(default)/MyData/LoopSpec_bench_20261203/backups/'+root.name+'-'+phase+'-evidence.tar.gz'
 op=urllib.request.build_opener(urllib.request.ProxyHandler({}))
 with op.open(urllib.request.Request(url,data=raw,method='PUT'),timeout=45) as response:code=response.status
 with op.open(url,timeout=45) as response:back=hashlib.sha256(response.read()).hexdigest()
 assert back==sha
 (root/(phase+'-backup.json')).write_text(json.dumps(dict(url=url,bytes=len(raw),sha256=sha,readback_sha256=back,readback_verified=True),indent=2)+'\n')
try:
 save('actual_inference',remaining_groups=55)
 backup('launch')
 for job in launch['jobs']:
  save('actual_inference',batch=job['batch'],remaining_groups=55-sum(x.get('groups',0) for x in terminal))
  p=subprocess.run(job['command'],cwd=root/'repo')
  out=pathlib.Path(job['output']);path=out/'result.json.gz';groups=0
  if path.is_file():groups=len(unseal(path)['cases'])
  terminal.append(dict(batch=job['batch'],returncode=p.returncode,complete=path.is_file(),groups=groups))
  save('cell_terminal',batch=job['batch'],combined_panel_groups=9+sum(x['groups'] for x in terminal))
  backup('cell-b'+str(job['batch']),out)
 save('complete' if all(x['returncode']==0 and x['complete'] for x in terminal) else 'complete_with_failures',combined_panel_groups=9+sum(x['groups'] for x in terminal))
 backup('terminal')
except BaseException as error:
 (root/'failure.txt').write_text(traceback.format_exc());save('failed',exception=f'{type(error).__name__}: {error}')
 try:backup('terminal')
 except Exception:traceback.print_exc()
 raise
finally:
 policy=json.loads(policy_path.read_text())
 if policy.get('active_work_pid')==os.getpid():
  policy.update(active_work_pid=None,selection='Unified Huginn remaining55 queue ended; see receipts')
  policy_path.write_text(json.dumps(policy,indent=2)+'\n')
