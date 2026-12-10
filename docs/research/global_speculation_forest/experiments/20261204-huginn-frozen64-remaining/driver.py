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
 dependency=pathlib.Path(launch['dependency_root']);pid=launch['dependency_pid']
 save('waiting_for_existing_frozen_b64',dependency_pid=pid,remaining_groups=55)
 backup('launch')
 while pathlib.Path(f'/proc/{pid}/cmdline').exists():
  command=pathlib.Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ').decode()
  if str(dependency/'driver.py') not in command:break
  time.sleep(10)
 previous=json.loads((dependency/'status.json').read_text());proof=json.loads((dependency/'terminal-backup.json').read_text())
 assert previous['stage']=='complete' and all(x['returncode']==0 and x['complete'] for x in previous['terminal'])
 assert proof['readback_verified'] and proof['sha256']==proof['readback_sha256']
 from bench.recurrent.forest_evaluation import unseal
 prior=dependency/'repo/results/frozen64/historical-d8-b64/result.json.gz';data=unseal(prior)
 assert data['status']=='ok' and len(data['cases'])==9 and data['cell']['model']=='huginn-3.5b' and data['cell']['draft']==8
 assert data['gpu_uuid']=='GPU-8b283d72-0185-bffe-2f96-79fe5a3bbf5d'
 (root/'dependency-receipt.json').write_text(json.dumps(dict(result_path=str(prior),sha256=hashlib.sha256(prior.read_bytes()).hexdigest(),completed_groups=9,source_commit=data['code_commit'],gpu_uuid=data['gpu_uuid']),indent=2)+'\n')
 policy=json.loads(policy_path.read_text());assert not policy.get('temporary_pid') and not policy.get('temporary_work_pid')
 assert policy['max_concurrent_gpus']==2 and policy['max_resident_gpus']==1
 policy.update(temporary_pid=os.getpid(),temporary_work_pid=os.getpid(),temporary_purpose='Remaining original 55 Huginn d8 historical groups; no B64 rerun')
 policy_path.write_text(json.dumps(policy,indent=2)+'\n')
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
 if policy.get('temporary_pid')==os.getpid():
  policy.update(temporary_pid=None,temporary_work_pid=None,temporary_purpose='Remaining fixed Huginn panel queue ended; see receipts')
  policy_path.write_text(json.dumps(policy,indent=2)+'\n')
