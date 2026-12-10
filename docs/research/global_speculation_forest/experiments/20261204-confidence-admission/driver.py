import datetime,hashlib,json,os,pathlib,subprocess,sys,tarfile,traceback,urllib.request
root=pathlib.Path(sys.argv[1]);repo=root/'repo';policy_path=pathlib.Path('/root/gs/cluster-policy.json')
py='/root/gs/LoopSpec_runtime/.venvs/loopspec/bin/python'
status={};command=[py,'-u','-m','scripts.run_forest_work_queue','--plan',str(root/'plan.json'),'--output',str(repo/'results/narrow-admission-20261204'),'--gpus','6']
def save(stage,**extra):
 status.update(stage=stage,pid=os.getpid(),updated=datetime.datetime.now(datetime.timezone.utc).isoformat(),**extra)
 (root/'status.json').write_text(json.dumps(status,indent=2)+'\n')
def backup():
 archive=root/'terminal-evidence.tar.gz'
 with tarfile.open(archive,'w:gz') as tar:
  for name in ('launch.json','plan.json','cpu-validation.log','driver.py','launcher.py','status.json','worker.log'):
   if (root/name).is_file():tar.add(root/name,arcname=name)
  out=repo/'results/narrow-admission-20261204'
  if out.exists():tar.add(out,arcname='receipts')
 raw=archive.read_bytes();sha=hashlib.sha256(raw).hexdigest();url='http://10.0.255.254:4918/Storage(default)/MyData/LoopSpec_bench_20261203/backups/'+root.name+'-terminal-evidence.tar.gz';op=urllib.request.build_opener(urllib.request.ProxyHandler({}))
 with op.open(urllib.request.Request(url,data=raw,method='PUT'),timeout=45) as response:code=response.status
 with op.open(url,timeout=45) as response:back=hashlib.sha256(response.read()).hexdigest()
 assert back==sha
 (root/'terminal-backup.json').write_text(json.dumps(dict(url=url,bytes=len(raw),sha256=sha,readback_sha256=back,readback_verified=True),indent=2)+'\n')
try:
 save('actual_inference',command=command)
 p=subprocess.run(command,cwd=repo)
 q=json.loads((repo/'results/narrow-admission-20261204/status.json').read_text())
 good=p.returncode==0 and q['stage']=='complete' and len(q['terminal'])==3
 save('complete' if good else 'failed',returncode=p.returncode,queue=q)
 backup()
 if not good:raise RuntimeError('Finite development queue failed; preserve original failure evidence')
except BaseException:
 (root/'failure.txt').write_text(traceback.format_exc());save('failed',exception=traceback.format_exc())
 try:backup()
 except Exception:traceback.print_exc()
 raise
finally:
 policy=json.loads(policy_path.read_text())
 if policy.get('temporary_pid')==os.getpid():
  policy.update(temporary_pid=None,temporary_work_pid=None,temporary_purpose='Finite confidence-admission job ended; see receipts')
  policy_path.write_text(json.dumps(policy,indent=2)+'\n')
