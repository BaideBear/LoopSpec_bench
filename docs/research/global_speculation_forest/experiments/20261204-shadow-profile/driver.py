import datetime,hashlib,json,os,pathlib,subprocess,sys,tarfile,traceback,urllib.request
root=pathlib.Path(sys.argv[1]);repo=root/'repo';state=dict(role='diagnostic_trace_not_timing',pid=os.getpid(),gpu=7,stage='starting',completed=[])
trace_root=repo/'results/shadow-profile-diagnostic'
policy_path=pathlib.Path('/root/gs/cluster-policy.json')
def save(stage,**kw):
 state.update(stage=stage,updated=datetime.datetime.now(datetime.timezone.utc).isoformat(),**kw);(root/'status.json').write_text(json.dumps(state,indent=2)+'\n')
def backup():
 archive=root/'terminal-evidence.tar.gz'
 with tarfile.open(archive,'w:gz') as tar:
  for n in ('launch.json','launcher.py','driver.py','status.json'):
   tar.add(root/n,arcname=n)
  if trace_root.exists():tar.add(trace_root,arcname='traces')
 raw=archive.read_bytes();sha=hashlib.sha256(raw).hexdigest();url='http://10.0.255.254:4918/Storage(default)/MyData/LoopSpec_bench_20261203/backups/'+root.name+'-terminal-evidence.tar.gz';op=urllib.request.build_opener(urllib.request.ProxyHandler({}))
 with op.open(urllib.request.Request(url,data=raw,method='PUT'),timeout=45) as r:code=r.status
 with op.open(url,timeout=45) as r:back=hashlib.sha256(r.read()).hexdigest()
 assert sha==back
 (root/'terminal-backup.json').write_text(json.dumps(dict(url=url,bytes=len(raw),sha256=sha,readback_sha256=back,readback_verified=True),indent=2)+'\n')
try:
 save('starting');trace_root.mkdir(parents=True)
 for arm in ('loopcache1','shadowcache_zero','shadowcache_global2'):
  out=trace_root/arm;out.mkdir()
  command=[sys.executable,'-u','-m','scripts.profile_forest','--profile-arm',arm,'--capture-start','32','--capture-steps','128','--output',str(out/'profile.json.gz'),'--gpu','7','--assets','/root/gs/LoopSpec_runtime','--cohort','/root/gs/LoopSpec_runtime/data/loopspec_bench/cohort.json','--inputs',str(repo/'docs/research/global_speculation_forest/validation-prompts-v1.json'),'--model','ouro-1.4b','--draft','1','--batch','64','--tokens','128','--canonical-free-slots']
  save('actual_profile',arm=arm,command=command)
  with (out/'profile.log').open('w') as log:r=subprocess.run(command,cwd=repo,stdout=log,stderr=subprocess.STDOUT)
  if r.returncode:raise RuntimeError(f'{arm} profiling failed, exit={r.returncode}')
  with (out/'stats.log').open('w') as log:r=subprocess.run(['nsys','stats','--report','cuda_gpu_kern_sum,cuda_api_sum,nvtx_sum','--format','csv','--output',str(out/'stats'),str(out/(arm+'.nsys-rep'))],stdout=log,stderr=subprocess.STDOUT)
  if r.returncode:raise RuntimeError(f'{arm} stats failed, exit={r.returncode}')
  state['completed'].append(arm);save('profile_terminal')
 save('complete');backup()
except BaseException:
 (root/'failure.txt').write_text(traceback.format_exc());save('failed',exception=traceback.format_exc())
 try:backup()
 except Exception:traceback.print_exc()
 raise
finally:
 policy=json.loads(policy_path.read_text())
 if policy.get('active_work_pid')==os.getpid():
  policy.update(active_work_pid=None,selection='Finite diagnostic job ended; see trace evidence');policy_path.write_text(json.dumps(policy,indent=2)+'\n')
