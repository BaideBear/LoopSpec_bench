import datetime,gzip,hashlib,json,os,pathlib,signal,subprocess,sys,tarfile,time,urllib.request
revision='e06d507c6cd0fb6133310a3ae55fdc0e5e590127';root=pathlib.Path('/root/gs/forest-zero-frozen64-'+revision[:7]);root.mkdir();repo=root/'repo'
subprocess.run(['git','clone','--shared','--no-checkout','/root/gs/forest-steady-0b4ad20.retry1/repo',str(repo)],check=True)
subprocess.run(['git','-C',str(repo),'fetch','/root/gs/forest-huginn-panel.bundle','HEAD'],check=True)
subprocess.run(['git','-C',str(repo),'checkout','--detach',revision],check=True)
for name in ('loopspec','copyloop'):
 p=repo/'third_party'/name;p.rmdir();p.symlink_to(pathlib.Path('/root/gs/LoopSpec_runtime/third_party')/name)
py='/root/gs/LoopSpec_runtime/.venvs/loopspec/bin/python';env=dict(os.environ,PATH=str(pathlib.Path(py).parent)+':/usr/local/cuda/bin:'+os.environ['PATH'],LD_LIBRARY_PATH='/usr/local/cuda-13.0/compat',XDG_CACHE_HOME='/root/gs/LoopSpec_runtime/cache',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONPATH=str(repo/'tests')+':'+str(repo))
cpu=pathlib.Path('/root/gs/huginn-frozen64-remaining-e06d507/cpu-validation.log');assert 'Ran 30 tests' in cpu.read_text() and 'OK' in cpu.read_text()
(root/'cpu-validation-reuse.json').write_text(json.dumps(dict(source_commit=revision,source_file=str(cpu),sha256=hashlib.sha256(cpu.read_bytes()).hexdigest(),role='Exact same source/interpreter already passed 30 checks; zero-only mode also passed real B32/B64 GPU comparison'),indent=2)+'\n')
selection={'ouro-1.4b':'load_joint16_pausezero_ouro','ouro-2.6b':'load_joint16_ouro','huginn-3.5b':'load_joint16_quiet_metadata'};(root/'candidate-selection.json').write_text(json.dumps(selection,indent=2)+'\n')
plan=repo/'results/candidate-plan.json.gz'
subprocess.run([py,'-m','scripts.plan_forest_mixed64','--assets','/root/gs/LoopSpec_runtime','--cohort','/root/gs/LoopSpec_runtime/data/loopspec_bench/cohort.json','--mixed64-plan',str(repo/'docs/benchmarks/shared_a800_mixed64_20261202/frozen-plan.json.gz'),'--candidates',str(root/'candidate-selection.json'),'--output',str(plan)],cwd=repo,env=env,check=True)
payload=json.loads(gzip.decompress(plan.read_bytes()));cell,=[c for c in payload['cells'] if (c['model'],c['draft'],c['workload'],c['batch'])==('ouro-1.4b',1,'historical',64)];assert cell['timed_cases']==9
out=repo/'results/frozen64/historical-d1-b64'
command=[py,'-u','-m','scripts.run_forest_mixed64','--assets','/root/gs/LoopSpec_runtime','--cohort','/root/gs/LoopSpec_runtime/data/loopspec_bench/cohort.json','--mixed64-plan',str(repo/'docs/benchmarks/shared_a800_mixed64_20261202/frozen-plan.json.gz'),'--plan',str(plan),'--evidence',str(repo/'docs/benchmarks/shared_a800_mixed64_20261202/evidence/a800-evidence-2026-12-03.tar.gz'),'--model','ouro-1.4b','--draft','1','--workload','historical','--gpu','7','--batch','64','--canonical-free-slots','--output',str(out)]
(root/'launch.json').write_text(json.dumps(dict(code_commit=revision,candidate=selection['ouro-1.4b'],frozen_plan_sha256=payload['mixed64_plan_sha256'],candidate_plan_sha256=hashlib.sha256(plan.read_bytes()).hexdigest(),groups=9,timed_arms=99,scope='Observed historical frozen inputs; exploratory full-control confirmation, not a new blind cohort',new_competition_margin=None,new_head_gate=None,jobs=[dict(batch=64,output=str(out),command=command)]),indent=2)+'\n')
oldpid=3158767;oldroot=pathlib.Path('/root/gs/forest-competition-gpu-e06d507');active=json.loads((oldroot/'active-worker.json').read_text());oldout=pathlib.Path(active['output']);state=json.loads((oldout/'status.json').read_text());proof=json.loads((oldroot/'terminal-backup.json').read_text())
assert state['stage']=='ready_for_actual_work' and len(state['terminal'])==2 and state['pid']==oldpid
assert proof['readback_verified'] and proof['sha256']==proof['readback_sha256']
assert not list((oldout.parent/'competition-inbox').glob('*.json'))
oldcmd=pathlib.Path(f'/proc/{oldpid}/cmdline').read_bytes().replace(b'\0',b' ').decode();assert str(oldroot/'plan.json') in oldcmd and '--gpus 7' in oldcmd
apps=subprocess.check_output(['nvidia-smi','-i','7','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).split();assert apps==[str(oldpid)]
policy_path=pathlib.Path('/root/gs/cluster-policy.json');policy=json.loads(policy_path.read_text());assert policy['active_work_pid']==oldpid and policy['max_concurrent_gpus']==2 and policy['max_resident_gpus']==1
(root/'handover.json').write_text(json.dumps(dict(observed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),old_pid=oldpid,old_stage=state['stage'],old_completed_tasks=2,old_results_backed_up=True,old_inbox_empty=True,old_command=oldcmd,concurrent_gpu6_progress=json.loads(pathlib.Path('/root/gs/forest-huginn-frozen64-05a08f1/repo/results/frozen64/historical-d8-b64/progress.json').read_text())),indent=2)+'\n')
(root/'driver.py').write_bytes(pathlib.Path('/root/gs/zero-frozen64-gpu7-driver.py').read_bytes());(root/'launcher.py').write_bytes(pathlib.Path(__file__).read_bytes())
archive=root/'launch-evidence.tar.gz'
with tarfile.open(archive,'w:gz') as tar:
 for name in ('launch.json','handover.json','cpu-validation-reuse.json','driver.py','launcher.py','candidate-selection.json','repo/results/candidate-plan.json.gz'):tar.add(root/name,arcname=name)
raw=archive.read_bytes();sha=hashlib.sha256(raw).hexdigest();url='http://10.0.255.254:4918/Storage(default)/MyData/LoopSpec_bench_20261203/backups/'+root.name+'-launch-evidence.tar.gz';op=urllib.request.build_opener(urllib.request.ProxyHandler({}))
with op.open(urllib.request.Request(url,data=raw,method='PUT'),timeout=45) as response:code=response.status
with op.open(url,timeout=45) as response:back=hashlib.sha256(response.read()).hexdigest()
assert sha==back
(root/'launch-backup.json').write_text(json.dumps(dict(url=url,bytes=len(raw),sha256=sha,readback_sha256=back,readback_verified=True),indent=2)+'\n')
assert json.loads((oldout/'status.json').read_text())['stage']=='ready_for_actual_work'
assert pathlib.Path(f'/proc/{oldpid}/cmdline').read_bytes().replace(b'\0',b' ').decode()==oldcmd
os.kill(oldpid,signal.SIGTERM)
for _ in range(60):
 apps=subprocess.check_output(['nvidia-smi','-i','7','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).split()
 if not apps:break
 assert apps==[str(oldpid)],apps;time.sleep(1)
assert not apps
with (root/'worker.log').open('w') as log:worker=subprocess.Popen([py,str(root/'driver.py'),str(root)],cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(root/'worker.pid').write_text(str(worker.pid)+'\n');policy=json.loads(policy_path.read_text());assert policy['active_work_pid']==oldpid
policy.update(active_work_pid=worker.pid,selection='Actual zero-only Forest frozen B64 nine-group inference on GPU7');policy_path.write_text(json.dumps(policy,indent=2)+'\n')
print(json.dumps(dict(root=str(root),pid=worker.pid,gpu=7,groups=9,timed_arms=99,retired_idle_worker=oldpid)),flush=True)
