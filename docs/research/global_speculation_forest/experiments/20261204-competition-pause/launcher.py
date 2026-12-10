import datetime,hashlib,json,os,pathlib,signal,subprocess,sys,tarfile,time,urllib.request
revision='e06d507c6cd0fb6133310a3ae55fdc0e5e590127'
root=pathlib.Path('/root/gs/forest-competition-gpu-'+revision[:7]);root.mkdir()
repo=pathlib.Path('/root/gs/huginn-frozen64-remaining-e06d507/repo');assert subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()==revision
(root/'repo').symlink_to(repo)
oldpid=3010835;oldroot=pathlib.Path('/root/gs/forest-b1-diversity-8e3e8b8');oldout=oldroot/'repo/results/b1-diversity-20261204';oldstate=json.loads((oldout/'status.json').read_text())
assert oldstate['stage']=='ready_for_actual_work' and oldstate['pid']==oldpid and len(oldstate['terminal'])==7
cmd=pathlib.Path(f'/proc/{oldpid}/cmdline').read_bytes().replace(b'\0',b' ').decode();assert str(oldroot/'plan.json') in cmd and '--gpus 7' in cmd
receipts=[oldout/f'{i:03d}.json.gz' for i in range(7)]
import gzip
consumed={json.loads(gzip.decompress(p.read_bytes()))['resident_worker']['plan_sha256'] for p in receipts}
for p in (oldroot/'repo/results/inbox').glob('*.json'):assert hashlib.sha256(p.read_bytes()).hexdigest() in consumed
apps=subprocess.check_output(['nvidia-smi','-i','7','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).split()
assert apps==[str(oldpid)],apps
policy_path=pathlib.Path('/root/gs/cluster-policy.json');policy=json.loads(policy_path.read_text())
assert policy['active_work_pid']==oldpid and policy['max_resident_gpus']==1 and policy['max_concurrent_gpus']==2 and policy['temporary_pid']==3151884
source_cpu=pathlib.Path('/root/gs/huginn-frozen64-remaining-e06d507/cpu-validation.log');assert 'Ran 30 tests' in source_cpu.read_text() and 'OK' in source_cpu.read_text()
(root/'cpu-validation-reuse.json').write_text(json.dumps(dict(source_commit=revision,source_file=str(source_cpu),sha256=hashlib.sha256(source_cpu.read_bytes()).hexdigest(),role='Same source and interpreter already passed all 30 CPU tests; no rerun'),indent=2)+'\n')
plan=dict(role='development_only_not_mixed64',common=dict(assets='/root/gs/LoopSpec_runtime',cohort='/root/gs/LoopSpec_runtime/data/loopspec_bench/cohort.json',inputs=str(repo/'docs/research/global_speculation_forest/validation-prompts-v1.json'),model='ouro-1.4b',draft=1,tokens=128,huginn_backend_root='/root/gs/LoopSpec_runtime/local/huginn_backends/loopspec',canonical_free_slots=True,arms=['ar','loopcache1','load_joint16_pausegap0125_ouro','load_joint16_ouro','load_joint16_pausezero_ouro','load_joint16local_pausegap0125_ouro']),tasks=[dict(batch=32,tokens=16),dict(batch=64)],study_context='Fixed .125 cumulative relative path gap, no threshold sweep or head gate. Same card inputs and physical arena per task. B32/16 activation validation then B64/128 once per arm. Development only. GPU6 Huginn formal run continues concurrently; record overlap and do not mix old-card absolute times.')
(root/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
(root/'handover.json').write_text(json.dumps(dict(observed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),old_pid=oldpid,old_command=cmd,old_stage=oldstate['stage'],old_completed_tasks=7,inbox_all_consumed=True,gpu7_compute_pids=apps,old_results_preserved=True,concurrent_gpu6_pid=3151884,concurrent_gpu6_progress=json.loads(pathlib.Path('/root/gs/forest-huginn-frozen64-05a08f1/repo/results/frozen64/historical-d8-b64/progress.json').read_text()),retired_receipt_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in receipts}),indent=2)+'\n')
(root/'launcher.py').write_bytes(pathlib.Path(__file__).read_bytes())
archive=root/'launch-evidence.tar.gz'
with tarfile.open(archive,'w:gz') as tar:
 for name in ('plan.json','handover.json','cpu-validation-reuse.json','launcher.py'):tar.add(root/name,arcname=name)
raw=archive.read_bytes();sha=hashlib.sha256(raw).hexdigest();url='http://10.0.255.254:4918/Storage(default)/MyData/LoopSpec_bench_20261203/backups/'+root.name+'-launch-evidence.tar.gz'
op=urllib.request.build_opener(urllib.request.ProxyHandler({}))
with op.open(urllib.request.Request(url,data=raw,method='PUT'),timeout=45) as response:code=response.status
with op.open(url,timeout=45) as response:back=hashlib.sha256(response.read()).hexdigest()
assert back==sha
(root/'launch-backup.json').write_text(json.dumps(dict(url=url,bytes=len(raw),sha256=sha,readback_sha256=back,readback_verified=True),indent=2)+'\n')
# Only the confirmed idle service started by this task is retired. No results,
# source, queues or foreign processes are changed.
current=json.loads((oldout/'status.json').read_text());assert current['stage']=='ready_for_actual_work' and len(current['terminal'])==7
assert pathlib.Path(f'/proc/{oldpid}/cmdline').read_bytes().replace(b'\0',b' ').decode()==cmd
os.kill(oldpid,signal.SIGTERM)
for _ in range(60):
 apps=subprocess.check_output(['nvidia-smi','-i','7','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).split()
 if not apps:break
 assert apps==[str(oldpid)],apps
 time.sleep(1)
assert not apps,'Retired CUDA context did not release GPU7'
py='/root/gs/LoopSpec_runtime/.venvs/loopspec/bin/python';env=dict(os.environ,PATH=str(pathlib.Path(py).parent)+':/usr/local/cuda/bin:'+os.environ['PATH'],LD_LIBRARY_PATH='/usr/local/cuda-13.0/compat',XDG_CACHE_HOME='/root/gs/LoopSpec_runtime/cache',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONPATH=str(repo/'tests')+':'+str(repo))
out=repo/'results/competition-20261204';inbox=repo/'results/competition-inbox'
command=[py,'-u','-m','scripts.run_forest_work_queue','--plan',str(root/'plan.json'),'--output',str(out),'--inbox',str(inbox),'--gpus','7']
with (root/'worker.log').open('w') as log:worker=subprocess.Popen(command,cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(root/'worker.pid').write_text(str(worker.pid)+'\n')
policy=json.loads(policy_path.read_text());assert policy['active_work_pid']==oldpid
policy.update(active_work_pid=worker.pid,selection='Actual resident competition-path Forest inference worker on GPU7',resident_gpu_index=7)
policy_path.write_text(json.dumps(policy,indent=2)+'\n')
(root/'active-worker.json').write_text(json.dumps(dict(pid=worker.pid,command=command,source_commit=revision,output=str(out),gpu=7,permanent_real_worker=True,concurrent_gpu6_pid=3151884),indent=2)+'\n')
print(json.dumps(dict(root=str(root),pid=worker.pid,gpu=7,retired_idle_pid=oldpid,source_commit=revision)),flush=True)
