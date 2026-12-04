import datetime,hashlib,json,os,pathlib,subprocess,tarfile,urllib.request
root=pathlib.Path('/root/gs/forest-narrow-chain-3513024');repo=root/'repo'
revision=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip();assert revision.startswith('3513024') and not (root/'worker.pid').exists()
cpu=(root/'cpu-validation.log').read_text();assert 'Ran 30 tests' in cpu and '\nOK' in cpu
policy_path=pathlib.Path('/root/gs/cluster-policy.json');policy=json.loads(policy_path.read_text())
assert policy['max_concurrent_gpus']==2 and policy['max_resident_gpus']==1 and policy.get('active_work_pid') is None
assert not subprocess.check_output(['nvidia-smi','-i','7','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).split()
other=policy['temporary_pid'];assert other==3157810 and b'huginn-frozen64-remaining-e06d507/driver.py' in pathlib.Path(f'/proc/{other}/cmdline').read_bytes()
common=dict(assets='/root/gs/LoopSpec_runtime',cohort='/root/gs/LoopSpec_runtime/data/loopspec_bench/cohort.json',inputs=str(repo/'docs/research/global_speculation_forest/validation-prompts-v1.json'),huginn_backend_root='/root/gs/LoopSpec_runtime/local/huginn_backends/loopspec',model='ouro-1.4b',draft=1,tokens=128,canonical_free_slots=True,arms=['ar','loopcache1','loopfill16','chain_suffix0','chain_suffix4'])
plan=dict(role='development_only_not_mixed64',common=common,tasks=[dict(batch=32,tokens=16),dict(batch=64),dict(batch=1)],study_context='Cheap M1 .125 margin, local single-path suffix up to four nodes and verified full-depth target cascade. Off control physically identical to M1. This primitive uses per-request width, NOT global allocation. Each arm once, same card/arena, no new calibration. Development cohort distinct from original frozen64; do not report these tasks as formal samples.')
(root/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
(root/'launch.json').write_text(json.dumps(dict(source_commit=revision,gpu=7,started=datetime.datetime.now(datetime.timezone.utc).isoformat(),concurrent_gpu6_pid=other,concurrent_huginn_status=json.loads(pathlib.Path('/root/gs/huginn-frozen64-remaining-e06d507/status.json').read_text()),cpu_validation_sha256=hashlib.sha256((root/'cpu-validation.log').read_bytes()).hexdigest(),clean_snapshot_cpu_tests=30,final_diagnostic_followup_tests=6,remote_cpu_tests=30,formal_groups=0,finite_actual_work=True),indent=2)+'\n')
(root/'launcher.py').write_bytes(pathlib.Path(__file__).read_bytes())
archive=root/'launch-evidence.tar.gz'
with tarfile.open(archive,'w:gz') as tar:
 for name in ('launch.json','plan.json','cpu-validation.log','driver.py','launcher.py'):tar.add(root/name,arcname=name)
raw=archive.read_bytes();sha=hashlib.sha256(raw).hexdigest();url='http://10.0.255.254:4918/Storage(default)/MyData/LoopSpec_bench_20261203/backups/'+root.name+'-launch-evidence.tar.gz';op=urllib.request.build_opener(urllib.request.ProxyHandler({}))
with op.open(urllib.request.Request(url,data=raw,method='PUT'),timeout=45) as r:code=r.status
with op.open(url,timeout=45) as r:back=hashlib.sha256(r.read()).hexdigest()
assert back==sha
(root/'launch-backup.json').write_text(json.dumps(dict(url=url,bytes=len(raw),sha256=sha,readback_sha256=back,readback_verified=True),indent=2)+'\n')
assert not subprocess.check_output(['nvidia-smi','-i','7','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).split()
py='/root/gs/LoopSpec_runtime/.venvs/loopspec/bin/python';env=dict(os.environ,PATH=str(pathlib.Path(py).parent)+':/usr/local/cuda/bin:'+os.environ['PATH'],LD_LIBRARY_PATH='/usr/local/cuda-13.0/compat',XDG_CACHE_HOME='/root/gs/LoopSpec_runtime/cache',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONPATH=str(repo/'tests')+':'+str(repo))
with (root/'worker.log').open('w') as log:worker=subprocess.Popen([py,str(root/'driver.py'),str(root)],cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(root/'worker.pid').write_text(str(worker.pid)+'\n');policy=json.loads(policy_path.read_text());assert policy['active_work_pid'] is None
policy.update(active_work_pid=worker.pid,resident_gpu_index=7,selection='Actual finite narrow suffix chain development on GPU7; original Huginn queue remains on GPU6');policy_path.write_text(json.dumps(policy,indent=2)+'\n')
print(json.dumps(dict(root=str(root),pid=worker.pid,gpu=7,source_commit=revision,tasks=3,timed_arms=15)),flush=True)
