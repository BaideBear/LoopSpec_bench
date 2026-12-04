import datetime,hashlib,json,os,pathlib,subprocess,tarfile,urllib.request
root=pathlib.Path('/root/gs/forest-narrow-admission-08f4721');root.mkdir();repo=root/'repo'
subprocess.run(['git','clone','--shared','--no-checkout','/root/gs/forest-steady-0b4ad20.retry1/repo',str(repo)],check=True)
subprocess.run(['git','-C',str(repo),'fetch','/root/gs/narrow-admission-main.bundle','HEAD'],check=True)
subprocess.run(['git','-C',str(repo),'checkout','--detach','08f4721'],check=True)
revision=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
for name in ('loopspec','copyloop'):
 p=repo/'third_party'/name;p.rmdir();p.symlink_to(pathlib.Path('/root/gs/LoopSpec_runtime/third_party')/name)
py='/root/gs/LoopSpec_runtime/.venvs/loopspec/bin/python'
env=dict(os.environ,PATH=str(pathlib.Path(py).parent)+':/usr/local/cuda/bin:'+os.environ['PATH'],LD_LIBRARY_PATH='/usr/local/cuda-13.0/compat',XDG_CACHE_HOME='/root/gs/LoopSpec_runtime/cache',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONPATH=str(repo/'tests')+':'+str(repo))
with (root/'cpu-validation.log').open('w') as log:
 subprocess.run([py,'-m','unittest','test_recurrent_narrow_admission','test_recurrent_narrow_chain','test_recurrent_narrow_budget','test_recurrent_narrow_protected','test_recurrent_shadowcache','test_audit_forest_probe','test_forest_evaluation','test_huginn_single_band','-q'],cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
assert 'Ran 54 tests' in (root/'cpu-validation.log').read_text()
policy_path=pathlib.Path('/root/gs/cluster-policy.json');policy=json.loads(policy_path.read_text())
assert policy['max_concurrent_gpus']==2 and policy['max_resident_gpus']==1 and policy['temporary_pid'] is None
assert policy['active_work_pid'] in (None,3217836)
if policy['active_work_pid']:
 assert b'huginn-single-band-b597284/driver.py' in pathlib.Path('/proc/3217836/cmdline').read_bytes()
assert not subprocess.check_output(['nvidia-smi','-i','6','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).split()
common=dict(assets='/root/gs/LoopSpec_runtime',cohort='/root/gs/LoopSpec_runtime/data/loopspec_bench/cohort.json',inputs=str(repo/'docs/research/global_speculation_forest/validation-prompts-v1.json'),huginn_backend_root='/root/gs/LoopSpec_runtime/local/huginn_backends/loopspec',model='ouro-1.4b',draft=1,tokens=128,canonical_free_slots=True,arms=['ar','loopcache1','loopfill16','chain_suffix4','chain_budget_protected_global3','chain_admit_local3','chain_admit_global3'])
plan=dict(role='development_only_not_mixed64',common=common,tasks=[dict(batch=32,tokens=16),dict(batch=64),dict(batch=1)],study_context='Confidence-ranked admission only; all existing chain nodes advance. Matched soft 3A envelope and explicit existing-path carry in global/local controls. Real borrowed new nodes only. Same-card AR and strong controls, once per arm, no new calibration or frozen64 input changes.')
(root/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
(root/'launch.json').write_text(json.dumps(dict(source_commit=revision,gpu=6,started=datetime.datetime.now(datetime.timezone.utc).isoformat(),concurrent_gpu7_pid=policy['active_work_pid'],concurrent_huginn_status=json.loads(pathlib.Path('/root/gs/huginn-single-band-b597284/status.json').read_text()),cpu_validation_sha256=hashlib.sha256((root/'cpu-validation.log').read_bytes()).hexdigest(),clean_snapshot_cpu_tests=54,remote_cpu_tests=54,formal_groups=0,finite_actual_work=True),indent=2)+'\n')
source=pathlib.Path('/root/gs/forest-protected-budget-0ff2ddf/driver.py').read_text().replace('protected-budget-20261204','narrow-admission-20261204').replace("'--gpus','7'","'--gpus','6'")
source=source.replace("if policy.get('active_work_pid')==os.getpid():","if policy.get('temporary_pid')==os.getpid():").replace("policy.update(active_work_pid=None,selection='Finite protected-budget job ended; see terminal receipts')","policy.update(temporary_pid=None,temporary_work_pid=None,temporary_purpose='Finite confidence-admission job ended; see receipts')")
(root/'driver.py').write_text(source);(root/'launcher.py').write_bytes(pathlib.Path(__file__).read_bytes())
archive=root/'launch-evidence.tar.gz'
with tarfile.open(archive,'w:gz') as tar:
 for name in ('launch.json','plan.json','cpu-validation.log','driver.py','launcher.py'):tar.add(root/name,arcname=name)
raw=archive.read_bytes();sha=hashlib.sha256(raw).hexdigest();url='http://10.0.255.254:4918/Storage(default)/MyData/LoopSpec_bench_20261203/backups/'+root.name+'-launch-evidence.tar.gz';op=urllib.request.build_opener(urllib.request.ProxyHandler({}))
with op.open(urllib.request.Request(url,data=raw,method='PUT'),timeout=45):pass
with op.open(url,timeout=45) as response:back=hashlib.sha256(response.read()).hexdigest()
assert sha==back
(root/'launch-backup.json').write_text(json.dumps(dict(url=url,bytes=len(raw),sha256=sha,readback_sha256=back,readback_verified=True),indent=2)+'\n')
assert not subprocess.check_output(['nvidia-smi','-i','6','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).split()
with (root/'worker.log').open('w') as log:worker=subprocess.Popen([py,str(root/'driver.py'),str(root)],cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(root/'worker.pid').write_text(str(worker.pid)+'\n');policy=json.loads(policy_path.read_text());assert policy['temporary_pid'] is None
policy.update(temporary_pid=worker.pid,temporary_work_pid=worker.pid,temporary_purpose='Finite confidence-ranked new-candidate admission experiment on GPU6');policy_path.write_text(json.dumps(policy,indent=2)+'\n')
print(json.dumps(dict(root=str(root),pid=worker.pid,gpu=6,tasks=3,timed_arms=21)),flush=True)
