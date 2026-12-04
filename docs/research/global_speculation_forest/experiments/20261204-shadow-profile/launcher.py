import datetime,json,os,pathlib,subprocess
root=pathlib.Path('/root/gs/forest-shadow-profile-bf71d30.retry2');root.mkdir();repo=root/'repo'
subprocess.run(['git','clone','--shared','--no-checkout','/root/gs/forest-steady-0b4ad20.retry1/repo',str(repo)],check=True)
subprocess.run(['git','-C',str(repo),'fetch','/root/gs/forest-shadow-profile.bundle','HEAD'],check=True)
subprocess.run(['git','-C',str(repo),'checkout','--detach','bf71d30'],check=True)
for name in ('loopspec','copyloop'):
 p=repo/'third_party'/name;p.rmdir();p.symlink_to(pathlib.Path('/root/gs/LoopSpec_runtime/third_party')/name)
policy_path=pathlib.Path('/root/gs/cluster-policy.json');policy=json.loads(policy_path.read_text());assert policy['active_work_pid'] is None and policy['max_concurrent_gpus']==2 and policy['max_resident_gpus']==1
assert not subprocess.check_output(['nvidia-smi','-i','7','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).split()
assert policy['temporary_pid']==3157810 and b'huginn-frozen64-remaining-e06d507/driver.py' in pathlib.Path('/proc/3157810/cmdline').read_bytes()
py='/root/gs/LoopSpec_runtime/.venvs/loopspec/bin/python';env=dict(os.environ,PATH=str(pathlib.Path(py).parent)+':/usr/local/cuda/bin:'+os.environ['PATH'],LD_LIBRARY_PATH='/usr/local/cuda-13.0/compat',XDG_CACHE_HOME='/root/gs/LoopSpec_runtime/cache',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONPATH=str(repo/'tests')+':'+str(repo))
output_root=repo/'results/shadow-profile-diagnostic'
output_root.parent.mkdir(parents=True)
assert output_root.resolve().is_relative_to(repo.resolve())
nsys=subprocess.check_output(['bash','-c','command -v nsys'],env=env,text=True).strip();assert nsys
(root/'driver.py').write_bytes(pathlib.Path('/root/gs/shadow-profile-driver.py').read_bytes());(root/'launcher.py').write_bytes(pathlib.Path(__file__).read_bytes())
(root/'launch.json').write_text(json.dumps(dict(source_commit=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip(),role='diagnostic_trace_not_timing',predecessor_failed_root='/root/gs/forest-shadow-profile-bf71d30',retry_reason='Output must be inside immutable code checkout; predecessor failed before measurement',gpu=7,concurrent_huginn_pid=3157810,nsys=nsys,capture_start=32,capture_steps=128,arms=['loopcache1','shadowcache_zero','shadowcache_global2'],sequential=True,profile_once_per_arm=True),indent=2)+'\n')
with (root/'worker.log').open('w') as log:p=subprocess.Popen([py,str(root/'driver.py'),str(root)],cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(root/'worker.pid').write_text(str(p.pid)+'\n');policy=json.loads(policy_path.read_text());assert policy['active_work_pid'] is None
policy.update(active_work_pid=p.pid,selection='Actual finite sequential diagnostic inference on GPU7, not timing results');policy_path.write_text(json.dumps(policy,indent=2)+'\n')
print(json.dumps(dict(root=str(root),pid=p.pid,gpu=7,source_commit='bf71d30')),flush=True)
