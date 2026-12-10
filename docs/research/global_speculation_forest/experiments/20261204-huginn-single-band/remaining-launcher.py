import gzip,hashlib,json,os,pathlib,shutil,subprocess
root=pathlib.Path('/root/gs/huginn-single-band-remaining-b597284');root.mkdir();repo=root/'repo'
previous=pathlib.Path('/root/gs/huginn-single-band-b597284')
proof=json.loads((previous/'terminal-backup.json').read_text());assert proof['readback_verified'] and proof['sha256']==proof['readback_sha256']
assert json.loads((previous/'status.json').read_text())['stage']=='complete'
subprocess.run(['git','clone','--shared','--no-checkout','/root/gs/forest-steady-0b4ad20.retry1/repo',str(repo)],check=True)
subprocess.run(['git','-C',str(repo),'fetch','/root/gs/narrow-admission-main.bundle','HEAD'],check=True)
subprocess.run(['git','-C',str(repo),'checkout','--detach','b597284'],check=True)
revision=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
for name in ('loopspec','copyloop'):
 p=repo/'third_party'/name;p.rmdir();p.symlink_to(pathlib.Path('/root/gs/LoopSpec_runtime/third_party')/name)
py='/root/gs/LoopSpec_runtime/.venvs/loopspec/bin/python'
env=dict(os.environ,PATH=str(pathlib.Path(py).parent)+':/usr/local/cuda/bin:'+os.environ['PATH'],LD_LIBRARY_PATH='/usr/local/cuda-13.0/compat',XDG_CACHE_HOME='/root/gs/LoopSpec_runtime/cache',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONPATH=str(repo/'tests')+':'+str(repo))
import sys;sys.path.insert(0,str(repo))
from bench.recurrent.forest_evaluation import unseal
prior_path=previous/'repo/results/frozen64/historical-d8-b4/result.json.gz';prior=unseal(prior_path)
assert prior['status']=='ok' and len(prior['cases'])==9 and prior['code_commit']==revision and prior['cell']['batch']==4
methods=prior['summary']['methods'];assert all(v['matched_cases']==9 for v in methods.values())
assert methods['forest']['timing']['tokens_per_second']>max(v['timing']['tokens_per_second'] for k,v in methods.items() if k!='forest')
assert prior['gpu_uuid']=='GPU-58be08bf-a633-ff91-026d-3b66305e451e'
shutil.copyfile(previous/'cpu-validation.log',root/'cpu-validation.log');assert 'Ran 12 tests' in (root/'cpu-validation.log').read_text()
(root/'cpu-validation-reuse.json').write_text(json.dumps(dict(source_commit=revision,original_log=str(previous/'cpu-validation.log'),sha256=hashlib.sha256((root/'cpu-validation.log').read_bytes()).hexdigest(),scope='Exact same source and interpreter;12CPU checks and99B4 CUDA arms already passed'),indent=2)+'\n')
plan=repo/'results/candidate-plan.json.gz';plan.parent.mkdir(parents=True);shutil.copyfile(previous/'repo/results/candidate-plan.json.gz',plan)
payload=json.loads(gzip.decompress(plan.read_bytes()));assert payload['candidates']['huginn-3.5b']=='load_single16_copy8_quiet_metadata'
selected=[next(c for c in payload['cells'] if (c['model'],c['draft'],c['workload'],c['batch'])==('huginn-3.5b',8,'historical',b)) for b in (8,2,1,16,32,64)]
assert sum(c['timed_cases'] for c in selected)==55
common=[py,'-u','-m','scripts.run_forest_mixed64','--assets','/root/gs/LoopSpec_runtime','--cohort','/root/gs/LoopSpec_runtime/data/loopspec_bench/cohort.json','--mixed64-plan',str(repo/'docs/benchmarks/shared_a800_mixed64_20261202/frozen-plan.json.gz'),'--plan',str(plan),'--evidence',str(repo/'docs/benchmarks/shared_a800_mixed64_20261202/evidence/a800-evidence-2026-12-03.tar.gz'),'--model','huginn-3.5b','--draft','8','--huginn-backend-root','/root/gs/LoopSpec_runtime/local/huginn_backends/loopspec','--workload','historical','--gpu','7','--canonical-free-slots']
jobs=[]
for cell in selected:
 b=cell['batch'];out=repo/f'results/frozen64/historical-d8-b{b}'
 jobs.append(dict(batch=b,groups=cell['timed_cases'],slots_sha256=cell['slots_sha256'],output=str(out),command=common+['--batch',str(b)]+(['--allow-huginn-b64-costs'] if b==32 else [])+['--output',str(out)]))
(root/'launch.json').write_text(json.dumps(dict(code_commit=revision,candidate=payload['candidates']['huginn-3.5b'],frozen_plan_sha256=payload['mixed64_plan_sha256'],candidate_plan_sha256=hashlib.sha256(plan.read_bytes()).hexdigest(),remaining_groups=55,combined_panel_groups=64,timed_arms_per_group=11,jobs=jobs,scope='Same unified candidate original frozen64; B4 complete, no reexecution; B8/B2 first; no new calibration'),indent=2)+'\n')
(root/'dependency-receipt.json').write_text(json.dumps(dict(result_path=str(prior_path),sha256=hashlib.sha256(prior_path.read_bytes()).hexdigest(),completed_groups=9,batch=4,source_commit=revision,gpu_uuid=prior['gpu_uuid']),indent=2)+'\n')
(root/'preflight.json').write_text(json.dumps(dict(groups_by_batch={c['batch']:c['timed_cases'] for c in selected},same_candidate_and_source=True,B4_full_control_passed=True,cpu_checks_reused=12,no_new_calibration=True),indent=2)+'\n')
source=pathlib.Path('/root/gs/huginn-frozen64-remaining-e06d507/driver.py').read_text()
begin=source.index(" dependency=pathlib.Path(launch['dependency_root'])");end=source.index(" for job in launch['jobs']:",begin)
source=source[:begin]+" save('actual_inference',remaining_groups=55)\n backup('launch')\n"+source[end:]
source=source.replace("if policy.get('temporary_pid')==os.getpid():","if policy.get('active_work_pid')==os.getpid():")
source=source.replace("policy.update(temporary_pid=None,temporary_work_pid=None,temporary_purpose='Remaining fixed Huginn panel queue ended; see receipts')","policy.update(active_work_pid=None,selection='Unified Huginn remaining55 queue ended; see receipts')")
(root/'driver.py').write_text(source);(root/'launcher.py').write_bytes(pathlib.Path(__file__).read_bytes())
policy_path=pathlib.Path('/root/gs/cluster-policy.json');policy=json.loads(policy_path.read_text())
assert policy['active_work_pid'] is None and policy['temporary_pid'] is None and policy['max_concurrent_gpus']==2 and policy['max_resident_gpus']==1
assert not subprocess.check_output(['nvidia-smi','-i','7','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).split()
with (root/'worker.log').open('w') as log:worker=subprocess.Popen([py,str(root/'driver.py'),str(root)],cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(root/'worker.pid').write_text(str(worker.pid)+'\n');policy=json.loads(policy_path.read_text());assert policy['active_work_pid'] is None
policy.update(active_work_pid=worker.pid,selection='Actual unified Huginn candidate remaining55 original groups on GPU7; no B4 repeat');policy_path.write_text(json.dumps(policy,indent=2)+'\n')
print(json.dumps(dict(root=str(root),pid=worker.pid,gpu=7,remaining_groups=55,order=[8,2,1,16,32,64])),flush=True)
