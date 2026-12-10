import gzip,hashlib,importlib.util,json,os,pathlib,shutil,subprocess,sys
from copy import deepcopy
from types import SimpleNamespace
root=pathlib.Path('/root/gs/huginn-middle12-remaining55-188c396');root.mkdir();repo=root/'repo';previous=pathlib.Path('/root/gs/huginn-middle12-b8-188c396')
assert json.loads((previous/'status.json').read_text())['stage']=='complete'
proof=json.loads((previous/'terminal-backup.json').read_text());assert proof['readback_verified'] and proof['sha256']==proof['readback_sha256']
subprocess.run(['git','clone','--shared','--no-checkout','/root/gs/forest-steady-0b4ad20.retry1/repo',str(repo)],check=True)
subprocess.run(['git','-C',str(repo),'fetch','/root/gs/forest-b64-memory-main.bundle','HEAD'],check=True)
subprocess.run(['git','-C',str(repo),'checkout','--detach','188c396'],check=True)
revision=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
for name in ('loopspec','copyloop'):
 p=repo/'third_party'/name;p.rmdir();p.symlink_to(pathlib.Path('/root/gs/LoopSpec_runtime/third_party')/name)
py='/root/gs/LoopSpec_runtime/.venvs/loopspec/bin/python'
env=dict(os.environ,PATH=str(pathlib.Path(py).parent)+':/usr/local/cuda/bin:'+os.environ['PATH'],LD_LIBRARY_PATH='/usr/local/cuda-13.0/compat',XDG_CACHE_HOME='/root/gs/LoopSpec_runtime/cache',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONPATH=str(repo/'tests')+':'+str(repo))
sys.path.insert(0,str(repo))
from bench.common import digest
from bench.recurrent.forest_evaluation import unseal
from scripts.plan_forest_mixed64 import BASELINES
from scripts.run_forest_mixed64 import select_cell
plan=repo/'results/candidate-plan.json.gz';plan.parent.mkdir(parents=True);shutil.copyfile(previous/'repo/results/candidate-plan.json.gz',plan)
payload=json.loads(gzip.decompress(plan.read_bytes()));assert payload['candidates']['huginn-3.5b']=='load_single16_middle12_copy8_quiet_metadata'
frozen=repo/'docs/benchmarks/shared_a800_mixed64_20261202/frozen-plan.json.gz';evidence=repo/'docs/benchmarks/shared_a800_mixed64_20261202/evidence/a800-evidence-2026-12-03.tar.gz'
common=[py,'-u','-m','scripts.run_forest_mixed64','--assets','/root/gs/LoopSpec_runtime','--cohort','/root/gs/LoopSpec_runtime/data/loopspec_bench/cohort.json','--mixed64-plan',str(frozen),'--plan',str(plan),'--evidence',str(evidence),'--model','huginn-3.5b','--draft','8','--workload','historical','--gpu','7','--huginn-backend-root','/root/gs/LoopSpec_runtime/local/huginn_backends/loopspec','--canonical-free-slots']
jobs=[];preflight=[]
for batch in (64,32,16,4,2,1):
 args=SimpleNamespace(plan=plan,assets=pathlib.Path('/root/gs/LoopSpec_runtime'),cohort=pathlib.Path('/root/gs/LoopSpec_runtime/data/loopspec_bench/cohort.json'),mixed64_plan=frozen,evidence=evidence,model='huginn-3.5b',draft=8,workload='historical',batch=batch,allow_huginn_b64_costs=batch==32)
 _,cell,records,slots,values,provenance=select_cell(args);out=repo/f'results/frozen64/historical-d8-b{batch}'
 jobs.append(dict(batch=batch,groups=len(slots),cell_sha256=digest(cell),output=str(out),command=common+['--batch',str(batch)]+(['--allow-huginn-b64-costs'] if batch==32 else [])+['--output',str(out)]))
 preflight.append(dict(batch=batch,groups=len(slots),slots_sha256=cell['slots_sha256'],packloop_sources=provenance))
assert sum(j['groups'] for j in jobs)==55
launch=dict(code_commit=revision,candidate=payload['candidates']['huginn-3.5b'],gpu=7,gpu_uuid='GPU-58be08bf-a633-ff91-026d-3b66305e451e',frozen_plan_sha256=payload['mixed64_plan_sha256'],candidate_plan_sha256=hashlib.sha256(plan.read_bytes()).hexdigest(),remaining_groups=55,combined_panel_groups=64,methods=[*BASELINES,'forest'],backup_prefix='http://10.0.255.254:4918/Storage(default)/MyData/LoopSpec_bench_20261203/backups/',jobs=jobs)
(root/'driver.py').write_bytes(pathlib.Path('/root/gs/huginn-middle12-remaining-driver.py').read_bytes())
spec=importlib.util.spec_from_file_location('middle12_checked_driver',root/'driver.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
prior_path=previous/'repo/results/frozen64/historical-d8-b8/result.json.gz';prior=unseal(prior_path)
dep_cell,=[c for c in payload['cells'] if (c['model'],c['draft'],c['workload'],c['batch'])==('huginn-3.5b',8,'historical',8)]
dependency_job=dict(groups=9,cell_sha256=digest(dep_cell));assert module.verify_cell(prior,dependency_job,launch)
for key in ('code_commit','gpu_uuid','candidate_plan_sha256'):
 bad=dict(launch,**{key:'wrong'})
 try:module.verify_cell(prior,dependency_job,bad)
 except AssertionError:pass
 else:raise AssertionError('Completed-receipt validator accepted changed '+key)
shutil.copyfile(previous/'cpu-validation.log',root/'cpu-validation.log');assert 'Ran 24 tests' in (root/'cpu-validation.log').read_text()
(root/'cpu-validation-reuse.json').write_text(json.dumps(dict(source_commit=revision,original_log=str(previous/'cpu-validation.log'),sha256=hashlib.sha256((root/'cpu-validation.log').read_bytes()).hexdigest(),cpu_checks=24,real_B8_full_control_arms=99,queue_checker_validated_real_terminal_and_rejected_wrong_source_gpu_plan=True),indent=2)+'\n')
(root/'dependency-receipt.json').write_text(json.dumps(dict(batch=8,result_path=str(prior_path),sha256=hashlib.sha256(prior_path.read_bytes()).hexdigest(),completed_groups=9,source_commit=revision,gpu_uuid=prior['gpu_uuid']),indent=2)+'\n')
(root/'preflight.json').write_text(json.dumps(dict(status='all_remaining_original_inputs_and_existing_costs_verified',cells=preflight,remaining_groups=55,initial_B8_not_reexecuted=True),indent=2)+'\n')
(root/'launch.json').write_text(json.dumps(launch,indent=2)+'\n');(root/'launcher.py').write_bytes(pathlib.Path(__file__).read_bytes())
policy_path=pathlib.Path('/root/gs/cluster-policy.json');policy=json.loads(policy_path.read_text())
assert policy['active_work_pid'] is None and policy['max_concurrent_gpus']==2 and policy['max_resident_gpus']==1
assert policy['temporary_pid'] in (None,3266282)
if policy['temporary_pid']:assert b'huginn-b64-memory94-42cadee/driver.py' in pathlib.Path('/proc/3266282/cmdline').read_bytes()
assert not subprocess.check_output(['nvidia-smi','-i','7','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).split()
with (root/'worker.log').open('w') as log:p=subprocess.Popen([py,str(root/'driver.py'),str(root)],cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(root/'worker.pid').write_text(str(p.pid)+'\n');policy=json.loads(policy_path.read_text());assert policy['active_work_pid'] is None
policy.update(active_work_pid=p.pid,selection='Actual unified middle12 original remaining55 on GPU7; B64/B32/B16 first, no completed-B8 rerun');policy_path.write_text(json.dumps(policy,indent=2)+'\n')
print(json.dumps(dict(root=str(root),pid=p.pid,gpu=7,remaining_groups=55,order=[64,32,16,4,2,1])),flush=True)
