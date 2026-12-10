import gzip,hashlib,json,os,pathlib,shutil,subprocess,sys
root=pathlib.Path('/root/gs/huginn-independent-high-07b66de');root.mkdir();repo=root/'repo'
subprocess.run(['git','clone','--shared','--no-checkout','/root/gs/forest-steady-0b4ad20.retry1/repo',str(repo)],check=True)
subprocess.run(['git','-C',str(repo),'fetch','/root/gs/forest-independent-high-main.bundle','HEAD'],check=True)
subprocess.run(['git','-C',str(repo),'checkout','--detach','07b66de'],check=True)
revision=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
for name in ('loopspec','copyloop'):
 p=repo/'third_party'/name;p.rmdir();p.symlink_to(pathlib.Path('/root/gs/LoopSpec_runtime/third_party')/name)
py='/root/gs/LoopSpec_runtime/.venvs/loopspec/bin/python'
env=dict(os.environ,PATH=str(pathlib.Path(py).parent)+':/usr/local/cuda/bin:'+os.environ['PATH'],LD_LIBRARY_PATH='/usr/local/cuda-13.0/compat',XDG_CACHE_HOME='/root/gs/LoopSpec_runtime/cache',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONPATH=str(repo/'tests')+':'+str(repo))
with (root/'cpu-validation.log').open('w') as log:
 subprocess.run([py,'-m','unittest','test_forest_cost_closure','test_forest_costs','test_huginn_panel_compat','test_huginn_single_band','test_plan_forest_mixed64','test_forest_mixed_execution','-q'],cwd=repo,env=dict(env,CUDA_VISIBLE_DEVICES=''),stdout=log,stderr=subprocess.STDOUT,check=True)
assert 'Ran 17 tests' in (root/'cpu-validation.log').read_text()
selection={'ouro-1.4b':'load_joint16_ouro','ouro-2.6b':'load_joint16_ouro','huginn-3.5b':'load_single16_copy8_quiet_metadata'}
(root/'candidate-selection.json').write_text(json.dumps(selection,indent=2)+'\n')
plan=repo/'results/candidate-plan.json.gz'
subprocess.run([py,'-m','scripts.plan_forest_mixed64','--assets','/root/gs/LoopSpec_runtime','--cohort','/root/gs/LoopSpec_runtime/data/loopspec_bench/cohort.json','--mixed64-plan',str(repo/'docs/benchmarks/shared_a800_mixed64_20261202/frozen-plan.json.gz'),'--candidates',str(root/'candidate-selection.json'),'--output',str(plan)],cwd=repo,env=env,check=True)
archive=repo/'results/exact-input-closure.tar.gz';recovered=repo/'docs/research/global_speculation_forest/experiments/20261204-cost-dependencies/huginn-d8-b32-independent-calibration.json'
subprocess.run([py,'-m','scripts.close_forest_cost_archive','--archive',str(repo/'docs/benchmarks/shared_a800_mixed64_20261202/evidence/a800-evidence-2026-12-03.tar.gz'),'--recovered',str(recovered),'--output',str(archive),'--receipt',str(repo/'results/closure.json')],cwd=repo,env=env,check=True)
shutil.copyfile(repo/'results/closure.json',root/'closure.json')
shutil.copyfile(recovered,root/'recovered-original-input.json')
payload=json.loads(gzip.decompress(plan.read_bytes()));cells=[next(c for c in payload['cells'] if (c['model'],c['draft'],c['workload'],c['batch'])==('huginn-3.5b',8,'independent',b)) for b in (32,64)]
assert [c['timed_cases'] for c in cells]==[9,6] and sum(c['timed_cases'] for c in cells)==15
sys.path.insert(0,str(repo));from types import SimpleNamespace
from scripts.run_forest_mixed64 import select_cell
preflight=[]
for cell in cells:
 args=SimpleNamespace(plan=plan,assets=pathlib.Path('/root/gs/LoopSpec_runtime'),cohort=pathlib.Path('/root/gs/LoopSpec_runtime/data/loopspec_bench/cohort.json'),mixed64_plan=repo/'docs/benchmarks/shared_a800_mixed64_20261202/frozen-plan.json.gz',evidence=archive,model='huginn-3.5b',draft=8,workload='independent',batch=cell['batch'])
 _,_,records,slots,values,provenance=select_cell(args)
 assert len(slots)==cell['timed_cases']
 preflight.append(dict(batch=cell['batch'],groups=len(slots),slots_sha256=cell['slots_sha256'],arena=cell['arena'],packloop_sources=provenance))
(root/'preflight.json').write_text(json.dumps(dict(status='frozen_inputs_and_original_costs_verified_not_capacity_qualified',cells=preflight),indent=2)+'\n')
common=[py,'-u','-m','scripts.run_forest_mixed64','--assets','/root/gs/LoopSpec_runtime','--cohort','/root/gs/LoopSpec_runtime/data/loopspec_bench/cohort.json','--mixed64-plan',str(repo/'docs/benchmarks/shared_a800_mixed64_20261202/frozen-plan.json.gz'),'--plan',str(plan),'--evidence',str(archive),'--model','huginn-3.5b','--draft','8','--workload','independent','--gpu','6','--huginn-backend-root','/root/gs/LoopSpec_runtime/local/huginn_backends/loopspec','--canonical-free-slots']
jobs=[]
for c in cells:
 out=repo/f'results/frozen64/independent-d8-b{c["batch"]}'
 jobs.append(dict(batch=c['batch'],groups=c['timed_cases'],output=str(out),command=common+['--batch',str(c['batch']),'--output',str(out)]))
(root/'launch.json').write_text(json.dumps(dict(code_commit=revision,candidate=selection['huginn-3.5b'],gpu=6,workload='independent',draft=8,planned_groups=15,formal_panel_planned_groups=64,order=[32,64],frozen_plan_sha256=payload['mixed64_plan_sha256'],candidate_plan_sha256=hashlib.sha256(plan.read_bytes()).hexdigest(),evidence_archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),cpu_checks=17,no_new_calibration=True,jobs=jobs),indent=2)+'\n')
(root/'driver.py').write_bytes(pathlib.Path('/root/gs/huginn-independent-high-driver.py').read_bytes());(root/'launcher.py').write_bytes(pathlib.Path(__file__).read_bytes())
policy_path=pathlib.Path('/root/gs/cluster-policy.json');policy=json.loads(policy_path.read_text())
assert policy['max_concurrent_gpus']==2 and policy['max_resident_gpus']==1 and policy['temporary_pid'] is None
assert policy['active_work_pid'] in (None,3235217)
if policy['active_work_pid']:assert b'huginn-single-band-remaining-b597284/driver.py' in pathlib.Path('/proc/3235217/cmdline').read_bytes()
assert not subprocess.check_output(['nvidia-smi','-i','6','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).split()
with (root/'worker.log').open('w') as log:worker=subprocess.Popen([py,str(root/'driver.py'),str(root)],cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(root/'worker.pid').write_text(str(worker.pid)+'\n');policy=json.loads(policy_path.read_text());assert policy['temporary_pid'] is None
policy.update(temporary_pid=worker.pid,temporary_work_pid=worker.pid,temporary_purpose='Finite Huginn independent d8 B32/B64 original15 groups on GPU6');policy_path.write_text(json.dumps(policy,indent=2)+'\n')
print(json.dumps(dict(root=str(root),pid=worker.pid,gpu=6,groups=15,timed_arms=165,order=[32,64])),flush=True)
