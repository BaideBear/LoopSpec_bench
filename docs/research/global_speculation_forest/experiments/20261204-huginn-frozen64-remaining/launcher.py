import gzip,hashlib,json,os,pathlib,subprocess,sys
revision=sys.argv[1];root=pathlib.Path('/root/gs/huginn-frozen64-remaining-'+revision[:7]);root.mkdir();repo=root/'repo'
subprocess.run(['git','clone','--shared','--no-checkout','/root/gs/forest-steady-0b4ad20.retry1/repo',str(repo)],check=True)
subprocess.run(['git','-C',str(repo),'fetch','/root/gs/forest-huginn-panel.bundle','HEAD'],check=True)
subprocess.run(['git','-C',str(repo),'checkout','--detach',revision],check=True)
for name in ('loopspec','copyloop'):
 p=repo/'third_party'/name;p.rmdir();p.symlink_to(pathlib.Path('/root/gs/LoopSpec_runtime/third_party')/name)
py='/root/gs/LoopSpec_runtime/.venvs/loopspec/bin/python'
env=dict(os.environ,PATH=str(pathlib.Path(py).parent)+':/usr/local/cuda/bin:'+os.environ['PATH'],LD_LIBRARY_PATH='/usr/local/cuda-13.0/compat',XDG_CACHE_HOME='/root/gs/LoopSpec_runtime/cache',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONPATH=str(repo/'tests')+':'+str(repo))
with (root/'cpu-validation.log').open('w') as log:
 test=subprocess.run([py,'-m','unittest','test_forest_costs','test_forest_disabled_mode_compat','test_forest_mixed_execution','test_plan_forest_mixed64','test_packloop_ragged','test_forest_evaluation','test_forest_kv_placement','test_recurrent_forest_competition_pause'],cwd=repo,env=dict(env,CUDA_VISIBLE_DEVICES=''),stdout=log,stderr=subprocess.STDOUT)
print((root/'cpu-validation.log').read_text(),flush=True);assert test.returncode==0
selection={'ouro-1.4b':'load_joint16_conditional08_ouro','ouro-2.6b':'load_joint16_ouro','huginn-3.5b':'load_joint16_quiet_metadata'}
(root/'candidate-selection.json').write_text(json.dumps(selection,indent=2)+'\n')
plan=repo/'results/candidate-plan.json.gz'
subprocess.run([py,'-m','scripts.plan_forest_mixed64','--assets','/root/gs/LoopSpec_runtime','--cohort','/root/gs/LoopSpec_runtime/data/loopspec_bench/cohort.json','--mixed64-plan',str(repo/'docs/benchmarks/shared_a800_mixed64_20261202/frozen-plan.json.gz'),'--candidates',str(root/'candidate-selection.json'),'--output',str(plan)],cwd=repo,env=env,check=True)
payload=json.loads(gzip.decompress(plan.read_bytes()));selected=[next(c for c in payload['cells'] if (c['model'],c['draft'],c['workload'],c['batch'])==('huginn-3.5b',8,'historical',b)) for b in (32,16,8,4,2,1)]
assert sum(c['timed_cases'] for c in selected)==55 and payload['mixed64_plan_sha256']=='1f626be4f48d94b9314370924034795a9ae28bc67fdaacad8fab10b7c7e4a7cc'
common=[py,'-u','-m','scripts.run_forest_mixed64','--assets','/root/gs/LoopSpec_runtime','--cohort','/root/gs/LoopSpec_runtime/data/loopspec_bench/cohort.json','--mixed64-plan',str(repo/'docs/benchmarks/shared_a800_mixed64_20261202/frozen-plan.json.gz'),'--plan',str(plan),'--evidence',str(repo/'docs/benchmarks/shared_a800_mixed64_20261202/evidence/a800-evidence-2026-12-03.tar.gz'),'--model','huginn-3.5b','--draft','8','--huginn-backend-root','/root/gs/LoopSpec_runtime/local/huginn_backends/loopspec','--workload','historical','--gpu','6','--canonical-free-slots']
jobs=[]
for cell in selected:
 b=cell['batch'];out=repo/f'results/frozen64/historical-d8-b{b}'
 command=common+['--batch',str(b)]+(['--allow-huginn-b64-costs'] if b==32 else [])+['--output',str(out)]
 jobs.append(dict(batch=b,groups=cell['timed_cases'],slots_sha256=cell['slots_sha256'],output=str(out),command=command))
(root/'launch.json').write_text(json.dumps(dict(code_commit=revision,model='huginn-3.5b',draft=8,workload='historical',candidate=selection['huginn-3.5b'],frozen_plan_sha256=payload['mixed64_plan_sha256'],candidate_plan_sha256=hashlib.sha256(plan.read_bytes()).hexdigest(),dependency_pid=3151884,dependency_root='/root/gs/forest-huginn-frozen64-05a08f1',remaining_groups=55,combined_panel_groups=64,timed_arms_per_group=11,canonical_free_slots=True,new_competition_pause_enabled=False,borrowed_costs='Historical B32 only: existing B64 active-count surface, always disclosed; no calibration',jobs=jobs),indent=2)+'\n')
(root/'preflight.json').write_text(json.dumps(dict(status='input_plan_verified_not_gpu_admitted',groups_by_batch={c['batch']:c['timed_cases'] for c in selected},original_frozen_inputs_unchanged=True,source_compatibility_test='test_forest_disabled_mode_compat; current algorithms vs actual 05a08f1 producer',gpu_work_before_dependency_ends=False),indent=2)+'\n')
(root/'driver.py').write_bytes(pathlib.Path('/root/gs/huginn-frozen64-remaining-driver.py').read_bytes())
(root/'launcher.py').write_bytes(pathlib.Path(__file__).read_bytes())
with (root/'worker.log').open('w') as log:
 process=subprocess.Popen([py,str(root/'driver.py'),str(root)],cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(root/'worker.pid').write_text(str(process.pid)+'\n')
print(json.dumps(dict(root=str(root),pid=process.pid,remaining_groups=55,gpu_work_now=False,dependency_pid=3151884)),flush=True)
