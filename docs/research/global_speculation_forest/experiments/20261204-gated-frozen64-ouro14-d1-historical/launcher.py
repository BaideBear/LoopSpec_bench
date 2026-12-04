import gzip,hashlib,json,os,pathlib,subprocess,sys
revision=sys.argv[1];root=pathlib.Path('/root/gs/forest-gated-frozen64-'+revision[:7]);root.mkdir();repo=root/'repo'
subprocess.run(['git','clone','--shared','--no-checkout','/root/gs/forest-steady-0b4ad20.retry1/repo',str(repo)],check=True)
subprocess.run(['git','-C',str(repo),'fetch','/root/gs/forest-gated-frozen.bundle','HEAD'],check=True)
subprocess.run(['git','-C',str(repo),'checkout','--detach',revision],check=True)
for name in ('loopspec','copyloop'):
 p=repo/'third_party'/name;p.rmdir();p.symlink_to(pathlib.Path('/root/gs/LoopSpec_runtime/third_party')/name)
py='/root/gs/LoopSpec_runtime/.venvs/loopspec/bin/python'
env=dict(os.environ,PATH=str(pathlib.Path(py).parent)+':/usr/local/cuda/bin:'+os.environ['PATH'],LD_LIBRARY_PATH='/usr/local/cuda-13.0/compat',XDG_CACHE_HOME='/root/gs/LoopSpec_runtime/cache',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONPATH=str(repo/'tests')+':'+str(repo))
with (root/'cpu-validation.log').open('w') as f:
 test=subprocess.run([py,'-m','unittest','test_plan_forest_mixed64','test_forest_evaluation','test_forest_kv_placement','test_recurrent_forest_conditional_feedback','test_forest_costs'],cwd=repo,env=dict(env,CUDA_VISIBLE_DEVICES=''),stdout=f,stderr=subprocess.STDOUT)
print((root/'cpu-validation.log').read_text(),flush=True);assert test.returncode==0
selection={'ouro-1.4b':'load_joint16_conditional08_ouro','ouro-2.6b':'load_joint16_ouro','huginn-3.5b':'load_joint16_quiet_metadata'}
(root/'candidate-selection.json').write_text(json.dumps(selection,indent=2)+'\n')
plan=repo/'results/candidate-plan.json.gz'
subprocess.run([py,'-m','scripts.plan_forest_mixed64','--assets','/root/gs/LoopSpec_runtime','--cohort','/root/gs/LoopSpec_runtime/data/loopspec_bench/cohort.json','--mixed64-plan',str(repo/'docs/benchmarks/shared_a800_mixed64_20261202/frozen-plan.json.gz'),'--candidates',str(root/'candidate-selection.json'),'--output',str(plan)],cwd=repo,env=env,check=True)
payload=json.loads(gzip.decompress(plan.read_bytes()));cell,=[c for c in payload['cells'] if (c['model'],c['draft'],c['workload'],c['batch'])==('ouro-1.4b',1,'historical',64)]
assert cell['timed_cases']==9 and payload['mixed64_plan_sha256']=='1f626be4f48d94b9314370924034795a9ae28bc67fdaacad8fab10b7c7e4a7cc'
assert set(cell['arms'])=={'ar','forest','wavefront','loopspec','loopspec_dual','copyloop','loopcache1','loopcache2','loopcache3','loopfill','packloop'}
policy=json.loads(pathlib.Path('/root/gs/cluster-policy.json').read_text());assert not policy.get('temporary_pid') and not policy.get('temporary_work_pid')
assert policy['max_concurrent_gpus']==2 and policy['max_resident_gpus']==1 and policy['active_work_pid']==3010835
assert pathlib.Path('/proc/3010835/cwd').resolve()==pathlib.Path('/root/gs/forest-b1-diversity-8e3e8b8/repo')
gpu=subprocess.check_output(['nvidia-smi','-i','6','--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(', ')
assert gpu[0]=='GPU-8b283d72-0185-bffe-2f96-79fe5a3bbf5d' and int(gpu[1])<=1 and int(gpu[2])==0,gpu
out=repo/'results/frozen64/historical-d1-b64'
command=[py,'-u','-m','scripts.run_forest_mixed64','--assets','/root/gs/LoopSpec_runtime','--cohort','/root/gs/LoopSpec_runtime/data/loopspec_bench/cohort.json','--mixed64-plan',str(repo/'docs/benchmarks/shared_a800_mixed64_20261202/frozen-plan.json.gz'),'--plan',str(plan),'--evidence',str(repo/'docs/benchmarks/shared_a800_mixed64_20261202/evidence/a800-evidence-2026-12-03.tar.gz'),'--model','ouro-1.4b','--draft','1','--workload','historical','--gpu','6','--batch','64','--canonical-free-slots','--output',str(out)]
(root/'launch.json').write_text(json.dumps(dict(code_commit=revision,candidate=selection['ouro-1.4b'],model='ouro-1.4b',draft=1,workload='historical',frozen_plan_sha256=payload['mixed64_plan_sha256'],candidate_plan_sha256=hashlib.sha256(plan.read_bytes()).hexdigest(),planned_panel_groups=64,executed_subset_groups=9,canonical_free_slots=True,selection_note='Existing development .8 gate; historical panel already observed, exploratory confirmation only',jobs=[dict(batch=64,output=str(out),command=command)]),indent=2)+'\n')
(root/'driver.py').write_bytes(pathlib.Path('/root/gs/forest-gated-frozen-driver.py').read_bytes())
(root/'launcher.py').write_bytes(pathlib.Path(__file__).read_bytes())
with (root/'worker.log').open('w') as log:
 process=subprocess.Popen([py,str(root/'driver.py'),str(root)],cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(root/'worker.pid').write_text(str(process.pid)+'\n')
print(json.dumps(dict(root=str(root),pid=process.pid,gpu=6,groups=9,timed_arms=99)),flush=True)
