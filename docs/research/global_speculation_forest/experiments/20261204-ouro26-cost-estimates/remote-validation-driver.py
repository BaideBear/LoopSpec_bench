import pathlib,subprocess,os,json,hashlib,tarfile,urllib.request,traceback,datetime
root=pathlib.Path(__file__).parent;repo=root/'repo'
env=dict(os.environ,PYTHONPATH=str(repo/'tests')+':'+str(repo),CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
py='/root/gs/LoopSpec_runtime/.venvs/loopspec/bin/python'
study=repo/'docs/research/global_speculation_forest/experiments/20261204-ouro26-cost-estimates'
status=dict(stage='cpu_tests',pid=os.getpid(),code_commit=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip(),gpu_measurements=0)
def save(): (root/'status.json').write_text(json.dumps(status,indent=2)+'\n')
save()
try:
 tests=['test_forest_cost_extrapolation','test_forest_cost_independent_borrow','test_forest_costs','test_forest_cost_closure','test_forest_mixed_execution','test_plan_forest_mixed64','test_huginn_panel_compat','test_forest_evaluation','test_recurrent_sglang_compact_kv.CompactLayoutTests','test_huginn_middle_band','test_huginn_single_band','test_recurrent_sglang_huginn.HuginnTimelineTests.test_huginn_depth_four_dual_draft_rolls_back_coda_with_real_batch_geometry']
 with (root/'cpu-validation.log').open('w') as f:
  subprocess.run([py,'-m','unittest',*tests,'-q'],cwd=repo,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
 assert 'Ran 44 tests' in (root/'cpu-validation.log').read_text() and 'skipped=' not in (root/'cpu-validation.log').read_text()
 status.update(stage='runtime_input_selection');save()
 with (root/'qualification.log').open('w') as f:
  subprocess.run([py,str(study/'qualify.py'),'--runtime-assets','/root/gs/LoopSpec_runtime','--candidate-plan','/root/gs/huginn-middle12-d4-independent64-a8bccbf/repo/results/candidate-plan.json.gz'],cwd=repo,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
 packet=json.loads((study/'qualification.json').read_text())
 assert packet['runtime_selection_verified'] and len(packet['cells'])==6 and packet['new_gpu_measurements']==0
 (root/'runtime-qualification.json').write_text(json.dumps(packet,indent=2)+'\n')
 status.update(stage='complete',cpu_tests=44,runtime_cells=6,lookup_checks=sum(r['cpu_lookup_checks'] for r in packet['cells']),completed=datetime.datetime.now().astimezone().isoformat());save()
except BaseException:
 status.update(stage='failed',exception=traceback.format_exc());save();(root/'failure.txt').write_text(status['exception'])
finally:
 archive=root/'qualification-evidence.tar.gz'
 with tarfile.open(archive,'w:gz') as tar:
  for name in ('driver.py','status.json','cpu-validation.log','qualification.log','runtime-qualification.json','failure.txt'):
   if (root/name).is_file():tar.add(root/name,arcname=name)
 raw=archive.read_bytes();sha=hashlib.sha256(raw).hexdigest()
 url='http://10.0.255.254:4918/Storage(default)/MyData/LoopSpec_bench_20261203/backups/'+root.name+'-evidence.tar.gz'
 op=urllib.request.build_opener(urllib.request.ProxyHandler({}))
 with op.open(urllib.request.Request(url,data=raw,method='PUT'),timeout=45):pass
 with op.open(url,timeout=45) as response:back=hashlib.sha256(response.read()).hexdigest()
 assert sha==back
 (root/'backup.json').write_text(json.dumps(dict(url=url,bytes=len(raw),sha256=sha,readback_sha256=back,readback_verified=True),indent=2)+'\n')
