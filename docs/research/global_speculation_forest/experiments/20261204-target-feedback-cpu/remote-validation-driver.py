import pathlib,subprocess,os,json,hashlib,tarfile,urllib.request,traceback,datetime
root=pathlib.Path(__file__).parent;repo=root/'repo';py='/root/gs/LoopSpec_runtime/.venvs/loopspec/bin/python'
env=dict(os.environ,PYTHONPATH=str(repo/'tests')+':'+str(repo),CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
study=repo/'docs/research/global_speculation_forest/experiments/20261204-target-feedback-cpu'
status=dict(stage='cpu_tests',pid=os.getpid(),gpu_measurements=0,code_commit=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip())
def save():(root/'status.json').write_text(json.dumps(status,indent=2)+'\n')
save()
try:
 with (root/'cpu-validation.log').open('w') as f:
  subprocess.run([py,'-m','unittest','test_recurrent_target_feedback','test_huginn_panel_compat','test_recurrent_unary','test_huginn_middle_band','-q'],cwd=repo,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
 text=(root/'cpu-validation.log').read_text();assert 'Ran 16 tests' in text and 'skipped=' not in text
 status.update(stage='synthetic_causal_work');save()
 with (root/'probe.log').open('w') as f:
  subprocess.run([py,str(study/'probe.py')],cwd=repo,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
 result=json.loads(__import__('gzip').decompress((study/'work-probe.json.gz').read_bytes()))
 assert len(result['rows'])==30 and result['timed_arms']==result['real_gpu_measurements']==0
 (root/'work-probe.json.gz').write_bytes((study/'work-probe.json.gz').read_bytes())
 status.update(stage='complete',cpu_tests=16,synthetic_configurations=30,timed_arms=0,completed=datetime.datetime.now().astimezone().isoformat());save()
except BaseException:
 status.update(stage='failed',exception=traceback.format_exc());save();(root/'failure.txt').write_text(status['exception'])
finally:
 archive=root/'evidence.tar.gz'
 with tarfile.open(archive,'w:gz') as tar:
  for name in ('driver.py','status.json','cpu-validation.log','probe.log','work-probe.json.gz','failure.txt'):
   if (root/name).is_file():tar.add(root/name,arcname=name)
 raw=archive.read_bytes();sha=hashlib.sha256(raw).hexdigest()
 url='http://10.0.255.254:4918/Storage(default)/MyData/LoopSpec_bench_20261203/backups/'+root.name+'-evidence.tar.gz'
 op=urllib.request.build_opener(urllib.request.ProxyHandler({}))
 with op.open(urllib.request.Request(url,data=raw,method='PUT'),timeout=45):pass
 with op.open(url,timeout=45) as response:back=hashlib.sha256(response.read()).hexdigest()
 assert sha==back
 (root/'backup.json').write_text(json.dumps(dict(url=url,bytes=len(raw),sha256=sha,readback_sha256=back,readback_verified=True),indent=2)+'\n')
