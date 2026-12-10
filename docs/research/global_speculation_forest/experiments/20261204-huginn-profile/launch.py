import json,pathlib,subprocess,os,time,hashlib,tarfile,urllib.request
base=pathlib.Path('/root/gs/forest-profile-huginn-8d9b657')
repo=pathlib.Path('/root/gs/forest-conditional-8d9b657/repo');runtime=pathlib.Path('/root/gs/LoopSpec_runtime')
python=runtime/'.venvs/loopspec/bin/python'
env=os.environ|dict(PATH=str(runtime/'.venvs/loopspec/bin')+':'+os.environ['PATH'],LD_LIBRARY_PATH='/usr/local/cuda-13.0/compat',XDG_CACHE_HOME=str(runtime/'cache'),PYTHONPATH=str(repo),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',DISPLAY='')
out=repo/'results/profile-huginn-20261204'
state=dict(role='diagnostic_only_not_timing',source='8d9b657',temporary_gpu=6,resident_gpu=7,terminal=[])
def save(): (base/'status.json').write_text(json.dumps(state,indent=2)+'\n')
save()
for arm in ['wavefront','feedback4r816raw','conditional4r81608']:
 folder=out/arm;folder.mkdir(parents=True)
 command=[str(python),'-u','-m','scripts.profile_forest','--profile-arm',arm,'--capture-start','32','--capture-steps','128','--output',str(folder/'profile.json.gz'),'--gpu','6','--assets',str(runtime),'--cohort',str(runtime/'data/loopspec_bench/cohort.json'),'--inputs',str(repo/'docs/research/global_speculation_forest/validation-prompts-v1.json'),'--huginn-backend-root',str(runtime/'local/huginn_backends/loopspec'),'--model','huginn-3.5b','--draft','8','--batch','64','--tokens','128']
 state.update(stage='profile/'+arm,command=command);save()
 with (folder/'profile.log').open('wb') as log:rc=subprocess.run(command,cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
 stats_rc=None
 if rc==0:
  with (folder/'stats.log').open('wb') as log:
   stats_rc=subprocess.run(['nsys','stats','--report','nvtx_sum,cuda_gpu_kern_sum,cuda_api_sum','--format','csv','--output',str(folder/'stats'),str(folder/(arm+'.nsys-rep'))],env=env,stdout=log,stderr=subprocess.STDOUT).returncode
 state['terminal'].append(dict(arm=arm,exit_code=rc,stats_exit_code=stats_rc));save()
 if rc!=0:state['stage']='failed';save();break
else:state['stage']='complete';save()
# Preserve completed raw diagnostic evidence directly on new-cluster WebDAV.
archive=pathlib.Path('/dev/shm/huginn-profile-20261204.tar.gz')
with tarfile.open(archive,'w:gz') as t:
 for p in sorted(out.rglob('*')):
  if p.is_file() and p.suffix!='.sqlite':t.add(p,arcname=str(p.relative_to(out.parent)))
 t.add(base/'status.json',arcname='profile-huginn-status.json')
data=archive.read_bytes();h=hashlib.sha256(data).hexdigest();opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
url='http://10.0.255.254:4918/Storage(default)/MyData/LoopSpec_bench_20261203/backups/'+archive.name
with opener.open(urllib.request.Request(url,data=data,method='PUT'),timeout=120) as r:assert r.status in (200,201,204)
with opener.open(url,timeout=120) as r:assert hashlib.sha256(r.read()).hexdigest()==h
(base/'backup.json').write_text(json.dumps(dict(name=archive.name,bytes=len(data),sha256=h,server_readback_verified=True),indent=2)+'\n')
archive.unlink()
