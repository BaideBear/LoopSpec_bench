import json,os,pathlib,subprocess,sys,time
root=pathlib.Path('/root/gs/forest-ouro-profile-21bfc91');repo=pathlib.Path('/root/gs/forest-lowdepth-21bfc91.retry1/repo')
state=dict(role='diagnostic_trace_not_timing',pid=os.getpid(),gpu=6,stage='starting',completed=[])
def save(): (root/'status.json').write_text(json.dumps(state,indent=2)+'\n')
save()
for arm in ('loopcache1','load_joint16_ouro'):
 out=repo/'results/ouro-profile-20261204'/arm;out.mkdir(parents=True)
 command=[sys.executable,'-u','-m','scripts.profile_forest','--profile-arm',arm,'--capture-start','32','--capture-steps','128','--output',str(out/'profile.json.gz'),'--gpu','6','--assets','/root/gs/LoopSpec_runtime','--cohort','/root/gs/LoopSpec_runtime/data/loopspec_bench/cohort.json','--inputs',str(repo/'docs/research/global_speculation_forest/validation-prompts-v1.json'),'--model','ouro-1.4b','--draft','1','--batch','64','--tokens','128']
 state.update(stage=arm,command=command);save()
 with (out/'profile.log').open('w') as log:r=subprocess.run(command,cwd=repo,stdout=log,stderr=subprocess.STDOUT)
 if r.returncode:state.update(stage='failed',returncode=r.returncode);save();sys.exit(r.returncode)
 with (out/'stats.log').open('w') as log:
  r=subprocess.run(['nsys','stats','--report','cuda_gpu_kern_sum,cuda_api_sum,nvtx_sum','--format','csv','--output',str(out/'stats'),str(out/(arm+'.nsys-rep'))],stdout=log,stderr=subprocess.STDOUT)
 if r.returncode:state.update(stage='stats_failed',returncode=r.returncode);save();sys.exit(r.returncode)
 state['completed'].append(arm);save()
state.update(stage='complete');save()
