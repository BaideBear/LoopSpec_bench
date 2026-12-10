"""Predeclare four middle tiers; no calibration or extra GPU while waiting."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def main(revision):
    root=Path('/root/gs/forest-ouro-middle-controls-'+revision[:7]);root.mkdir()
    repo=root/'repo'
    subprocess.run(['git','clone','--shared','--no-checkout','/root/gs/forest-steady-0b4ad20.retry1/repo',str(repo)],check=True)
    subprocess.run(['git','-C',str(repo),'fetch','/root/gs/forest-ouro-middle-main.bundle','HEAD'],check=True)
    subprocess.run(['git','-C',str(repo),'checkout','--detach',revision],check=True)
    assert subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()==revision
    for name in ('loopspec','copyloop'):
        p=repo/'third_party'/name;p.rmdir();p.symlink_to(Path('/root/gs/LoopSpec_runtime/third_party')/name)
    py='/root/gs/LoopSpec_runtime/.venvs/loopspec/bin/python'
    env=dict(os.environ,PATH=str(Path(py).parent)+':/usr/local/cuda/bin:'+os.environ['PATH'],
        LD_LIBRARY_PATH='/usr/local/cuda-13.0/compat',XDG_CACHE_HOME='/root/gs/LoopSpec_runtime/cache',
        HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONPATH=str(repo/'tests')+':'+str(repo))
    tests=['test_ouro_mid_controls','test_recurrent_unary','test_recurrent_forest_unit_scores',
        'test_recurrent_forest_ouro_load','test_recurrent_packloop.PackLoopTests','test_audit_forest_probe']
    with (root/'cpu-validation.log').open('w') as log:
        subprocess.run([py,'-m','unittest',*tests,'-q'],cwd=repo,env=dict(env,CUDA_VISIBLE_DEVICES=''),
                       stdout=log,stderr=subprocess.STDOUT,check=True)
    cpu=(root/'cpu-validation.log').read_text();assert 'Ran 31 tests' in cpu and 'skipped=' not in cpu
    selection={'ouro-1.4b':'load_joint16_ouro','ouro-2.6b':'load_joint16_ouro',
               'huginn-3.5b':'load_single16_middle12_copy8_quiet_metadata'}
    (root/'candidate-selection.json').write_text(json.dumps(selection,indent=2)+'\n')
    frozen=repo/'docs/benchmarks/shared_a800_mixed64_20261202/frozen-plan.json.gz'
    plan=repo/'results/candidate-plan.json.gz'
    subprocess.run([py,'-m','scripts.plan_forest_mixed64','--assets','/root/gs/LoopSpec_runtime',
        '--cohort','/root/gs/LoopSpec_runtime/data/loopspec_bench/cohort.json','--mixed64-plan',str(frozen),
        '--candidates',str(root/'candidate-selection.json'),'--output',str(plan)],cwd=repo,env=env,check=True)
    jobs=[];preflights=[]
    evidence=repo/'docs/benchmarks/shared_a800_mixed64_20261202/evidence/a800-evidence-2026-12-03.tar.gz'
    for batch in (32,16,8,4):
        out=repo/f'results/controls/b{batch}'
        command=[py,'-u','-m','scripts.run_ouro_mid_controls','--assets','/root/gs/LoopSpec_runtime',
            '--cohort','/root/gs/LoopSpec_runtime/data/loopspec_bench/cohort.json','--mixed64-plan',str(frozen),
            '--plan',str(plan),'--evidence',str(evidence),'--model','ouro-1.4b','--batch',str(batch),
            '--gpu','6','--output',str(out)]
        subprocess.run(command+['--input-only'],cwd=repo,env=dict(env,CUDA_VISIBLE_DEVICES=''),check=True)
        preflight=out.with_name(out.name+'.input.json')
        record=json.loads(preflight.read_text());assert record['timed_arms']==13 and record['formal_groups']==0
        preflights.append(record)
        jobs.append(dict(batch=batch,output=str(out),command=command,preflight=str(preflight),
                         preflight_sha256=hashlib.sha256(preflight.read_bytes()).hexdigest()))
    launch=dict(code_commit=revision,gpu=6,gpu_uuid='GPU-8b283d72-0185-bffe-2f96-79fe5a3bbf5d',
        model='ouro-1.4b',draft=1,workload='historical',formal_groups=0,development_groups=4,timed_arms=52,
        slot=0,batch_order=[32,16,8,4],cpu_checks=31,
        original_frozen_sha256=hashlib.sha256(frozen.read_bytes()).hexdigest(),
        candidate_plan_sha256=hashlib.sha256(plan.read_bytes()).hexdigest(),
        wait_for=dict(pid=3316960,root='/root/gs/huginn-middle12-independent64-42cadee',
            command_marker='/root/gs/huginn-middle12-independent64-42cadee/driver.py'),jobs=jobs,
        backup_prefix='http://10.0.255.254:4918/Storage(default)/MyData/LoopSpec_bench_20261203/backups/')
    (root/'launch.json').write_text(json.dumps(launch,indent=2)+'\n')
    (root/'preflight.json').write_text(json.dumps(preflights,indent=2)+'\n')
    directory=repo/'docs/research/global_speculation_forest/experiments/20261204-ouro-middle-controls'
    shutil.copyfile(directory/'driver.py',root/'driver.py');shutil.copyfile(__file__,root/'launcher.py')
    policy=json.loads(Path('/root/gs/cluster-policy.json').read_text())
    assert policy['max_concurrent_gpus']==2 and policy['max_resident_gpus']==1
    cmd=Path('/proc/3316960/cmdline')
    if cmd.exists(): assert launch['wait_for']['command_marker'].encode() in cmd.read_bytes()
    else: assert json.loads((Path(launch['wait_for']['root'])/'status.json').read_text())['stage'] in ('complete','complete_with_failures','failed')
    with (root/'worker.log').open('w') as log:
        worker=subprocess.Popen([py,str(root/'driver.py'),str(root)],cwd=repo,env=env,
            stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    (root/'worker.pid').write_text(str(worker.pid)+'\n')
    print(json.dumps(dict(root=str(root),pid=worker.pid,waits_for=3316960,starts_without_gpu=True,
                         formal_groups=0,development_groups=4,timed_arms=52)),flush=True)


if __name__=='__main__': main(sys.argv[1])
