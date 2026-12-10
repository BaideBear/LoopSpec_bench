"""Run ready pinned artifacts on free assigned GPUs, then audit all results."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from bench.common import read_json


def ready(model):
    root=ROOT/model['directory'];manifest=root/'artifact_manifest.json'
    if not manifest.exists():return False
    return all((root/f['path']).is_file() and (root/f['path']).stat().st_size==f['size_bytes']
               for f in read_json(manifest)['files'])


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--gpus',default='0,1,2,3,4,5,6,7');args=parser.parse_args()
    suite=read_json(ROOT/'configs/speculation_ifm_suite.json')
    logs=ROOT/'local/ifm_suite';logs.mkdir(parents=True,exist_ok=True)
    free=args.gpus.split(',');running=[];queue=[];finished=[];states={m['key']:'waiting' for m in suite['models']}
    failures=[];python=str(ROOT/'.venvs/loopspec/bin/python');last_log=0
    while any(v=='waiting' for v in states.values()) or queue or running:
        for task in running[:]:
            code=task['process'].poll()
            if code is None:continue
            task['stream'].close();running.remove(task);free.append(task['gpu'])
            model=task['model'];kind=task['kind']
            print('Finished',model,kind,'exit',code,flush=True)
            finished.append((model,kind,code))
            if code:
                failures.append((model,kind,code))
                if kind=='pilot':states[model]='failed'
                continue
            if kind=='pilot':
                root=ROOT/'results/ifm_moe_suite_20261127'/model/'pilot/gsm8k/gsm8k_0'
                outputs=[read_json(p) for p in root.glob('d*.json')]
                assert len(outputs)==3 and all(r['ar_spec_exact'] for r in outputs)
                states[model]='running'
                for dataset in suite['datasets']:queue.append((model,dataset))
                queue.append((model,'precision'))
        for model in suite['models']:
            if states[model['key']]=='waiting' and ready(model):
                states[model['key']]='queued'
                queue.insert(0,(model['key'],'pilot'))
        while free and queue:
            model,kind=queue.pop(0);gpu=free.pop(0)
            if kind=='precision':
                cmd=[python,str(ROOT/'scripts/validate_ifm_precision.py'),'--suite','--model',model,'--full-prompts']
            else:
                cmd=[python,str(ROOT/'scripts/test_ifm_loopspec.py'),'--suite','--model',model]
                if kind=='pilot':cmd+=['--dataset','gsm8k','--samples','1','--tokens','8','--tag','pilot']
                else:cmd+=['--dataset',kind]
            env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=gpu
            stream=(logs/f'{model}.{kind}.log').open('w')
            process=subprocess.Popen(cmd,env=env,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
            running.append(dict(model=model,kind=kind,gpu=gpu,stream=stream,process=process))
            print('Started',model,kind,'GPU',gpu,flush=True)
        if time.monotonic()-last_log>60:
            print('Progress',dict(finished=len(finished),running=[(r['model'],r['kind'],r['gpu']) for r in running],
                queued=queue,waiting=[k for k,v in states.items() if v=='waiting']),flush=True)
            last_log=time.monotonic()
        time.sleep(2)
    if failures:raise RuntimeError(f'IFM suite failures: {failures}')
    assert len(finished)==5*len(suite['models'])
    subprocess.run([str(ROOT/'.venvs/tools/bin/python'),str(ROOT/'scripts/summarize_ifm_suite.py')],cwd=ROOT,check=True)
    print('All model tests and report complete.',flush=True)


if __name__=='__main__':main()
