"""Gate each deeper-draft model on a native-output pilot, then run datasets."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from bench.common import read_json


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--gpus',default='0,1,2,3,4,5,6,7');args=parser.parse_args()
    config=read_json(ROOT/'configs/deeper_draft.json')
    logs=ROOT/'local/deeper_draft';logs.mkdir(parents=True,exist_ok=True)
    free=args.gpus.split(',');queue=[(m,'pilot') for m in config['models']];running=[];failures=[];finished=[];last=0
    while queue or running:
        for task in running[:]:
            code=task['process'].poll()
            if code is None:continue
            task['stream'].close();running.remove(task);free.append(task['gpu'])
            model,kind=task['model'],task['kind'];print('Finished',model,kind,'exit',code,flush=True)
            if code:failures.append((model,kind,code));continue
            finished.append((model,kind))
            if kind=='pilot':
                root=ROOT/'results/deeper_draft_20261127/pilot'/model/'gsm8k/gsm8k_0'
                rows=[read_json(p) for p in root.glob('d*.json')]
                if len(rows)!=5 or not all(r['ar_spec_exact'] for r in rows):
                    failures.append((model,'pilot_output_mismatch',0));continue
                for dataset in config['datasets']:queue.append((model,dataset))
        while free and queue:
            model,kind=queue.pop(0);gpu=free.pop(0)
            environment='loopspec' if model.startswith('ifm-') else 'wfd'
            command=[str(ROOT/f'.venvs/{environment}/bin/python'),str(ROOT/'scripts/test_deeper_draft.py'),'--model',model]
            if kind=='pilot':command+=['--dataset','gsm8k','--samples','1','--tokens','8','--tag','pilot']
            else:command+=['--dataset',kind]
            env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=gpu
            stream=(logs/f'{model}.{kind}.log').open('w')
            process=subprocess.Popen(command,env=env,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
            running.append(dict(model=model,kind=kind,gpu=gpu,process=process,stream=stream))
            print('Started',model,kind,'GPU',gpu,flush=True)
        if time.monotonic()-last>60:
            print('Progress',dict(completed=len(finished),running=[(r['model'],r['kind']) for r in running],queued=len(queue),failures=failures),flush=True)
            last=time.monotonic()
        time.sleep(2)
    if failures:raise RuntimeError(failures)
    assert len(finished)==4*len(config['models'])
    subprocess.run([str(ROOT/'.venvs/tools/bin/python'),str(ROOT/'scripts/summarize_deeper_draft.py')],cwd=ROOT,check=True)


if __name__=='__main__':main()
