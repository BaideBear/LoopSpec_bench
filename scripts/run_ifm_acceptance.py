"""Wait for the pinned artifact, validate a pilot, then run three datasets."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]


def main():
    model=ROOT/'models/IFM-MoE-Huginn-500B'
    expected=json.loads((model/'artifact_manifest.json').read_text())['files']
    logged=0
    while not all((model/r['path']).is_file() and (model/r['path']).stat().st_size==r['size_bytes'] for r in expected):
        if time.monotonic()-logged>60:
            print('Waiting for complete IFM artifact; full SHA verification runs in the native loader.',flush=True)
            logged=time.monotonic()
        time.sleep(5)
    command=[str(ROOT/'.venvs/loopspec/bin/python'),str(ROOT/'scripts/test_ifm_loopspec.py')]
    env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']='0'
    with (ROOT/'local/ifm/pilot.log').open('w') as stream:
        subprocess.run(command+['--dataset','gsm8k','--samples','1','--tokens','8','--tag','pilot'],
            env=env,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True)
    files=list((ROOT/'results/ifm_moe_loopspec_20261127/pilot/gsm8k/gsm8k_0').glob('d*.json'))
    assert len(files)==4
    assert all(json.loads(p.read_text())['ar_spec_exact'] for p in files)
    print('Pilot passed: actual pretrained weights, four settings, exact AR/spec outputs.',flush=True)
    processes=[]
    for gpu,dataset in enumerate(('gsm8k','math500','humaneval')):
        env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=str(gpu)
        stream=(ROOT/'local/ifm'/f'full_{dataset}.log').open('w')
        process=subprocess.Popen(command+['--dataset',dataset],env=env,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        processes.append((dataset,process,stream))
    failures=[]
    for dataset,process,stream in processes:
        code=process.wait();stream.close()
        print(dataset,'exit',code,flush=True)
        if code:failures.append((dataset,code))
    if failures:raise RuntimeError(f'IFM experiments failed: {failures}')
    if not (ROOT/'results/ifm_moe_loopspec_20261127/fp32_no_tf32_full_prompt_control.json').exists():
        env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']='0'
        with (ROOT/'local/ifm/fp32_full_prompt_validation.log').open('w') as stream:
            subprocess.run([str(ROOT/'.venvs/loopspec/bin/python'),str(ROOT/'scripts/validate_ifm_precision.py'),
                '--full-prompts'],env=env,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True)
    subprocess.run([str(ROOT/'.venvs/tools/bin/python'),str(ROOT/'scripts/summarize_ifm_loopspec.py')],cwd=ROOT,check=True)


if __name__=='__main__':main()
