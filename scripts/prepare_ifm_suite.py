"""Pin and download three additional trained looped-MoE architectures locally."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from bench.common import read_json,write_json

CATALOG={
    'ouro':('IFM/LoopedLM-P1-moe-ouro-500b',8_780_889_600),
    'middle':('IFM/LoopedLM-P1-moe-middle-500b',8_780_889_600),
    'middle_injection':('IFM/LoopedLM-P1-moe-middle-input-injection-500b',8_783_251_968),
}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--download',action='store_true');args=parser.parse_args()
    from huggingface_hub import HfApi,snapshot_download
    destination=ROOT/'configs/speculation_ifm_suite.json'
    if destination.exists():
        suite=read_json(destination)
    else:
        models=[]
        for key,(repo,parameters) in CATALOG.items():
            info=HfApi().model_info(repo,files_metadata=True,timeout=60)
            directory=ROOT/'models'/('IFM-'+key+'-500B')
            snapshot_download(repo,revision=info.sha,local_dir=directory,ignore_patterns=['*.safetensors'],max_workers=2)
            cfg=read_json(directory/'config.json')['model']
            model=dict(key=key,repo=repo,revision=info.sha,directory=str(directory.relative_to(ROOT)),
                parameters=parameters,architecture=cfg['arch'],loops=cfg['loop_times'],
                config=cfg,files=[dict(name=f.rfilename,size=f.size) for f in info.siblings])
            models.append(model)
            print(key,info.sha,'loops',cfg['loop_times'],'bytes',sum(f.size or 0 for f in info.siblings),flush=True)
        old=read_json(ROOT/'configs/speculation_ifm_moe.json')
        models.append(dict(key='huginn',repo=old['model_repo'],revision=old['model_revision'],
            directory=old['model_directory'],parameters=8_783_251_968,architecture='huginn',loops=8,
            config=read_json(ROOT/old['model_directory']/'config.json')['model'],files=[]))
        suite=dict(ifm_commit=old['ifm_source_commit'],models=models,datasets=['gsm8k','math500','humaneval'],
            samples_per_dataset=5,output_tokens=128,mode='greedy',dtype='bfloat16',batch_size=1,
            draft_fractions=[0.25,0.5],ignore_eos=True,performance_claim=False)
        write_json(destination,suite)
    if args.download:
        missing=sum(f['size'] or 0 for m in suite['models'] for f in m['files']
            if not (ROOT/m['directory']/f['name']).exists())
        assert shutil.disk_usage(ROOT).free>missing+8*1024**3,'Insufficient project disk space for pinned model files'
        def download(model):
            if not model['files']:return
            print('Downloading',model['repo'],flush=True)
            snapshot_download(model['repo'],revision=model['revision'],local_dir=ROOT/model['directory'],max_workers=2)
            print('Completed',model['key'],flush=True)
        with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(download,suite['models']))
    print(json.dumps(dict(models=[dict(key=m['key'],revision=m['revision'],loops=m['loops']) for m in suite['models']]),indent=2))


if __name__=='__main__':main()
