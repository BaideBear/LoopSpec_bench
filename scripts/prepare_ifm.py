"""Pin/download the IFM artifact without writing outside this project."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from bench.common import read_json,write_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--metadata-only',action='store_true');args=p.parse_args()
    from huggingface_hub import HfApi,snapshot_download
    repo='IFM/LoopedLM-P1-moe-huginn-500b'
    spec=read_json(ROOT/'configs/speculation_ifm_moe.json')
    source=ROOT/'local/ifm/model_source.json'
    if source.exists():
        metadata=read_json(source)
        assert metadata['repo_id']==repo and metadata['revision']==spec['model_revision']
    else:
        info=HfApi().model_info(repo,revision=spec['model_revision'],files_metadata=True,timeout=30)
        metadata=dict(repo_id=repo,revision=info.sha,files=[dict(name=f.rfilename,size=f.size) for f in info.siblings])
        write_json(source,metadata)
    if not args.metadata_only:
        snapshot_download(repo,revision=metadata['revision'],local_dir=ROOT/'models/IFM-MoE-Huginn-500B',max_workers=4)
        native=ROOT/'local/ifm/xllm-loop'
        if not native.exists():
            subprocess.run(['git','clone','https://github.com/ifm-ai/xllm-loop.git',str(native)],check=True)
            subprocess.run(['git','-C',str(native),'checkout','--detach',spec['ifm_source_commit']],check=True)
        revision=subprocess.check_output(['git','-C',str(native),'rev-parse','HEAD'],text=True).strip()
        assert revision==spec['ifm_source_commit'],f'Unexpected IFM source revision: {revision}'
    compiler=ROOT/'local/ifm/cuda130/nvidia/cu13'
    if (compiler/'lib').exists():
        for path,target in ((compiler/'lib64','lib'),(compiler/'lib/libcudart.so','libcudart.so.13')):
            if not path.exists():path.symlink_to(target)
        # Add library headers without importing the environment's mismatched
        # compiler CRT. Every link points to a file inside this project.
        include=ROOT/'.venvs/loopspec/lib/python3.11/site-packages/nvidia/cu13/include'
        for path in include.iterdir():
            target=compiler/'include'/path.name
            if path.is_file() and not target.exists():target.symlink_to(path.resolve())
    print(json.dumps(metadata,indent=2))


if __name__=='__main__':main()
