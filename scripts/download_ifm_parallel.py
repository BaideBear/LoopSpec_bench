"""Resume pinned IFM weights by verified HTTP ranges, only inside the project."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import signal
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from bench.common import read_json,write_json


def stop_owned_downloaders():
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit() or int(proc.name)==os.getpid():continue
        try:
            command=(proc/'cmdline').read_bytes().split(b'\0')
            if not command or b'python' not in command[0]:continue
            output=Path(os.readlink(proc/'fd/1'))
            if output in (ROOT/'local/ifm/suite_download.log',ROOT/'local/ifm/suite_extra_download.log',
                          ROOT/'local/ifm/suite_parallel_download.log'):
                print('Stopping own sequential downloader, preserving partial files:',proc.name,flush=True)
                os.kill(int(proc.name),signal.SIGTERM)
        except (FileNotFoundError,PermissionError,ProcessLookupError):pass
    time.sleep(1)


class ProgressFile:
    def __init__(self,stream,state,path):
        self.stream,self.state,self.path=stream,state,path
    def __getattr__(self,name):return getattr(self.stream,name)
    def write(self,data):
        n=self.stream.write(data)
        self.state['stream_position']=self.stream.tell()
        temporary=self.path.with_suffix('.tmp')
        write_json(temporary,self.state)
        temporary.replace(self.path)
        return n


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=12)
    parser.add_argument('--take-over',action='store_true');args=parser.parse_args()
    os.environ.setdefault('HF_HUB_DOWNLOAD_TIMEOUT','60')
    from huggingface_hub import get_hf_file_metadata,hf_hub_url
    from huggingface_hub.file_download import http_get
    from huggingface_hub._local_folder import write_download_metadata
    from huggingface_hub.utils import build_hf_headers
    from filelock import FileLock
    work=ROOT/'local/ifm/parallel_download';work.mkdir(parents=True,exist_ok=True)
    suite=read_json(ROOT/'configs/speculation_ifm_suite.json')
    if args.take_over:stop_owned_downloaders()
    with FileLock(str(work/'owner.lock'),timeout=0):
        jobs=[]
        for model in suite['models']:
            if not model['files']:continue
            directory=ROOT/model['directory']
            for entry in read_json(directory/'artifact_manifest.json')['files']:
                if entry['path'].endswith('.safetensors'):jobs.append((model,entry))
        def download(job):
            model,entry=job;directory=ROOT/model['directory']
            name=entry['path'];size=entry['size_bytes'];sha=entry['sha256'];final=directory/name
            if final.exists():
                with final.open('rb') as stream:actual=hashlib.file_digest(stream,'sha256').hexdigest()
                assert final.stat().st_size==size and actual==sha
                return
            prefix=work/(model['key']+'_'+name)
            state_path=prefix.with_suffix('.ranges.json');partial=prefix.with_suffix('.part')
            if state_path.exists():
                state=read_json(state_path)
                assert state['sha256']==sha and state['size']==size and partial.exists()
                if 'stream_position' in state:start=min(state['stream_position'],partial.stat().st_size)
                else:
                    start=state['prefix_bytes']
                    for index,(begin,end) in enumerate(state['ranges']):
                        assert begin==start
                        if index not in state['done']:break
                        start=end+1
            else:
                candidates=list((directory/'.cache/huggingface/download').glob('*.'+sha+'.*.incomplete'))
                if candidates:max(candidates,key=lambda p:p.stat().st_size).rename(partial)
                else:partial.touch()
                start=partial.stat().st_size
                state=dict(size=size,sha256=sha,prefix_bytes=start,ranges=[],done=[])
            assert 0<=start<=size
            state['stream_position']=start;write_json(state_path,state)
            print('Resume official HTTP:',model['key'],name,'at GB',round(start/1e9,3),flush=True)
            for attempt in range(6):
                # Refresh a short-lived signed CDN URL on each outer retry.
                url=hf_hub_url(model['repo'],name,revision=model['revision'])+f'?download=true&refresh={int(time.time()//60)}'
                metadata=get_hf_file_metadata(url,timeout=60)
                assert metadata.size==size and metadata.etag==sha and metadata.commit_hash==model['revision']
                try:
                    with partial.open('r+b') as raw:
                        start=min(state['stream_position'],partial.stat().st_size)
                        raw.seek(start)
                        http_get(metadata.location,ProgressFile(raw,state,state_path),resume_size=start,
                                 headers=build_hf_headers(),expected_size=size,displayed_filename=model['key']+'/'+name)
                        raw.flush();os.fsync(raw.fileno())
                    break
                except Exception as error:
                    if attempt==5:raise
                    print('Refresh and resume:',model['key'],name,type(error).__name__,flush=True)
                    time.sleep(2)
            with partial.open('rb') as stream:actual=hashlib.file_digest(stream,'sha256').hexdigest()
            assert actual==sha,f'SHA256 mismatch: {model["key"]} {name}'
            os.replace(partial,final)
            write_download_metadata(directory,name,model['revision'],sha)
            print('SHA256 verified:',model['key'],name,flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:list(pool.map(download,jobs))
        print('All pinned model shards verified.',flush=True)


if __name__=='__main__':main()
