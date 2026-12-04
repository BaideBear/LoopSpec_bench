"""Make a new evidence archive with exactly referenced recovered input bytes.

The source archive is untouched; its original manifest is embedded verbatim.
This never runs a model, invents costs or replaces an existing dependency.
"""
import argparse
from copy import deepcopy
from hashlib import sha256
import io
import json
from pathlib import Path, PurePosixPath
import tarfile

from bench.common import decode_json_bytes, project_path, write_json


def close_archive(archive,recovered,output):
    archive,output=Path(archive),Path(output)
    if output.exists() or output.resolve()==archive.resolve():
        raise ValueError('Choose a new evidence archive; never overwrite original evidence')
    with tarfile.open(archive) as source:
        original=source.extractfile('manifest.json').read();manifest=json.loads(original)
        members=source.getmembers()
        if len({m.name for m in members})!=len(members):raise ValueError('Duplicate original archive members')
        by_path={item['path']:item for item in manifest['files']}
        if len(by_path)!=len(manifest['files']):raise ValueError('Duplicate original manifest paths')
        referenced=set()
        for name,item in by_path.items():
            if name.endswith('single-pass.json.gz'):
                raw=source.extractfile(name).read()
                if len(raw)!=item['bytes'] or sha256(raw).hexdigest()!=item['sha256']:
                    raise ValueError('Original timing receipt differs from its manifest')
                spec=decode_json_bytes(name,raw)['setup']['packloop_adaptive']
                referenced.update(spec[k] for k in ('calibration_sha256','width_sweep_sha256'))
        present={item['sha256'] for item in manifest['files']}
        additions=[];raw_inputs={}
        for path in map(Path,recovered):
            raw=path.read_bytes();checksum=sha256(raw).hexdigest()
            if checksum not in referenced or checksum in present or checksum in raw_inputs:
                raise ValueError('Recovered bytes must match one missing original timing reference exactly')
            suffix='.json.gz' if raw.startswith(bytes((31,139))) else '.json'
            name='recovered-inputs/'+checksum+suffix
            if name in by_path:raise ValueError('Recovery path collides with original evidence')
            raw_inputs[checksum]=(name,raw)
            additions.append(dict(path=name,source=str(path),bytes=len(raw),sha256=checksum,
                                  roles=['frozen-or-tuning-input'],recovery='exact_original_reference_bytes'))
        if not additions:raise ValueError('Require at least one missing exact dependency')
        original_path='provenance/original-manifest.json'
        if original_path in by_path:raise ValueError('Provenance path already exists')
        updated=deepcopy(manifest)
        updated['files'].extend(additions)
        updated['files'].append(dict(path=original_path,source='Original archive manifest.json',bytes=len(original),
            sha256=sha256(original).hexdigest(),roles=['source-manifest']))
        closure=dict(kind='forest-exact-input-closure-v1',original_archive_sha256=sha256(archive.read_bytes()).hexdigest(),
            original_manifest_sha256=sha256(original).hexdigest(),added_dependencies=additions,
            scope='Exact bytes already named by original receipts; no timing or calibration changes')
        updated['recovered_input_closure']=closure
        output.parent.mkdir(parents=True,exist_ok=True)
        temporary=output.with_name(output.name+'.partial')
        if temporary.exists():raise ValueError('Preserve previous partial closure')
        def add(target,name,raw):
            info=tarfile.TarInfo(name);info.size=len(raw);info.mode=0o644;target.addfile(info,io.BytesIO(raw))
        try:
            with tarfile.open(temporary,'w:gz') as target:
                for member in source.getmembers():
                    if member.name=='manifest.json':continue
                    name=PurePosixPath(member.name)
                    if not member.isfile() or name.is_absolute() or '..' in name.parts or member.name not in by_path:
                        raise ValueError('Original archive contains unmanifested or unsafe entries')
                    raw=source.extractfile(member).read();item=by_path[member.name]
                    if len(raw)!=item['bytes'] or sha256(raw).hexdigest()!=item['sha256']:
                        raise ValueError('Original evidence differs from its manifest')
                    add(target,member.name,raw)
                if {m.name for m in source.getmembers() if m.name!='manifest.json'}!=set(by_path):
                    raise ValueError('Original manifest contains missing entries')
                for name,raw in raw_inputs.values():add(target,name,raw)
                add(target,original_path,original)
                add(target,'manifest.json',(json.dumps(updated,indent=2)+'\n').encode())
            temporary.rename(output)
        except BaseException:
            # Keep partial evidence if an IO error or corrupt input occurs.
            raise
    return dict(closure,output_sha256=sha256(output.read_bytes()).hexdigest(),output_bytes=output.stat().st_size)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--recovered',type=Path,nargs='+',required=True)
    p.add_argument('--output',type=project_path,required=True)
    p.add_argument('--receipt',type=project_path,required=True)
    args=p.parse_args()
    if args.receipt.exists():p.error('Choose a new closure receipt; preserve existing evidence')
    result=close_archive(args.archive,args.recovered,args.output)
    write_json(args.receipt,result);print(json.dumps(result))


if __name__=='__main__':main()
