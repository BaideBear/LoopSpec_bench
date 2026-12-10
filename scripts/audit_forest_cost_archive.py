"""Check availability of existing PackLoop inputs before a new evaluation.

This validates dependency bytes, not the already archived speed measurements.
It never manufactures a replacement table or launches calibration.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import tarfile

from bench.common import decode_json_bytes, project_path, write_json


def audit(archive, recovered=()):
    receipts=[]; available={}
    with tarfile.open(archive) as tar:
        manifest=json.load(tar.extractfile('manifest.json'))
        for item in manifest['files']:
            if ('frozen-or-tuning-input' not in item['roles']
                    and not item['path'].endswith('single-pass.json.gz')):
                continue
            stream=tar.extractfile(item['path'])
            if stream is None:raise ValueError('Missing evidence member')
            raw=stream.read();checksum=sha256(raw).hexdigest()
            if len(raw)!=item['bytes'] or checksum!=item['sha256']:
                raise ValueError('Archived dependency or receipt differs from its manifest')
            available[checksum]=dict(archive_member=item['path'],bytes=len(raw))
            if item['path'].endswith('single-pass.json.gz'):
                receipts.append(decode_json_bytes(item['path'],raw))
    for path in recovered:
        raw=path.read_bytes();checksum=sha256(raw).hexdigest()
        available[checksum]=dict(recovered_file=path.name,bytes=len(raw))
    cells=[];missing={};dependencies={}
    for receipt in receipts:
        s=receipt['setup'];ident={k:s[k] for k in ('model','draft','workload','batch')}
        if receipt['status'] not in ('ok','mismatch'):
            raise ValueError('Expected terminal timing evidence')
        p=s['packloop_adaptive'];absent=[]
        for field in ('calibration_sha256','width_sweep_sha256'):
            checksum=p[field]
            if checksum in available:
                dependencies[checksum]=available[checksum]
            else:
                missing.setdefault(checksum,[]).append(dict(ident,dependency=field))
                absent.append(field)
        cells.append(dict(ident,inputs_present=not absent,missing_fields=absent))
    if len(cells)!=84 or len({tuple(c[k] for k in ('model','draft','workload','batch')) for c in cells})!=84:
        raise ValueError('Expected the complete 84-cell original matrix')
    return dict(kind='forest-packloop-dependency-availability-v1',
        scope='Dependency availability only; not new timing, cost-model qualification or SOTA acceptance',
        archive_sha256=sha256(archive.read_bytes()).hexdigest(),archived_timing_cells=len(cells),
        dependency_closure_complete=not missing,available_dependencies=dependencies,missing_dependencies=missing,
        fully_present_cells=sum(c['inputs_present'] for c in cells),cells=cells,
        model_coverage={m:dict(total=sum(c['model']==m for c in cells),
                             inputs_present=sum(c['model']==m and c['inputs_present'] for c in cells))
                        for m in sorted({c['model'] for c in cells})})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--recovered',type=Path,nargs='*',default=[])
    parser.add_argument('--output',type=project_path,required=True)
    args=parser.parse_args()
    report=audit(args.archive,args.recovered);write_json(args.output,report)
    print(json.dumps(dict(cells=report['archived_timing_cells'],fully_present=report['fully_present_cells'],
                         missing_dependencies=len(report['missing_dependencies']),models=report['model_coverage'])))


if __name__=='__main__':main()
