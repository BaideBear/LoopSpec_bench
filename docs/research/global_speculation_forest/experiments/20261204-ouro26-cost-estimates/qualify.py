"""CPU-only qualification of six explicitly estimated scheduling inputs."""
from hashlib import sha256
import argparse
import json
from pathlib import Path
import tarfile
import tempfile
from types import SimpleNamespace

from bench.common import ROOT, decode_json_bytes, digest, git_revision, read_json
from bench.recurrent import paired64
from bench.recurrent.forest_cost_extrapolation import comparison_estimated_inputs
from bench.recurrent.forest_costs import archived_inputs, bind_costs
from bench.recurrent.matrix import CONFIG
from scripts.plan_forest_mixed64 import ORIGINAL_FROZEN_SHA

HERE = Path(__file__).resolve().parent
ARCHIVE = ROOT/'docs/benchmarks/shared_a800_mixed64_20261202/evidence/a800-evidence-2026-12-03.tar.gz'
PLAN_ARCHIVE = HERE.parent/'20261204-huginn-middle12-d4-historical64/launch-evidence.tar.gz'


def main(runtime_assets=None,candidate_plan=None):
    if (runtime_assets is None)!=(candidate_plan is None):
        raise ValueError('Runtime selection checks require both assets and candidate plan')
    matrix = read_json(CONFIG)
    with tarfile.open(PLAN_ARCHIVE) as tar:
        plan = decode_json_bytes('candidate-plan.json.gz',tar.extractfile('candidate-plan.json.gz').read())
    assert plan['mixed64_plan_sha256'] == ORIGINAL_FROZEN_SHA
    cells = {(c['model'],c['draft'],c['workload'],c['batch']):c for c in plan['cells']}
    output = []
    with tempfile.TemporaryDirectory() as tmp:
        assets = Path(tmp)
        with tarfile.open(ARCHIVE) as tar:
            manifest = json.load(tar.extractfile('manifest.json'))
            for checksum,path in ((matrix['canonical']['sha256'],assets/matrix['canonical']['path']),
                                  (matrix['independent_cohort_sha256'],assets/'cohort.json')):
                entry, = [r for r in manifest['files'] if r['sha256']==checksum]
                raw = tar.extractfile(entry['path']).read();assert sha256(raw).hexdigest()==checksum
                path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(raw)
        for draft,batches in ((1,(32,64)),(2,(64,))):
            source = cells['ouro-2.6b',draft,'historical' if draft==1 else 'independent',16 if draft==1 else 32]
            for panel in ('historical','independent'):
                for batch in batches:
                    cell = cells['ouro-2.6b',draft,panel,batch]
                    records,_ = paired64.load_cases(matrix,assets,assets/'cohort.json' if panel=='independent' else None,'ouro-2.6b',panel,batch)
                    try: archived_inputs(ARCHIVE,cell)
                    except ValueError as error: assert str(error).startswith('Missing original calibration bytes: ')
                    else: raise AssertionError('Original bytes recovered: use them instead of estimates')
                    values,provenance = comparison_estimated_inputs(ARCHIVE,cell,source)
                    before = digest(values['calibration'])
                    costs,transfer = bind_costs(values,values['calibration']['identity'],cell,records,128,matrix,plan_sha=ORIGINAL_FROZEN_SHA)
                    calls = 0
                    # Endpoints bound every request's allowed context. Actual
                    # runtime lookup counts are recorded separately by the runner.
                    for group in cell['samples']:
                        for n in range(1,batch+1):
                            for offset in (0,127):
                                contexts = tuple(len(records[k][0])+offset for k in group[:n])
                                for cost in costs['costs'].values():
                                    for width in (3,8):
                                        assert min(cost(contexts,width))>0;calls+=1
                    assert before==digest(values['calibration'])
                    lengths = [len(records[k][0]) for group in cell['samples'] for k in group]
                    output.append(dict(model=cell['model'],draft=draft,workload=panel,batch=batch,
                        original_slots_sha256=cell['slots_sha256'],groups=len(cell['samples']),
                        context_range=[min(lengths),max(lengths)+127],cpu_lookup_checks=calls,
                        packloop_sources=dict(provenance,**transfer)))
                    if runtime_assets is not None:
                        from scripts.run_forest_mixed64 import select_cell
                        args=SimpleNamespace(plan=candidate_plan,assets=runtime_assets,
                            cohort=runtime_assets/'data/loopspec_bench/cohort.json',
                            mixed64_plan=ROOT/'docs/benchmarks/shared_a800_mixed64_20261202/frozen-plan.json.gz',
                            evidence=ARCHIVE,model='ouro-2.6b',draft=draft,workload=panel,batch=batch,
                            mem_fraction_static=None,allow_huginn_b64_costs=False,allow_ouro26_batch_estimates=True)
                        _,selected,actual_records,actual_slots,actual_values,actual_provenance=select_cell(args)
                        assert selected['slots_sha256']==cell['slots_sha256'] and digest(actual_slots)==digest(cell['samples'])
                        assert all(actual_records[k][0]==records[k][0] for group in cell['samples'] for k in group)
                        assert digest(actual_values['calibration'])==before
                        assert digest(actual_provenance)==digest(provenance)
                        bind_costs(actual_values,actual_values['calibration']['identity'],selected,actual_records,128,matrix,plan_sha=ORIGINAL_FROZEN_SHA)
    (HERE/'qualification.json').write_text(json.dumps(dict(status='six_missing_inputs_qualified_as_explicit_estimates',
        original_frozen_sha256=ORIGINAL_FROZEN_SHA,source_archive_sha256=sha256(ARCHIVE.read_bytes()).hexdigest(),
        cells=output,new_gpu_measurements=0,timed_arms=0,goal_complete=False,
        runtime_selection_verified=runtime_assets is not None,source_base_commit=git_revision(ROOT),
        source_files_sha256={name:sha256((ROOT/name).read_bytes()).hexdigest() for name in (
            'bench/recurrent/forest_cost_extrapolation.py','bench/recurrent/forest_costs.py',
            'scripts/run_forest_mixed64.py',str(Path(__file__).resolve().relative_to(ROOT)))},
        candidate_plan_sha256=sha256(candidate_plan.read_bytes()).hexdigest() if candidate_plan is not None else None,
        scope='Only scheduling-input qualification; file hashes define the qualified code, base commit records lineage. Original files remain missing; no new performance is claimed'),indent=2)+'\n')
    print(json.dumps(dict(cells=len(output),cpu_lookup_checks=sum(r['cpu_lookup_checks'] for r in output),gpu_measurements=0,timed_arms=0)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime-assets',type=Path)
    parser.add_argument('--candidate-plan',type=Path)
    args=parser.parse_args();main(args.runtime_assets,args.candidate_plan)
