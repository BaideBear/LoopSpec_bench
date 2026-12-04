"""Recompute B32 coverage from original tokens, without model/GPU execution."""
import json
from pathlib import Path
import tarfile
import tempfile

from bench.common import ROOT, decode_json_bytes, digest, read_json
from bench.recurrent import paired64
from bench.recurrent.forest_costs import archived_inputs
from bench.recurrent.matrix import CONFIG, sha256_file
from bench.recurrent.packloop_ragged import CostSurface, load_ragged_costs
from bench.recurrent.runtime import Request
from scripts.plan_forest_mixed64 import ORIGINAL_FROZEN_SHA

HERE = Path(__file__).resolve().parent
ARCHIVE = ROOT/'docs/benchmarks/shared_a800_mixed64_20261202/evidence/a800-evidence-2026-12-03.tar.gz'
FROZEN = ROOT/'docs/benchmarks/shared_a800_mixed64_20261202/frozen-plan.json.gz'


def verify(proof):
    assert sha256_file(FROZEN) == ORIGINAL_FROZEN_SHA
    with tarfile.open(HERE/'launch-evidence.tar.gz') as launch_archive:
        raw = launch_archive.extractfile('candidate-plan.json.gz').read()
    from hashlib import sha256
    assert sha256(raw).hexdigest() == 'ab4d6796d281dbfe0206aa89be3ada56b1e5aed6ba84cd0b47f277cf45664ef4'
    plan = decode_json_bytes('candidate-plan.json.gz', raw)
    cells = {c['batch']:c for c in plan['cells'] if
             (c['model'],c['draft'],c['workload']) == ('huginn-3.5b',4,'independent')}
    source, target = cells[64], cells[32]
    assert proof['source_slots_sha256'] == digest(source['samples'])
    assert proof['requested_slots_sha256'] == digest(target['samples'])
    assert proof['draft'] == 4 and proof['workload'] == 'independent'
    matrix = read_json(CONFIG)
    with tempfile.TemporaryDirectory() as tmp:
        assets = Path(tmp)
        with tarfile.open(ARCHIVE) as archive:
            manifest = json.load(archive.extractfile('manifest.json'))
            canonical = assets/matrix['canonical']['path']
            canonical.parent.mkdir(parents=True)
            original, = [r for r in manifest['files'] if r['sha256'] == matrix['canonical']['sha256']]
            canonical.write_bytes(archive.extractfile(original['path']).read())
            item, = [r for r in manifest['files'] if r['sha256'] == matrix['independent_cohort_sha256']]
            cohort = assets/'cohort.json'
            cohort.write_bytes(archive.extractfile(item['path']).read())
        records, _ = paired64.load_cases(matrix, assets, cohort, 'huginn-3.5b', 'independent', 32)
        for batch, cell in ((32, target), (64, source)):
            rec, cases = paired64.load_cases(matrix, assets, cohort, 'huginn-3.5b', 'independent', batch)
            slots = paired64.frozen_slots((FROZEN, ORIGINAL_FROZEN_SHA), matrix,
                'huginn-3.5b', 'independent', batch, rec, cases)
            assert digest(slots) == digest(cell['samples'])
            assert cell['input_sha256'] == [[digest(rec[k][0]) for k in group] for group in slots]
    budget = matrix['tokens']-1
    domain = CostSurface('independent', [tuple(len(records[k][0]) for k in group)
                         for group in source['samples']], budget)
    values, provenance = archived_inputs(ARCHIVE, source)
    assert proof['source_costs'] == provenance
    artifact = values['calibration']
    assert artifact['status'] == proof['source_status'] == 'complete'
    assert artifact['missing_indices'] == proof['source_missing_indices'] == []
    costs = load_ragged_costs(artifact, identity=artifact['identity'], draft=4, workload='independent',
        slots=source['samples'], records=records, tokens=128, plan_sha=ORIGINAL_FROZEN_SHA,
        shared_prompt_kv=False, allow_approximation=True)
    rows, lookup_checks = [], 0
    for i, group in enumerate(target['samples']):
        lengths = sorted(len(records[k][0]) for k in group)
        requests = [Request(str(j), records[k][0], 128) for j,k in enumerate(group)]
        for n in range(1, 33):
            e = domain.envelopes[n]
            bounds = dict(min_total=sum(lengths[:n]), max_total=sum(lengths[-n:])+n*budget,
                          min_peak=lengths[n-1], max_peak=lengths[-1]+budget, min_row=lengths[0])
            checks = dict(low_total=e.low_total <= bounds['min_total'], high_total=e.high_total >= bounds['max_total'],
                low_peak=e.low_peak <= bounds['min_peak'], high_peak=e.high_peak >= bounds['max_peak'],
                row_floor=e.row_floor <= bounds['min_row'])
            assert all(checks.values())
            rows.append(dict(group=i, active=n, contained=True, checks=checks, requested=bounds,
                source=dict(low_total=e.low_total, high_total=e.high_total, low_peak=e.low_peak,
                            high_peak=e.high_peak, row_floor=e.row_floor)))
            for contexts in (tuple(lengths[:n]), tuple(x+budget for x in lengths[-n:])):
                for cost in costs.values():
                    lookup = cost.for_requests(requests)
                    for width in (3, 8):
                        assert min(lookup(contexts, width)) > 0
                        lookup_checks += 1
    assert proof['bounds'] == rows and len(rows) == 288
    assert proof['all_requested_envelopes_contained'] and proof['all_288_live_count_domains_checked']
    return dict(status='original_tokens_and_existing_surface_reverified', live_count_domains=288,
        endpoint_cost_lookups=lookup_checks, gpu_measurements=0,
        future_use='Requires explicit disclosed B64 reuse in the runner; original B32 file is still unavailable')


if __name__ == '__main__':
    result = verify(read_json(HERE/'independent-b32-b64-coverage-proof.json.gz'))
    (HERE/'coverage-audit.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result))
