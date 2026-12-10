"""Inspect measured load-control activation; never simulate a speedup."""
from pathlib import Path
import json

from bench.common import digest
from bench.recurrent.forest_evaluation import unseal
from bench.recurrent.matrix import sha256_file

ROOT = Path(__file__).resolve().parent


def main():
    cells = []
    for batch in (1, 2, 4, 8, 16, 32, 64):
        path = ROOT / f'b{batch}.json.gz'
        if not path.exists(): continue
        packet = unseal(path)
        groups = []
        for row in packet['cases']:
            arm = row['arms']['forest']; forest = arm['forest']; load = forest['load_control']
            transitions = load['transitions']
            assert transitions[0]['step'] == 0
            count = load['logical_prepares']
            duration = sum((transitions[i+1]['step'] if i+1 < len(transitions) else count)-t['step']
                           for i, t in enumerate(transitions) if t['suffix_enabled'])
            assert duration == load['suffix_enabled_prepares']
            assert count == arm['recurrent_forwards']
            budgets = {t['budget'] / t['active'] for t in transitions}
            normalized = [(r['loop_steps'], r['loop_rows'], r['output_sha256']) for r in arm['requests']]
            groups.append(dict(slot=row['slot'], samples=row['samples'], core_forwards=count,
                actual_loop_rows=arm['loop_rows'], active_counts=sorted({t['active'] for t in transitions}),
                suffix_enabled_steps=duration, candidates_per_active=sorted(budgets),
                per_request_work_and_output_sha256=digest(normalized),
                all_request_work_identical=len(set(normalized))==1,
                first_request_work_and_output=normalized[0]))
        cells.append(dict(batch=batch, source_sha256=sha256_file(path), groups=groups,
            core_forwards=sum(g['core_forwards'] for g in groups),
            suffix_enabled_steps=sum(g['suffix_enabled_steps'] for g in groups)))
    common = {}
    large = [c for c in cells if c['batch'] in (8, 16, 32, 64)]
    if len(large) == 4:
        common = dict(all_9_groups_identical_serial_core_counts=all(
            len({c['groups'][i]['core_forwards'] for c in large})==1 for i in range(9)),
            all_9_groups_identical_first_request_work_and_output=all(
            len({tuple(c['groups'][i]['first_request_work_and_output']) for c in large})==1 for i in range(9)),
            suffix_never_enabled=all(c['suffix_enabled_steps']==0 for c in large),
            active_count_never_drains=all(g['active_counts']==[c['batch']] for c in large for g in c['groups']))
    result = dict(kind='forest-measured-load-activation-v1', cells=cells, b8_to_b64=common,
        scope='Observed schedule activation and work only; no counterfactual speed or new candidate result')
    (ROOT/'load-activation.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(common))


if __name__ == '__main__': main()
