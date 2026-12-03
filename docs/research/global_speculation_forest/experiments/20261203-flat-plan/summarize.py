"""Verify same-run work equivalence and retain the negative timing result."""
import csv,json
from pathlib import Path
from bench.common import read_json
from bench.recurrent.matrix import sha256_file
from scripts.audit_forest_probe import audit
ROOT=Path(__file__).resolve().parent
terminal=read_json(ROOT/'terminal.json')
assert len(terminal)==3 and not any(r['exit_code'] for r in terminal)
rows=[];equivalence=[]
for model in ('ouro-1.4b','ouro-2.6b','huginn-3.5b'):
    path=ROOT/f'{model}.json.gz';receipt=read_json(path)
    assert receipt['code_commit'].startswith('50dc98d') and (receipt['model'],receipt['batch'],receipt['tokens'])==(model,64,128)
    rows.extend(dict(model=model,**r) for r in audit(path))
    slow,fast=receipt['order'][-2:]
    assert fast==slow+'fastplan'
    before,after=[receipt['arms'][k]['timing'] for k in (slow,fast)]
    for k in ('loop_rows','loop_steps','recurrent_forwards'):assert before[k]==after[k]
    for k in ('work','generation','suffix'):assert before['forest'][k]==after['forest'][k]
    assert before['forest']['pruning']['trace']==after['forest']['pruning']['trace']
    cfg=dict(before['forest']['config'],fast_plan=True)
    assert cfg==after['forest']['config']
    equivalence.append(dict(model=model,all_executed_work_equal=True,pruning_trace_equal=True,
                            measured_fast_over_original=before['batch_seconds']/after['batch_seconds']))
with (ROOT/'metrics.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
(ROOT/'audit.json').write_text(json.dumps(dict(status='verified',arms=len(rows),all_outputs_match_shared_ar=True,
    scope='Once per arm, development only, negative end-to-end result; no mixed64 verdict',comparisons=equivalence,
    sources={p.name:sha256_file(p) for p in ROOT.iterdir() if p.suffix in ('.gz','.log') or p.name in ('terminal.json','launch-manifest.json')}
),indent=2)+'\n')
