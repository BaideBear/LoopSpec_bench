"""Rebuild audited, once-per-arm development suffix-trigger evidence."""
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from bench.common import read_json
from bench.recurrent.matrix import sha256_file
from scripts.audit_forest_probe import audit

ROOT = Path(__file__).resolve().parent
MODELS = ('ouro-1.4b', 'huginn-3.5b')
manifest = read_json(ROOT/'launch-manifest.json')
terminal = read_json(ROOT/'terminal.json')
assert {(r['model'], r['batch'], r['baseline_draft']) for r in terminal} == {
    ('ouro-1.4b',64,1), ('huginn-3.5b',64,8)}
assert not any(r['exit_code'] or r['failure'] for r in terminal)
records, sources = [], []
for model in MODELS:
    path = ROOT/f'{model}.json.gz'
    receipt = read_json(path)
    assert (receipt['model'],receipt['batch'],receipt['tokens'],receipt['code_commit']) == (model,64,128,manifest['code_commit'])
    records.extend(dict(model=model,**r) for r in audit(path))
    for arm, result in receipt['arms'].items():
        forest = result['timing'].get('forest')
        if not forest: continue
        counts = Counter()
        for row in forest['suffix'].values(): counts.update(row)
        sources.append(dict(model=model,batch=64,arm=arm,**counts,
            pruning_fraction=forest['pruning']['seconds']/result['timing']['batch_seconds']))
for name,rows in (('metrics.csv',records),('suffix_metrics.csv',sources)):
    with (ROOT/name).open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
(ROOT/'audit.json').write_text(json.dumps(dict(status='verified',arms=len(records),
    all_outputs_match_shared_ar=True,scope='Development inputs only; not frozen mixed64; once per arm',
    sources={p.name:sha256_file(p) for p in sorted(ROOT.iterdir()) if p.name in {
        'terminal.json','launch-manifest.json',*[f'{m}.{ext}' for m in MODELS for ext in ('json.gz','log')]}},
    code_commit=manifest['code_commit'],huginn_backend_manifest_sha256=manifest['huginn_backend_manifest_sha256'],
),indent=2)+'\n')
fig,axes=plt.subplots(1,2,figsize=(12,4.9),layout='constrained')
for model,ax in zip(MODELS,axes):
    rows={r['arm']:r for r in records if r['model']==model}
    phase='early' if model=='ouro-1.4b' else 'late'
    ax.plot([0,.7,.9],[rows[f'suffix4{phase}{t}']['speedup'] for t in ('0','07','09')],marker='o',color='#247b77',label='Global N4')
    ax.scatter([.7],[rows[f'suffix4{phase}07local']['speedup']],marker='D',s=65,color='#b75284',label='Per-request N4')
    ax.scatter([.9],[rows[f'suffix8{phase}09']['speedup']],marker='^',s=65,color='#947733',label='Global N8')
    strongest='loopcache1' if model=='ouro-1.4b' else 'wavefront'
    plain='generate4single' if model=='ouro-1.4b' else 'generate4singlelate'
    ax.axhline(rows[strongest]['speedup'],color='#264b74',ls='--',label='LoopCache M1' if model=='ouro-1.4b' else 'WaveFront d8')
    ax.axhline(rows[plain]['speedup'],color='#7d8794',ls=':',label='Unconditional suffix, N4')
    if model=='huginn-3.5b':
        ax.axhline(rows['generate4singlelate_nosuffix']['speedup'],color='#c37524',ls='-.',label='No suffix, N4')
    ax.axhline(1,color='#aaa',linewidth=.7)
    ax.set(title=f'{model}, B=64',xlabel='Draft probability required for suffix query',ylabel='Throughput / same-card AR')
    ax.set_xticks([0,.7,.9]);ax.set_ylim(.9,2.8 if model=='ouro-1.4b' else 1.6)
    ax.legend(fontsize=8,loc='upper left');ax.grid(alpha=.15)
fig.suptitle('Draft-triggered suffix expansion | A800 | 128 tokens/request\nOnce per arm; development prompts only; no mixed64 verdict',fontsize=12)
fig.savefig(ROOT/'speedup.svg');fig.savefig(ROOT/'speedup.png',dpi=140);plt.close(fig)
