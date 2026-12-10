"""Synthetic causal work probe, not latency, accuracy, or GPU performance."""
from hashlib import sha256
import json
from pathlib import Path

from bench.common import ROOT,digest,git_revision,write_json
from bench.recurrent.benchmark import run_arm
from bench.recurrent.runtime import Request,Runtime
from scripts.probe_forest import ARMS
from test_recurrent_forest_depth_feedback import DepthOracle

HERE=Path(__file__).resolve().parent


def main():
    prompts=((1,3,1),(4,5),(3,9),(2,7,2,7))
    rows=[]
    for model,depth,draft,base,suffix in (
            ('ouro-toy',4,1,'load_joint16_ouro','_ouro'),
            ('huginn-toy',32,8,'load_single16_middle12_copy8_quiet_metadata','')):
        for batch in (1,4,16):
            requests=[Request(str(i),prompts[i%len(prompts)],128) for i in range(batch)]
            gold,unused=run_arm(Runtime(DepthOracle(batch),batch,batch),requests,'ar',draft,target_depth=depth)
            expected={k:v.tokens for k,v in gold.requests.items()}
            runs=[]
            labels=[base,*['target_feedback_'+scope+suffix for scope in ('raw','shared','request')],
                    'target_feedback_shared_equal'+suffix]
            for label in labels:
                arm,options,config=ARMS[label]
                oracle=DepthOracle(batch*49)
                result,diagnostics=run_arm(Runtime(oracle,batch,batch*49,quiet_window=8 if depth==32 else 1),
                    requests,arm,draft,target_depth=depth,forest=config,loopfill=options)
                assert {k:v.tokens for k,v in result.requests.items()}==expected
                assert not (oracle.nodes or oracle.prompts)
                forest=diagnostics['forest'];feedback=forest.get('target_feedback')
                for work in forest['work'].values():
                    assert work['executed']==work['committed']+work['discarded'] and not work['outstanding']
                raw=dict(model=model,depth=depth,batch=batch,method=label,exact=True,
                    core_forwards=result.forwards,actual_rows=sum(r.loop_rows for r in result.requests.values()),
                    longest_request_steps=max(r.loop_steps for r in result.requests.values()),
                    physical_trace_sha256=digest([[(l.key,l.parent,l.position,l.token,l.loop,l.readout,l.topk,l.iterations)
                                                  for l in batch] for batch in oracle.batches]),
                    work=forest['work'],feedback=feedback,
                    sampled_overquota_passes=sum(any(n>forest['config']['prune_nodes'] for n in event['per_request'].values())
                                                for event in forest['pruning']['trace']))
                rows.append(raw);runs.append((oracle.batches,oracle.commits,oracle.discarded,result.forwards,raw['work']))
            assert runs[0]==runs[1], 'Bookkeeping control changed an actual lane, commit, discard or work count'
    output=dict(role='synthetic_cpu_causal_work_only',source_base_commit=git_revision(ROOT),
        source_files_sha256={name:sha256((ROOT/name).read_bytes()).hexdigest() for name in (
            'bench/recurrent/target_feedback.py','bench/recurrent/forest.py','bench/recurrent/benchmark.py',
            'scripts/probe_forest.py','tests/test_recurrent_forest_depth_feedback.py',str(Path(__file__).resolve().relative_to(ROOT)))},
        real_gpu_measurements=0,formal_groups=0,timed_arms=0,goal_complete=False,
        scope='Deterministic nonmonotonic synthetic oracle; not real model acceptance or speed. No calibration experiment.',
        rows=rows)
    write_json(HERE/'work-probe.json.gz',output)
    print(json.dumps([dict(model=r['model'],batch=r['batch'],method=r['method'],core=r['core_forwards'],rows=r['actual_rows'],
        max_steps=r['longest_request_steps']) for r in rows]))


if __name__=='__main__':main()
