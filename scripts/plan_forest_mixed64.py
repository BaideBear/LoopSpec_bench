"""Freeze candidate/configuration coverage over the original 64 batch executions.

Input-only planning: no model load, HF reference inference, calibration or GPU
admission. A plan is not an execution receipt or a claim of SOTA coverage.
"""
import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

from bench.common import MODELS, ROOT, digest, git_revision, project_path, read_json, write_json
from bench.recurrent import paired64
from bench.recurrent.benchmark import arena_geometry, cyclic_options, method_prefills, policy_for, timing_implementations
from bench.recurrent.forest import ForestConfig, ForestController
from bench.recurrent.matrix import CONFIG, sha256_file
from bench.recurrent.runtime import Prefill, Request
from bench.recurrent.sglang_compact_kv import layer_kv_bytes
from scripts.probe_forest import ARMS, ATOMIC_CYCLE_ARMS, BULK_QUIET_ARMS, OPTIONS, QUIET_ARMS

KIND = 'forest-frozen-mixed64-plan-v1'
ORIGINAL_FROZEN_SHA = '1f626be4f48d94b9314370924034795a9ae28bc67fdaacad8fab10b7c7e4a7cc'
BASELINES = ('wavefront','loopspec','loopspec_dual','copyloop','loopcache1',
             'loopcache2','loopcache3','loopfill','packloop')


def arm_specs(model, draft, label):
    """Expose actual execution modes; no metadata label for cyclic or EOQ arms."""
    depth = 32 if model == 'huginn-3.5b' else 4
    if model not in MODELS or draft not in ((4,8) if depth==32 else (1,2)):
        raise ValueError('Unsupported matrix model or draft')
    if label not in ARMS or ARMS[label][0] != 'forest':
        raise ValueError('A candidate must name an explicit Forest configuration')
    _, options, cfg = deepcopy(ARMS[label])
    config = ForestConfig(**cfg)
    candidate = ForestController(depth,(4,8) if depth==32 else (1,2),config=config,loopfill=options,batch_capacity=64)
    if label in ATOMIC_CYCLE_ARMS or depth!=32 and label in QUIET_ARMS:
        raise ValueError('Unsupported model-specific candidate execution')
    specs = {}
    for name, implementation in {'ar':'ar',**timing_implementations(BASELINES),'forest':'forest'}.items():
        quiet = depth==32 and name in ('ar','wavefront','loopfill')
        atomic = depth==32 and name in ('loopspec','loopspec_dual','copyloop')
        if name=='forest': quiet = label in QUIET_ARMS
        specs[name] = dict(implementation=implementation,quiet_window=8 if quiet else 1,
            atomic_cycles=atomic,bulk_execution=('metadata' if quiet or atomic else None),
            layout='native_extend' if name=='packloop' else 'cyclic_indexed' if name in ('loopcache2','loopcache3') else 'decode')
        if name in ('forest','loopfill'):specs[name]['loopfill'] = options if name=='forest' else dict(OPTIONS)
        if name in ('loopcache2','loopcache3'):specs[name]['cyclic'] = cyclic_options(name,model,draft,'matrix')
    if label in QUIET_ARMS and BULK_QUIET_ARMS.get(label) != 'metadata':
        raise ValueError('Candidate must use the validated metadata execution alias for this plan')
    specs['forest'].update(alias=label,config=asdict(config),draft_depths=candidate.draft_depths)
    return specs


def cell_geometry(model, draft, batch, slots, records, tokens, share, specs):
    depth = 32 if model=='huginn-3.5b' else 4
    implementations = [s['implementation'] for k,s in specs.items() if k not in ('ar','forest')]
    rows, capacity = arena_geometry(slots,records,batch=batch,depth=depth,draft=draft,tokens=tokens,
                                   methods=implementations,loopfill_nodes=16,share_prompt_kv=share)
    # CopyLoop's bound can exceed the legacy 49-row reserve. Account for its
    # live rows even when PackLoop's mapping capacity is already larger.
    probe = Request('geometry',(1,),tokens)
    copy_bound = policy_for('copyloop',draft,depth=depth)(probe).max_rows
    config = ForestConfig(**specs['forest']['config'])
    extra = max(copy_bound,config.cells_per_request,config.minimum_candidates+1,
                *(b[1]+1 for b in config.active_bands))
    old_reserve = batch*max(49,*(policy_for(m,draft,depth=depth)(probe).max_rows
                                for m in ('loopspec','loopspec_dual')))
    reserve = max(old_reserve,batch*extra)
    capacity += reserve-old_reserve
    rows = max(rows,reserve)
    prefills = method_prefills(implementations,draft,depth,tokens)
    c = ForestController(depth,(4,8) if depth==32 else (1,2),config=config,loopfill=specs['forest']['loopfill'],batch_capacity=batch)
    prefills['forest'] = Prefill.for_policy(c.make_policy(probe))
    stored = tuple(sorted({depth}|{d for p in prefills.values() for d in p.stored_readout_depths}))
    kv_bytes = None
    if depth==32:
        layer_slots = (capacity,)*2 + (capacity*depth,)*4 + (capacity*len(stored),)*2
        kv_bytes = layer_kv_bytes(layer_slots,heads=55,key_dim=96,value_dim=96,element_bytes=2)
    return dict(rows=rows,logical_slots=capacity,kv_bytes=kv_bytes,stored_readout_depths=stored,
                actual_readout_depths={k:p.draft_depths for k,p in prefills.items()})


def build_plan(assets,cohort,frozen,candidates,*,config=None):
    config = read_json(CONFIG) if config is None else config
    if set(candidates)!=set(config['models']) or tuple(config['speculative_methods'])!=BASELINES:
        raise ValueError('Require one explicit candidate per model and all nine original baselines')
    cells = []; totals = Counter()
    for model,model_spec in config['models'].items():
        manifest = read_json(assets/'models'/MODELS[model]/'benchmark_manifest.json')
        if manifest.get('weights_verified') is not True:
            raise ValueError('Model manifest lacks verified weights')
        depth = 32 if model=='huginn-3.5b' else 4
        for draft in model_spec['draft_depths']:
            specs = arm_specs(model,draft,candidates[model])
            for workload in ('historical','independent'):
                share = depth==32 and workload=='historical'
                for batch in config['batch_sizes']:
                    records,cases = paired64.load_cases(config,assets,cohort if workload=='independent' else None,model,workload,batch)
                    slots = paired64.frozen_slots(frozen,config,model,workload,batch,records,cases)
                    if any(len(records[k][0])+config['tokens']>paired64.CONTEXT for case in slots for k in case):
                        raise ValueError('Frozen input exceeds the common context')
                    geometry = cell_geometry(model,draft,batch,slots,records,config['tokens'],share,specs)
                    totals[(model,draft,workload)]+=len(slots)
                    cells.append(dict(model=model,draft=draft,workload=workload,batch=batch,
                        model_manifest_sha256=manifest['manifest_sha256'],dtype=model_spec['dtype'],target_depth=depth,
                        share_prompt_kv=share,timed_cases=len(slots),samples=slots,slots_sha256=digest(slots),
                        input_sha256=[[digest(records[k][0]) for k in case] for case in slots],
                        arms=specs,arena=geometry))
    if set(totals.values())!={64}:
        raise ValueError('Each model/draft/panel must retain exactly 64 batch executions')
    return dict(kind=KIND,status='input_only_not_executed',code_commit=git_revision(ROOT),
        matrix_sha256=sha256_file(CONFIG),mixed64_plan_sha256=frozen[1],candidates=candidates,
        tokens=config['tokens'],context=paired64.CONTEXT,seed=paired64.SEED,
        timed_executions_per_arm_per_slot=1,warmup_tokens_per_arm=4,
        comparison='same_gpu_sglang_ar',history='local-only',baseline_methods=BASELINES,
        packloop_cost_policy='reuse_existing_artifacts_with_explicit_provenance_no_new_calibration',
        remaining_before_execution=['bind and verify PackLoop cost/width artifacts',
                                    'validate cell runner and failure/resume evidence'],
        execution_ready=False,total_cells=len(cells),total_batch_groups=sum(totals.values()),cells=cells)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets',type=Path,required=True)
    parser.add_argument('--cohort',type=Path,required=True)
    parser.add_argument('--mixed64-plan',type=Path,required=True)
    parser.add_argument('--candidates',type=Path,required=True,help='JSON map: model -> explicit probe Forest alias')
    parser.add_argument('--output',type=project_path,required=True)
    args=parser.parse_args()
    if args.output.exists():parser.error('Choose a new immutable plan path')
    if sha256_file(args.mixed64_plan)!=ORIGINAL_FROZEN_SHA:
        parser.error('Use the original frozen mixed64 bytes; do not resample')
    plan=build_plan(args.assets,args.cohort,(args.mixed64_plan,ORIGINAL_FROZEN_SHA),read_json(args.candidates))
    write_json(args.output,plan)
    print(sha256_file(args.output))


if __name__=='__main__':main()
