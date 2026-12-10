"""One observed frozen slot: isolate suffix Q at B4 or width N at B8."""
import argparse
from copy import deepcopy
from importlib.metadata import version
import os
from pathlib import Path
import traceback

from bench.common import ROOT, MODELS, digest, git_revision, project_path, read_json, write_json
from bench.recurrent import paired64
from bench.recurrent.benchmark import measure_fixed_arm, run_arm
from bench.recurrent.forest_evaluation import execute_cell, unseal
from bench.recurrent.matrix import CONFIG, sha256_file
from bench.recurrent.runtime import Request
from scripts.plan_forest_mixed64 import BASELINES, ORIGINAL_FROZEN_SHA, cell_geometry
from scripts.probe_forest import ARMS, canonical_free_slot_placement
from scripts.run_forest_mixed64 import configure_execution, load_executor
from scripts.run_shared_a800_cell import lease_directory, lease_idle_gpu, stage_failure


def validate_reference(reference, assets, frozen, *, batch=4):
    config = read_json(CONFIG)
    cell = deepcopy(reference['cell'])
    if (reference['kind'] != 'forest-frozen-mixed64-cell-v1' or reference['status'] != 'ok'
            or reference['original_frozen_sha256'] != ORIGINAL_FROZEN_SHA
            or (cell['model'], cell['draft'], cell['workload'], cell['batch'], cell['target_depth']) !=
               ('huginn-3.5b', 8, 'historical', batch, 32)
            or (reference['tokens'], reference['context'], reference['seed']) != (128, paired64.CONTEXT, paired64.SEED)
            or cell['share_prompt_kv'] is not True):
        raise ValueError(f'Use the completed original Huginn d8 historical B{batch} reference')
    records, cases = paired64.load_cases(config, assets, None, cell['model'], cell['workload'], cell['batch'])
    slots = paired64.frozen_slots((frozen, ORIGINAL_FROZEN_SHA), config,
        cell['model'], cell['workload'], cell['batch'], records, cases)
    if (digest(cell['samples']) != digest(slots) or cell['slots_sha256'] != digest(slots)
            or cell['input_sha256'] != [[digest(records[k][0]) for k in case] for case in slots]):
        raise ValueError('Original frozen sample IDs, request order or input tokens differ')
    summary = paired64.summarize(reference['cases'], slots, records, 128, (*BASELINES, 'forest'),
                                share_prompt_kv=True, require_witnesses=True)
    if digest(summary) != digest(reference['summary']):
        raise ValueError('Original full-control reference cannot be verified')
    return cell, records, slots


def factor_profiles(cell, factor='suffix'):
    specs = {k:deepcopy(cell['arms'][k]) for k in ('ar','copyloop','loopfill')}
    if factor=='width':
        if cell['batch']!=8:
            raise ValueError('Width mechanism requires the observed B8 reference')
        for nodes in (8,12,16):
            alias=f'lowload_n{nodes}q4_quiet_metadata'
            arm,options,config=deepcopy(ARMS[alias])
            spec=deepcopy(cell['arms']['forest'])
            spec.update(alias=alias,implementation=arm,config=config,loopfill=options,
                        quiet_window=8,atomic_cycles=False,bulk_execution='metadata')
            specs[f'forest_n{nodes}']=spec
        controls=[specs[f'forest_n{n}'] for n in (8,12,16)]
        configurations=[{k:v for k,v in s['config'].items() if k not in ('cells_per_request','prune_nodes')}
                        for s in controls]
        if (len({digest(c) for c in configurations})!=1
                or len({digest(s['loopfill']) for s in controls})!=1
                or any(s['config']['cells_per_request']!=n+1 or s['config']['prune_nodes']!=n
                       or s['loopfill']['suffix_budget']!=4 for s,n in zip(controls,(8,12,16),strict=True))):
            raise ValueError('Width controls may differ only in N and its root-inclusive capacity')
        return specs
    if factor!='suffix':raise ValueError('Unknown mechanism factor')
    specs['forest_current'] = deepcopy(cell['arms']['forest'])
    for q in (0,4):
        alias = f'lowload_n16q{q}_quiet_metadata'
        arm, options, config = deepcopy(ARMS[alias])
        spec = deepcopy(cell['arms']['forest'])
        spec.update(alias=alias, implementation=arm, config=config, loopfill=options,
                    quiet_window=8, atomic_cycles=False, bulk_execution='metadata')
        specs[f'forest_q{q}'] = spec
    zero, four = specs['forest_q0'], specs['forest_q4']
    if (digest(zero['config']) != digest(four['config']) or zero['loopfill']['suffix_budget'] != 0
            or four['loopfill']['suffix_budget'] != 4
            or {k:v for k,v in zero['loopfill'].items() if k!='suffix_budget'} !=
               {k:v for k,v in four['loopfill'].items() if k!='suffix_budget'}):
        raise ValueError('Q0/Q4 must differ only in suffix retrieval budget')
    return specs


def run(args):
    if args.output.exists() and not args.resume:
        raise ValueError('Use a new immutable mechanism output directory')
    reference = unseal(args.reference_cell)
    factor=getattr(args,'factor','suffix');batch=8 if factor=='width' else 4
    cell, records, slots = validate_reference(reference, args.assets, args.mixed64_plan,batch=batch)
    profiles = factor_profiles(cell,factor)
    geometry_specs = deepcopy(cell['arms'])
    geometry_specs['forest'] = profiles['forest_n16' if factor=='width' else 'forest_q4']
    cell['arena'] = cell_geometry('huginn-3.5b', 8, batch, slots, records, 128, True, geometry_specs)
    plan = dict(seed=paired64.SEED, context=paired64.CONTEXT)
    manifest = read_json(args.assets/'models'/MODELS[cell['model']]/'benchmark_manifest.json')
    if manifest['manifest_sha256'] != cell['model_manifest_sha256'] or manifest.get('weights_verified') is not True:
        raise ValueError('Model manifest differs from original measured reference')
    with lease_directory(args.output.with_name(args.output.name+'.lease')), lease_idle_gpu(args.gpu, wait_seconds=60) as (gpu,_):
        os.environ['CUDA_VISIBLE_DEVICES'] = gpu
        import torch
        if torch.cuda.device_count()!=1 or str(torch.cuda.get_device_properties(0).uuid)!=gpu.removeprefix('GPU-'):
            raise ValueError('Mechanism probe requires exactly its leased physical GPU')
        def progress(stage):
            write_json(args.output.with_name(args.output.name+'.progress.json'),dict(stage=stage,pid=os.getpid()))
            print('Huginn suffix factor: '+stage,flush=True)
        progress('model_load')
        executor, backend_hash = load_executor(args, plan, cell)
        header = dict(kind='forest-frozen-single-factor-slot-v1', role='observed_frozen_slot_mechanism_not_full64',
            original_frozen_sha256=ORIGINAL_FROZEN_SHA, reference_sha256=sha256_file(args.reference_cell),
            original_slot=0, samples=slots[0], input_sha256=[digest(records[k][0]) for k in slots[0]],
            model=cell['model'],draft=8,workload='historical',batch=batch,tokens=128,factor=factor,
            seed=paired64.SEED,context=paired64.CONTEXT,share_prompt_kv=True,
            original_arena=reference['cell']['arena'],arena=cell['arena'],profiles=profiles,
            gpu_uuid=gpu,backend_sha256=backend_hash,code_commit=git_revision(ROOT),
            runtime={p:version(p) for p in ('torch','triton','sglang','transformers')},
            sources={str(p.relative_to(ROOT)):sha256_file(p) for p in sorted((ROOT/'bench/recurrent').glob('*.py'))},
            runner_sha256=sha256_file(Path(__file__)),timed_executions_per_successful_arm=1,
            formal_groups=0,scope=f'Predeclared original B{batch} slot0; observed-input mechanism check, not full64 or blind validation')
        def configure(name):
            spec=profiles[name]
            runtime=configure_execution(executor,cell,spec)
            return spec['implementation'],runtime,dict(loopfill=spec.get('loopfill'),forest=spec.get('config'),target_depth=32)
        warm=[Request(f'warmup/{i}',records[k][0],4) for i,k in enumerate(slots[0])]
        for name in profiles:
            progress('warmup/'+name);arm,runtime,options=configure(name)
            run_arm(runtime,warm,arm,8,trace_admissions=False,**options)
        def measure(requests,name):
            progress('measure/'+name);arm,runtime,options=configure(name)
            placement=canonical_free_slot_placement(executor)
            timing,tokens=measure_fixed_arm(runtime,requests,None,arm,8,torch.cuda.synchronize,
                torch.cuda.max_memory_allocated,torch.cuda.reset_peak_memory_stats,
                require_full_batch=True,formal=True,shared_ar_only=True,**options)
            timing['allocator_placement']=placement
            return timing,tokens
        result=execute_cell(args.output,header,[slots[0]],records,128,[k for k in profiles if k!='ar'],measure,
                            share_prompt_kv=True,resume=args.resume)
        progress('complete')
        return 0 if result['status']=='ok' else 1


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets',type=Path,required=True)
    p.add_argument('--reference-cell',type=Path,required=True)
    p.add_argument('--mixed64-plan',type=Path,required=True)
    p.add_argument('--huginn-backend-root',type=Path,required=True)
    p.add_argument('--gpu',type=int,choices=(6,7),required=True)
    p.add_argument('--factor',choices=('suffix','width'),default='suffix')
    p.add_argument('--output',type=project_path,required=True)
    p.add_argument('--resume',action='store_true',help='Same code/device only; retain completed arms without repeating them')
    args=p.parse_args()
    if not args.resume and (args.output.exists() or list(args.output.parent.glob(args.output.name+'.*'))):
        p.error('Choose a new output path; prior attempts and receipts remain immutable')
    try:return run(args)
    except BaseException:
        number=len(list(args.output.parent.glob(args.output.name+'.failure-*.txt')))
        log=args.output.with_name(args.output.name+f'.failure-{number:03d}.txt');log.parent.mkdir(parents=True,exist_ok=True)
        log.write_text(traceback.format_exc())
        write_json(log.with_suffix('.json'),stage_failure(log,0,1))
        raise

if __name__=='__main__':raise SystemExit(main())
