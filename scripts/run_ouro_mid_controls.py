"""Observed frozen slot0: all nine baselines versus unary and wide controls.

Development screening only. Four middle batch tiers are not a new set of 64
executions, blind validation, or a full-panel SOTA result.
"""
import argparse
from copy import deepcopy
from importlib.metadata import version
import os
from pathlib import Path

from bench.common import ROOT, MODELS, digest, git_revision, project_path, read_json, write_json
from bench.recurrent import paired64
from bench.recurrent.benchmark import measure_fixed_arm, run_arm
from bench.recurrent.forest_costs import bind_costs
from bench.recurrent.forest_evaluation import execute_cell
from bench.recurrent.matrix import CONFIG, sha256_file
from bench.recurrent.packloop_calibrate import engine_identity
from bench.recurrent.runtime import Request
from scripts.plan_forest_mixed64 import BASELINES, ORIGINAL_FROZEN_SHA, cell_geometry
from scripts.probe_forest import ARMS, canonical_free_slot_placement
from scripts.run_forest_mixed64 import configure_execution, load_executor, select_cell
from scripts.run_shared_a800_cell import lease_directory, lease_idle_gpu


def profiles_for(cell):
    if (cell['model'] not in ('ouro-1.4b','ouro-2.6b') or cell['target_depth']!=4
            or cell['draft']!=1 or cell['workload']!='historical' or cell['batch'] not in (4,8,16,32)):
        raise ValueError('Use an original Ouro d1 historical B4/B8/B16/B32 cell')
    profiles = {name:deepcopy(cell['arms'][name]) for name in ('ar',*BASELINES)}
    for name, alias in (('forest_unit','ouro_readout_unit'),('forest_wide16q4','lowload_n16q4_ouro')):
        implementation, options, config = deepcopy(ARMS[alias])
        spec = deepcopy(cell['arms']['forest'])
        spec.update(implementation=implementation,alias=alias,config=config,loopfill=options,
                    quiet_window=1,atomic_cycles=False,bulk_execution=None,layout='decode')
        profiles[name] = spec
    profiles['linear_split'] = dict(implementation='ouro_unary_split',alias='ouro_unary_split',
        quiet_window=1,atomic_cycles=False,bulk_execution=None,layout='decode')
    for name in ('ar',*BASELINES):
        if digest(profiles[name])!=digest(cell['arms'][name]):
            raise ValueError('A middle-tier control cannot alter an original baseline')
    wide = profiles['forest_wide16q4']
    if (wide['config']['prune_nodes']!=16 or wide['loopfill']['suffix_budget']!=4
            or tuple(wide['config']['readout_depths'])!=(1,2,3) or wide['config']['share_readout_cache']):
        raise ValueError('Wide control must keep explicit Ouro N16/Q4/R1/R2/R3')
    return profiles


def control_arena(original, profiles, arena_forest, slots, records, *, slot_only=False):
    if type(slot_only) is not bool:
        raise ValueError('Single-slot arena must be an explicit boolean')
    geometry_specs = deepcopy(original['arms'])
    geometry_specs['forest'] = profiles[arena_forest]
    return cell_geometry(original['model'], 1, original['batch'],
        [slots[0]] if slot_only else slots, records, 128, False, geometry_specs)


def run(args, *, profiles_factory=profiles_for, arena_forest='forest_wide16q4',
        role='observed_frozen_midtiers_not_full64', kind='ouro-frozen-middle-controls-v1',
        scope='One already-observed original slot per middle B; no parameter search, full64 or SOTA verdict',
        definition_path=None):
    if args.output.exists() and not args.resume:
        raise ValueError('Keep completed controls; use a new immutable output or a valid resume')
    plan, original, records, slots, values, provenance = select_cell(args)
    profiles = profiles_factory(original)
    cell = deepcopy(original)
    slot_only = getattr(args, 'slot_arena', False)
    cell['arena'] = control_arena(original, profiles, arena_forest, slots, records, slot_only=slot_only)
    preflight = dict(role=role,formal_groups=0,
        original_frozen_sha256=ORIGINAL_FROZEN_SHA,candidate_plan_sha256=sha256_file(args.plan),
        model=cell['model'],draft=1,workload='historical',batch=cell['batch'],original_slot=0,
        samples=slots[0],input_sha256=[digest(records[k][0]) for k in slots[0]],profiles=profiles,
        original_arena=original['arena'],arena=cell['arena'],timed_arms=len(profiles),tokens=128,
        share_prompt_kv=False,canonical_free_slots=True,
        packloop_input_provenance=provenance,gpu_measurements=0)
    if slot_only:
        preflight['arena_scope'] = 'actual_original_slot0_all_arms'
        preflight['original_cell_slots_sha256'] = digest(slots)
    if definition_path is not None:
        preflight['control_definition_sha256']=sha256_file(definition_path)
    if args.input_only:
        # Lookup qualification is CPU-only; actual engine identity is checked
        # again after the measured worker loads the model.
        bind_costs(values,values['calibration']['identity'],cell,records,128,read_json(CONFIG),plan_sha=ORIGINAL_FROZEN_SHA)
        path=args.output.with_name(args.output.name+'.input.json')
        if path.exists(): raise ValueError('Keep the prior immutable input qualification')
        write_json(path,preflight)
        return 0
    if args.gpu is None: raise ValueError('A measured control needs one explicit GPU')
    manifest=read_json(args.assets/'models'/MODELS[cell['model']]/'benchmark_manifest.json')
    if manifest['manifest_sha256']!=cell['model_manifest_sha256'] or manifest.get('weights_verified') is not True:
        raise ValueError('Control model differs from the original frozen input manifest')
    with lease_directory(args.output.with_name(args.output.name+'.lease')), lease_idle_gpu(args.gpu,wait_seconds=60) as (gpu,_):
        os.environ['CUDA_VISIBLE_DEVICES']=gpu
        import torch
        if torch.cuda.device_count()!=1 or str(torch.cuda.get_device_properties(0).uuid)!=gpu.removeprefix('GPU-'):
            raise ValueError('Pin exactly the leased physical device')
        def progress(stage):
            write_json(args.output.with_name(args.output.name+'.progress.json'),dict(stage=stage,pid=os.getpid()))
            print('Ouro middle controls: '+stage,flush=True)
        progress('model_load')
        executor,backend_hash=load_executor(args,plan,cell)
        identity=engine_identity(executor,cell['model'],cell['model_manifest_sha256'],backend_hash)
        packloop,transfer=bind_costs(values,identity,cell,records,128,read_json(CONFIG),plan_sha=ORIGINAL_FROZEN_SHA)
        header=dict(preflight,kind=kind,gpu_uuid=gpu,code_commit=git_revision(ROOT),
            runtime={p:version(p) for p in ('torch','triton','sglang','transformers')},
            sources={str(p.relative_to(ROOT)):sha256_file(p) for p in sorted((ROOT/'bench/recurrent').glob('*.py'))},
            runner_sha256=sha256_file(Path(__file__)),seed=paired64.SEED,context=paired64.CONTEXT,
            timed_executions_per_successful_arm=1,packloop_costs=dict(provenance,**transfer),
            scope=scope)
        header.pop('gpu_measurements')
        def configure(name):
            spec=profiles[name]
            runtime=configure_execution(executor,cell,spec)
            return spec['implementation'],runtime,dict(loopfill=spec.get('loopfill'),forest=spec.get('config'),
                cyclic=spec.get('cyclic'),packloop=packloop,target_depth=4,
                native_gate_threshold=spec.get('native_gate_threshold'))
        warm=[Request(f'warmup/{i}',records[k][0],4) for i,k in enumerate(slots[0])]
        for name in profiles:
            progress('warmup/'+name);arm,runtime,options=configure(name)
            run_arm(runtime,warm,arm,1,trace_admissions=False,**options)
        def measure(requests,name):
            progress('measure/'+name);arm,runtime,options=configure(name)
            placement=canonical_free_slot_placement(executor)
            timing,sequences=measure_fixed_arm(runtime,requests,None,arm,1,torch.cuda.synchronize,
                torch.cuda.max_memory_allocated,torch.cuda.reset_peak_memory_stats,
                require_full_batch=True,formal=True,shared_ar_only=True,**options)
            timing['allocator_placement']=placement
            return timing,sequences
        result=execute_cell(args.output,header,[slots[0]],records,128,
            [k for k in profiles if k!='ar'],measure,share_prompt_kv=False,resume=args.resume)
        progress('complete')
        return 0 if result['status']=='ok' else 1


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('assets','cohort','mixed64-plan','plan','evidence'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--output',type=project_path,required=True)
    parser.add_argument('--model',choices=('ouro-1.4b','ouro-2.6b'),required=True)
    parser.add_argument('--batch',type=int,choices=(4,8,16,32),required=True)
    parser.add_argument('--gpu',type=int,choices=range(8))
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--input-only',action='store_true')
    args=parser.parse_args();args.draft=1;args.workload='historical';args.mem_fraction_static=None
    return run(args)


if __name__=='__main__': raise SystemExit(main())
