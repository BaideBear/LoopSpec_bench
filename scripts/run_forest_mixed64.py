"""Run one immutable candidate cell, all nine baselines and one shared SGLang AR."""
import argparse
from copy import deepcopy
from importlib.metadata import version
import os
from pathlib import Path
import subprocess
import sys

from bench.common import MODELS, ROOT, UPSTREAM, digest, git_revision, project_path, read_json, write_json
from bench.recurrent import paired64
from bench.recurrent.benchmark import measure_fixed_arm, run_arm
from bench.recurrent.forest_costs import comparison_inputs, bind_costs
from bench.recurrent.forest_evaluation import execute_cell
from bench.recurrent.matrix import CONFIG, sha256_file
from bench.recurrent.packloop_calibrate import engine_identity
from bench.recurrent.runtime import Request, Runtime
from scripts.plan_forest_mixed64 import BASELINES, ORIGINAL_FROZEN_SHA, build_plan
from scripts.probe_forest import canonical_free_slot_placement
from scripts.run_shared_a800_cell import lease_directory, lease_idle_gpu, stage_failure, verify_upstream


def sibling(path, suffix):
    return path.with_name(path.name + suffix)


def protected_execution_cell(cell, min_active):
    """Derive one complete treatment, preserving every original baseline/input."""
    if min_active != 64:
        raise ValueError("The qualified load policy is frozen at min_active=64")
    if (cell['model'], cell['draft'], cell['target_depth']) != ('huginn-3.5b', 8, 32):
        raise ValueError("Protected formal qualification is Huginn target32/d8 only")
    original = cell['arms']['forest']
    if original.get('alias') != 'load_single16_middle12_copy8_quiet_metadata':
        raise ValueError("Protected execution requires the original middle12 candidate")
    derived = deepcopy(cell)
    full = deepcopy(original)
    full['alias'] = 'same_residency_full'
    full['config']['allocation'] = 'independent'
    derived['arms']['forest_full'] = full
    candidate = deepcopy(full)
    candidate.update(alias='protected_direct_active64', implementation='forest_stage_budget',
        stage_budget=dict(rows_per_request=3, allocation='independent', priority='protected',
                          min_active=min_active, selection_backend='direct'))
    derived['arms']['forest'] = candidate
    derived['execution_derivation'] = dict(
        role='frozen_load_policy_with_same_residency_full_control',
        original_cell_sha256=digest(cell), original_candidate=original['alias'],
        treatment=candidate['alias'], protected_min_active=min_active,
        original_baselines_unchanged=True, original_inputs_unchanged=True,
        full_control='forest_full', no_new_calibration=True)
    return derived


def arm_options(cell, spec, packloop):
    return dict(loopfill=spec.get('loopfill'), forest=spec.get('config'),
                cyclic=spec.get('cyclic'), packloop=packloop, target_depth=cell['target_depth'],
                stage_budget=spec.get('stage_budget'))


def select_cell(args):
    plan = read_json(args.plan)
    if sha256_file(args.mixed64_plan) != ORIGINAL_FROZEN_SHA:
        raise ValueError('Use the original frozen64 input bytes')
    actual = build_plan(args.assets, args.cohort, (args.mixed64_plan, ORIGINAL_FROZEN_SHA), plan['candidates'])
    for key in ('kind', 'matrix_sha256', 'mixed64_plan_sha256', 'tokens', 'context', 'seed', 'cells',
                'timed_executions_per_arm_per_slot', 'total_cells', 'total_batch_groups'):
        if digest(actual[key]) != digest(plan[key]):
            raise ValueError(f'Candidate plan no longer matches frozen inputs/configuration: {key}')
    found = [c for c in plan['cells'] if (c['model'], c['draft'], c['workload'], c['batch']) ==
             (args.model, args.draft, args.workload, args.batch)]
    if len(found) != 1:
        raise ValueError('Expected exactly one original mixed64 cell')
    cell = found[0]
    memory_fraction(args,cell)  # Reject invalid budgets before GPU admission.
    matrix = read_json(CONFIG)
    records, cases = paired64.load_cases(matrix, args.assets,
        args.cohort if args.workload == 'independent' else None, args.model, args.workload, args.batch)
    slots = paired64.frozen_slots((args.mixed64_plan, ORIGINAL_FROZEN_SHA), matrix,
                                 args.model, args.workload, args.batch, records, cases)
    source_cell=None
    if getattr(args,'allow_huginn_b64_costs',False):
        if cell['model']!='huginn-3.5b' or cell['batch']!=32 or cell['workload'] not in ('historical','independent'):
            raise ValueError('B64 cost borrowing is restricted to Huginn B32 with verified input coverage')
        source_cell,=[c for c in plan['cells'] if (c['model'],c['draft'],c['workload'],c['batch'])==
            (cell['model'],cell['draft'],cell['workload'],64)]
    if getattr(args,'allow_ouro26_batch_estimates',False):
        if source_cell is not None or cell['model']!='ouro-2.6b' or cell['batch'] not in (32,64):
            raise ValueError('Explicit batch estimates are restricted to Ouro-2.6B B32/B64')
        from bench.recurrent.forest_cost_extrapolation import comparison_estimated_inputs
        source_key = (16,'historical') if cell['draft']==1 else (32,'independent')
        cost_source,=[c for c in plan['cells'] if (c['model'],c['draft'],c['batch'],c['workload'])==
                     (cell['model'],cell['draft'],*source_key)]
        values,provenance = comparison_estimated_inputs(args.evidence,cell,cost_source)
    else:
        values, provenance = comparison_inputs(args.evidence,cell,source_cell=source_cell,records=records,tokens=plan['tokens'])
    return plan, cell, records, slots, values, provenance


def memory_fraction(args,cell):
    value=getattr(args,'mem_fraction_static',None)
    if value is not None:
        if type(value) not in (int,float) or not 0<value<1:
            raise ValueError('Explicit SGLang memory fraction must be finite and strictly between zero and one')
        return float(value)
    return .92 if (cell['model'],cell['batch'],cell['workload'])==('huginn-3.5b',64,'independent') else None


def load_executor(args, plan, cell):
    """Keep the same seed/context and allocate only required stored coda banks."""
    geometry=cell['arena']
    path=args.assets/'models'/MODELS[cell['model']]
    options=dict(deterministic=True,native_packloop=True,seed=plan['seed'],context=plan['context'])
    fraction=memory_fraction(args,cell)
    if fraction is not None:options['mem_fraction_static']=fraction
    backend_hash=None
    if cell['model']=='huginn-3.5b':
        from bench.recurrent.sglang_huginn import load_sglang_huginn, verify_huginn_backend
        pins=verify_upstream(True)
        backend_hash=verify_huginn_backend(args.huginn_backend_root,
            loopspec_commit=pins['loopspec'],copyloop_commit=pins['copyloop'])
        options.update(coda_depths=geometry['stored_readout_depths'],compact_kv=True,
                       share_prompt_kv=cell['share_prompt_kv'])
        backend=args.huginn_backend_root.resolve()
        load=load_sglang_huginn
    else:
        from bench.recurrent.sglang_ouro import load_sglang_ouro
        verify_upstream(False)
        backend=UPSTREAM['loopspec']
        load=load_sglang_ouro
    sys.path.insert(0,str(backend))
    try:
        return load(path,cell['target_depth'],geometry['logical_slots'],geometry['rows'],**options),backend_hash
    finally:
        sys.path.pop(0)


def configure_execution(executor, cell, spec):
    """Apply the plan's real common optimization, never just its metadata label."""
    huginn=cell['model']=='huginn-3.5b'
    if not huginn and (spec['bulk_execution'] is not None or spec['atomic_cycles'] or spec['quiet_window']!=1):
        raise ValueError('Ouro does not support the Huginn bulk execution modes')
    if huginn:
        executor.use_quiet_execution(spec['bulk_execution'])
    return Runtime(executor,cell['batch'],cell['arena']['rows'],
                   quiet_window=spec['quiet_window'],atomic_cycles=spec['atomic_cycles'])


def worker(args):
    plan, cell, records, slots, values, provenance = select_cell(args)
    if getattr(args, 'protected_min_active', None) is not None:
        cell = protected_execution_cell(cell, args.protected_min_active)
    import torch
    if torch.cuda.device_count() != 1:
        raise ValueError('Pin one leased physical device')
    device = torch.cuda.get_device_properties(0)
    if str(device.uuid) != args.gpu_uuid.removeprefix('GPU-'):
        raise ValueError('Worker device differs from the leased GPU')
    def progress(stage):
        print(f'Forest mixed64 stage: {stage}', flush=True)
        write_json(sibling(args.output, '.progress.json'), dict(stage=stage, pid=os.getpid()))
    progress('model_load')
    executor, backend_hash = load_executor(args,plan,cell)
    progress('bind_existing_packloop_inputs')
    identity = engine_identity(executor, cell['model'], cell['model_manifest_sha256'], backend_hash)
    packloop, transfer = bind_costs(values, identity, cell, records, plan['tokens'], read_json(CONFIG),
                                    plan_sha=ORIGINAL_FROZEN_SHA,
                                    allow_h800_transfer=getattr(args, 'allow_h800_cost_transfer', False))
    methods = [*BASELINES, *(['forest_full'] if 'execution_derivation' in cell else []), 'forest']
    header = dict(kind='forest-frozen-mixed64-cell-v1', plan_sha256=sha256_file(args.plan), cell=cell,
        tokens=plan['tokens'], context=plan['context'], seed=plan['seed'], gpu_uuid=args.gpu_uuid,
        code_commit=git_revision(ROOT), runtime={p: version(p) for p in ('torch', 'triton', 'sglang', 'transformers')},
        sources={str(p.relative_to(ROOT)): sha256_file(p) for p in sorted((ROOT / 'bench/recurrent').glob('*.py'))},
        runner_sha256=sha256_file(Path(__file__)), original_frozen_sha256=ORIGINAL_FROZEN_SHA,
        packloop_costs=dict(provenance, **transfer), reference='same_gpu_sglang_ar',
        canonical_free_slots=args.canonical_free_slots,
        timed_executions_per_successful_arm=1, original_inputs_unchanged=True,
        memory_configuration=dict(requested_mem_fraction_static=memory_fraction(args,cell),
            actual_mem_fraction_static=getattr(executor.bridge.runner,'mem_fraction_static',None),
            explicit_override=getattr(args,'mem_fraction_static',None) is not None,common_to_all_arms=True),
        scope='Frozen candidate measurement; transferred PackLoop scheduling costs remain approximate')
    def configure(name):
        spec = cell['arms'][name]
        runtime = configure_execution(executor,cell,spec)
        options = arm_options(cell, spec, packloop)
        return spec['implementation'], runtime, options
    progress('warmup')
    warm = [Request(f'warmup/{i}', records[k][0], 4) for i, k in enumerate(slots[0])]
    for name in ('ar', *methods):
        arm, runtime, options = configure(name)
        run_arm(runtime, warm, arm, cell['draft'], trace_admissions=False, **options)
    torch.cuda.synchronize()
    def measure(requests, name):
        arm, runtime, options = configure(name)
        progress(f'measure/{requests[0].request_id.split("/")[0]}/{name}')
        before = dict(executor.readout_work) if hasattr(executor, 'readout_work') else None
        cost_lookups = {k:(c.measured_lookups,c.estimated_lookups) for k,c in packloop['costs'].items()
                        if hasattr(c,'estimated_lookups')}
        placement = canonical_free_slot_placement(executor) if args.canonical_free_slots else None
        timing, ids = measure_fixed_arm(runtime, requests, None, arm, cell['draft'], torch.cuda.synchronize,
            torch.cuda.max_memory_allocated, torch.cuda.reset_peak_memory_stats,
            require_full_batch=True, formal=True, shared_ar_only=True, **options)
        if before is not None:
            timing['physical_readout'] = {k: executor.readout_work[k] - v for k, v in before.items()}
        if placement is not None:
            timing['allocator_placement'] = placement
        if cost_lookups:
            timing['scheduling_input_lookup_counts'] = {k:dict(
                measured=c.measured_lookups-cost_lookups[k][0],estimated=c.estimated_lookups-cost_lookups[k][1])
                for k,c in packloop['costs'].items()}
        return timing, ids
    result = execute_cell(args.output, header, slots, records, plan['tokens'], methods, measure,
                          share_prompt_kv=cell['share_prompt_kv'], resume=args.resume)
    progress('complete')
    return 0 if result['status'] == 'ok' else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('assets', 'cohort', 'mixed64-plan', 'plan', 'evidence'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--output', type=project_path, required=True)
    parser.add_argument('--model', choices=tuple(MODELS), required=True)
    parser.add_argument('--draft', type=int, choices=(1, 2, 4, 8), required=True)
    parser.add_argument('--workload', choices=('historical', 'independent'), required=True)
    parser.add_argument('--batch', type=int, choices=(1, 2, 4, 8, 16, 32, 64), required=True)
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--allow-h800-cost-transfer', action='store_true',
                        help='Explicitly reuse unchanged Huginn A800 costs on H800 PCIe; no new calibration')
    parser.add_argument('--mem-fraction-static',type=float,
                        help='Explicit common SGLang memory budget; preserves planned KV slots and rows')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--canonical-free-slots', action='store_true',
                        help='Normalize only the idle logical KV free-list order before each timed arm')
    parser.add_argument('--allow-huginn-b64-costs',action='store_true',
                        help='For missing Huginn B32 costs, disclose B64 reuse only after input-domain containment checks')
    parser.add_argument('--allow-ouro26-batch-estimates',action='store_true',
                        help='For missing Ouro-2.6B B32/B64 costs, explicitly estimate only the batch axis from original FP16 tables')
    parser.add_argument('--protected-min-active', type=int, choices=(64,),
                        help='Huginn d8 protected direct policy plus same-residency full control')
    parser.add_argument('--huginn-backend-root', type=Path, default=ROOT / 'local/huginn_backends/loopspec')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--gpu-uuid', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        return worker(args)
    if (args.output / 'result.json.gz').exists():
        parser.error('This cell is already terminal; keep its evidence')
    if (args.output / 'binding.json').exists() != args.resume:
        parser.error('Use --resume only for an interrupted cell with an existing binding')
    _, selected, *_ = select_cell(args)  # Verify dependencies before GPU admission; no calibration.
    if args.protected_min_active is not None:
        protected_execution_cell(selected, args.protected_min_active)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with lease_directory(sibling(args.output, '.lease')), lease_idle_gpu(args.gpu, wait_seconds=60) as (gpu, fd):
        logs = sorted(args.output.parent.glob(args.output.name + '.attempt-*.log'))
        log = sibling(args.output, f'.attempt-{len(logs):03d}.log')
        command = [sys.executable, '-u', '-m', 'scripts.run_forest_mixed64', *sys.argv[1:], '--worker', '--gpu-uuid', gpu]
        with log.open('x') as stream:
            process = subprocess.run(command, env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu),
                                     stdout=stream, stderr=subprocess.STDOUT, pass_fds=(fd,))
        status = dict(returncode=process.returncode, gpu_uuid=gpu, log=log.name, log_sha256=sha256_file(log),
                      failure=stage_failure(log, 0, process.returncode) if process.returncode not in (0, 1) else None)
        # Exit 1 can be a valid token-mismatch receipt or an uncaught exception.
        if process.returncode == 1 and not (args.output / 'result.json.gz').exists():
            status['failure'] = stage_failure(log, 0, 1)
        write_json(log.with_suffix('.terminal.json'), status)
        print(status, flush=True)
        return process.returncode


if __name__ == '__main__':
    raise SystemExit(main())
