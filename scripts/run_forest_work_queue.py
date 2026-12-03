"""Run a frozen development queue in one actual inference process on one GPU.

The process holds its GPU lease across tasks for one model, including loading
and receipt validation. It does not run synthetic occupancy kernels or repeat
completed measurements. All queue timings remain development-only.
"""
import argparse
from contextlib import contextmanager, ExitStack
import gc
import json
import os
from pathlib import Path
import time
import traceback
from types import SimpleNamespace

from bench.common import ROOT, read_json, write_json
from bench.recurrent.matrix import sha256_file
from scripts import probe_forest
from scripts.audit_forest_probe import audit
from scripts.run_shared_a800_cell import lease_directory, lease_idle_gpu, stage_failure


class ResidentExecutor:
    """Retain a real, reusable model and its KV arena between actual jobs."""

    def __init__(self, factory):
        self.factory = factory
        self.executor = self.key = self.arena = self.execution = None

    def clear(self):
        if self.executor is not None:
            self.executor = None
            from sglang.srt.distributed.parallel_state import (
                destroy_model_parallel, destroy_distributed_environment,
            )
            destroy_model_parallel();destroy_distributed_environment()
            gc.collect()

    def __call__(self, args, plan, cell, arena):
        key = (str(args.assets.resolve()),args.model,str(args.huginn_backend_root),
               cell['target_depth'],tuple(cell['draft_depths']),cell['share_prompt_kv'],
               plan['context'],plan['seed'])
        if self.executor is not None and (self.executor.sequences
                or len(self.executor.free) != self.executor.capacity):
            raise ValueError('Previous real job did not release its request KV state')
        reuse = (self.executor is not None and key == self.key
                 and arena['rows'] <= self.arena['rows']
                 and arena['logical_slots'] <= self.arena['logical_slots'])
        if not reuse:
            self.clear()
            self.executor = self.factory(args,plan,cell,arena)
            self.key,self.arena = key,dict(arena)
        self.execution = dict(reused_model_and_arena=reuse,requested_arena=dict(arena),
                              physical_arena=dict(self.arena))
        return self.executor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpus', type=int, choices=range(8), nargs='+', required=True)
    parser.add_argument('--inbox', type=Path,
                        help='Stay as a real model worker and consume new frozen *.json plans from this directory')
    args = parser.parse_args()
    plan = read_json(args.plan)
    if plan.get('role') != 'development_only_not_mixed64' or not plan.get('tasks'):
        raise ValueError('Require an explicit, nonempty development plan')
    models = {dict(plan['common'],**task)['model'] for task in plan['tasks']}
    if len(models) != 1:
        raise ValueError('A persistent worker requires one model and one pinned backend; use separate model queues')
    if args.output.exists() or not args.output.resolve().is_relative_to(ROOT):
        raise ValueError('Require a new queue directory inside this checkout')
    args.output.mkdir(parents=True)
    if args.inbox is not None:
        args.inbox.mkdir(parents=True,exist_ok=True)
    state = dict(role=plan['role'],plan_sha256=sha256_file(args.plan),
                 worker_sha256=sha256_file(Path(__file__)),max_concurrent_gpus=1,
                 same_inference_process=True,pid=os.getpid(),stage='waiting_idle_gpu',terminal=[])
    status = args.output/'status.json'

    def save():
        state['updated'] = time.time()
        write_json(status,state)

    save()
    with lease_directory(args.output), ExitStack() as leases:
        selected = None
        while selected is None:
            for index in dict.fromkeys(args.gpus):
                try:
                    gpu, fd = leases.enter_context(lease_idle_gpu(index))
                except ValueError:
                    continue
                selected = index
                break
            if selected is None:
                time.sleep(3)
        state.update(gpu_index=selected,gpu_uuid=gpu,stage='starting_actual_inference');save()
        os.environ['CUDA_VISIBLE_DEVICES'] = gpu

        @contextmanager
        def owned_lease(index, **kwargs):
            # All tasks execute here, not in transient child CUDA processes.
            if index != selected or os.environ.get('CUDA_VISIBLE_DEVICES') != gpu:
                raise ValueError('Queue task changed its leased physical GPU')
            os.fstat(fd)  # The outer physical lease must still be open.
            yield gpu, fd

        original = probe_forest.lease_idle_gpu
        original_factory = probe_forest.create_executor
        resident = ResidentExecutor(original_factory)
        probe_forest.lease_idle_gpu = owned_lease
        probe_forest.create_executor = resident
        consumed = {args.plan.resolve()}
        pending = [(dict(plan['common'],**task),state['plan_sha256']) for task in plan['tasks']]
        try:
            number = 0
            while True:
                if not pending:
                    if args.inbox is None:
                        break
                    state.update(stage='ready_for_actual_work',model_resident=resident.executor is not None);save()
                    next_plan = next((p for p in sorted(args.inbox.glob('*.json'))
                                      if p.resolve() not in consumed),None)
                    if next_plan is None:
                        time.sleep(1)
                        continue
                    incoming = read_json(next_plan)
                    if (incoming.get('role') != 'development_only_not_mixed64'
                            or not incoming.get('tasks')):
                        raise ValueError('Inbox requires a frozen, nonempty development plan')
                    if {dict(incoming['common'],**t)['model'] for t in incoming['tasks']} != models:
                        raise ValueError('This resident service only accepts its pinned model')
                    pending.extend((dict(incoming['common'],**t),sha256_file(next_plan))
                                   for t in incoming['tasks'])
                    consumed.add(next_plan.resolve())
                task,job_plan_sha256 = pending.pop(0)
                options = dict(task)
                options.update(gpu=selected,output=args.output/f'{number:03d}.json.gz')
                for key in ('assets','cohort','inputs','huginn_backend_root'):
                    if options.get(key) is not None:
                        options[key] = Path(options[key])
                options.setdefault('huginn_backend_root',None)
                if (not options['arms'] or options['arms'][0]!='ar'
                        or len(set(options['arms']))!=len(options['arms']) or options['tokens']<2):
                    raise ValueError('Each task requires unique arms with shared AR first')
                state.update(stage=f'inference/{number}',task=task);save()
                probe_forest.run(SimpleNamespace(**options))
                receipt = read_json(options['output'])
                receipt['resident_worker'] = dict(resident.execution,worker_sha256=state['worker_sha256'],
                    plan_sha256=job_plan_sha256,pid=os.getpid(),role='resident_development_only_not_mixed64')
                write_json(options['output'],receipt)
                rows = audit(options['output'])
                state['terminal'].append(dict(task=number,model=options['model'],batch=options['batch'],
                    receipt=options['output'].name,verified_arms=len(rows),all_outputs_match_shared_ar=True))
                save()
                number += 1
            state['stage']='complete';save()
        except Exception:
            failure=args.output/'failure.txt';failure.write_text(traceback.format_exc())
            state.update(stage='failed',failure=stage_failure(failure,0,1));save()
            raise
        finally:
            probe_forest.lease_idle_gpu=original
            probe_forest.create_executor=original_factory
            resident.clear()


if __name__=='__main__':
    main()
