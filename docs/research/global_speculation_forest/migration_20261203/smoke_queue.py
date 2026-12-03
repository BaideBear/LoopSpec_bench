"""Destination-only relocation checks, capped by cluster policy; not mixed64."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

REPO = Path('/root/gs/LoopSpec_bench')
ASSETS = Path('/root/gs/LoopSpec_runtime')
OUT = REPO / 'results/migration-smoke-20261203'
sys.path.insert(0, str(REPO))
from scripts.run_shared_a800_cell import query_gpu, stage_failure
from scripts.audit_forest_probe import audit


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (OUT / 'status.json').exists():
            raise ValueError('Existing smoke queue evidence: inspect before starting another controller')
        policy = json.loads(Path('/root/gs/cluster-policy.json').read_text())
        limit = policy['max_concurrent_gpus']
        if type(limit) is not int or not 1 <= limit <= 2 or not policy['require_idle_and_lease']:
            raise ValueError('Expected explicit idle-only policy capped at two GPUs')
        pending = [('huginn-3.5b', 8, 'feedback4r816raw'),
                   ('ouro-1.4b', 1, 'feedback4r123zero'),
                   ('ouro-2.6b', 1, 'feedback4r123zero')]
        active, terminal = [], []
        env = dict(os.environ, LD_LIBRARY_PATH='/usr/local/cuda-13.0/compat',
                   XDG_CACHE_HOME=str(ASSETS / 'cache'), PYTHONUNBUFFERED='1',
                   PATH=str(ASSETS / '.venvs/loopspec/bin') + ':' + os.environ['PATH'])
        while pending or active:
            for task in active[:]:
                rc = task['process'].poll()
                if rc is None:
                    continue
                task['log_stream'].close()
                record = dict(model=task['model'], gpu=task['gpu'], exit_code=rc,
                              role='migration_smoke_only_not_mixed64',
                              failure=stage_failure(task['log'], 0, rc) if rc else None)
                if not rc:
                    try:
                        rows = audit(task['receipt'])
                        record.update(verified_arms=len(rows), all_outputs_match_shared_ar=True)
                    except Exception as error:
                        record['audit_error'] = repr(error)
                terminal.append(record)
                active.remove(task)
            for gpu in policy['allowed_gpu_indices']:
                if not pending or len(active) >= limit:
                    break
                if gpu in [task['gpu'] for task in active]:
                    continue
                uuid, memory, utilization = query_gpu(gpu)
                if uuid not in policy['allowed_gpu_uuids'] or memory not in (0, 1) or utilization:
                    continue
                model, draft, arm = pending.pop(0)
                receipt, log = OUT / (model + '.json.gz'), OUT / (model + '.log')
                command = [str(ASSETS / '.venvs/loopspec/bin/python'), '-m', 'scripts.probe_forest',
                           '--assets', str(ASSETS), '--cohort', str(ASSETS / 'data/loopspec_bench/cohort.json'),
                           '--inputs', str(REPO / 'docs/research/global_speculation_forest/development-prompts.json'),
                           '--output', str(receipt), '--gpu', str(gpu), '--model', model,
                           '--draft', str(draft), '--batch', '2', '--tokens', '16', '--arms', 'ar', arm]
                if model == 'huginn-3.5b':
                    command += ['--huginn-backend-root', str(ASSETS / 'local/huginn_backends/loopspec')]
                stream = log.open('x')
                process = subprocess.Popen(command, cwd=REPO, env=env, stdout=stream, stderr=subprocess.STDOUT)
                active.append(dict(model=model, gpu=gpu, receipt=receipt, log=log,
                                   process=process, log_stream=stream))
            state = dict(role='migration_smoke_only_not_mixed64', max_concurrent_gpus=limit,
                         stage='running' if active else ('waiting_idle_gpu' if pending else 'complete'),
                         pending=[task[0] for task in pending],
                         active=[dict(model=task['model'], gpu=task['gpu'], pid=task['process'].pid) for task in active],
                         terminal=terminal, updated=time.time())
            (OUT / 'status.json').write_text(json.dumps(state, indent=2) + '\n')
            if pending or active:
                time.sleep(15)


if __name__ == '__main__':
    main()
