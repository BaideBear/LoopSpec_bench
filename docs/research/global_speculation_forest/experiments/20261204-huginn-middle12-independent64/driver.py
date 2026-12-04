"""Finite immutable independent panel; never change the concurrent historical run."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import traceback
import urllib.request

from bench.common import digest
from bench.recurrent.forest_evaluation import unseal


def verify_cell(packet, job, launch):
    assert packet['code_commit'] == launch['code_commit']
    assert packet['gpu_uuid'] == launch['gpu_uuid']
    assert packet['original_frozen_sha256'] == launch['frozen_plan_sha256']
    assert packet['plan_sha256'] == launch['candidate_plan_sha256']
    assert digest(packet['cell']) == job['cell_sha256']
    assert len(packet['cases']) == job['groups']
    assert packet['tokens'] == 128 and packet['context'] == 2048 and packet['seed'] == 20261125
    assert packet['canonical_free_slots'] is True
    assert packet['timed_executions_per_successful_arm'] == 1
    assert set(packet['summary']['methods']) == set(launch['methods'])
    memory = packet['memory_configuration']
    assert memory['common_to_all_arms']
    assert memory['requested_mem_fraction_static'] == job['memory_fraction']
    assert memory['explicit_override'] == (job['memory_fraction'] is not None)
    accepted = all(m['matched_cases'] == job['groups'] for m in packet['summary']['methods'].values())
    assert packet['status'] == ('ok' if accepted else 'mismatch')
    return accepted


def main(root):
    root = Path(root)
    launch = json.loads((root/'launch.json').read_text())
    terminal = []
    policy_path = Path('/root/gs/cluster-policy.json')

    def save(stage, **extra):
        (root/'status.json').write_text(json.dumps(dict(
            stage=stage, pid=os.getpid(), updated=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            terminal=terminal, **extra), indent=2)+'\n')

    def backup(phase, cell=None):
        archive = root/(phase+'-evidence.tar.gz')
        with tarfile.open(archive, 'w:gz') as tar:
            for name in ('launch.json', 'status.json', 'cpu-validation.log', 'preflight.json',
                         'driver.py', 'launcher.py', 'source-equivalence.json', 'closure.json'):
                if (root/name).is_file(): tar.add(root/name, arcname=name)
            if phase == 'launch':
                tar.add(root/'repo/results/candidate-plan.json.gz', arcname='candidate-plan.json.gz')
            if cell is not None:
                if cell.exists(): tar.add(cell, arcname='cell/'+cell.name)
                for path in cell.parent.glob(cell.name+'.*'):
                    if path.is_file(): tar.add(path, arcname='cell/'+path.name)
            elif phase == 'terminal' and (root/'repo/results/frozen64').exists():
                tar.add(root/'repo/results/frozen64', arcname='receipts')
        raw = archive.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        url = launch['backup_prefix']+root.name+'-'+phase+'-evidence.tar.gz'
        op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with op.open(urllib.request.Request(url, data=raw, method='PUT'), timeout=45): pass
        with op.open(url, timeout=45) as response:
            back = hashlib.sha256(response.read()).hexdigest()
        assert back == sha
        (root/(phase+'-backup.json')).write_text(json.dumps(dict(
            url=url, bytes=len(raw), sha256=sha, readback_sha256=back, readback_verified=True), indent=2)+'\n')

    try:
        save('starting_original_independent64', remaining_groups=64)
        backup('launch')
        for job in launch['jobs']:
            out = Path(job['output'])
            path = out/'result.json.gz'
            reused = path.exists()
            save('reuse_terminal' if reused else 'actual_inference', batch=job['batch'],
                 remaining_groups=64-sum(t['groups'] for t in terminal))
            if reused:
                data = unseal(path)
                accepted = verify_cell(data, job, launch)
                rc = 0 if accepted else 1
            else:
                command = list(job['command'])
                if (out/'binding.json').exists() and '--resume' not in command: command.append('--resume')
                rc = subprocess.run(command, cwd=root/'repo').returncode
                data = unseal(path) if path.exists() else None
                accepted = verify_cell(data, job, launch) if data is not None else False
            stages = sorted(out.parent.glob(out.name+'.attempt-*.terminal.json'))
            raw = json.loads(stages[-1].read_text()) if stages else None
            terminal.append(dict(batch=job['batch'], returncode=rc, complete=path.exists(), accepted=accepted,
                groups=len(data['cases']) if data else 0,
                partial_complete_groups=len(list(out.glob('slot-*/complete.json.gz'))),
                reused_existing_terminal=reused,
                result_sha256=hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None,
                failure=raw['failure'] if raw else None, raw_terminal=raw))
            save('cell_terminal', batch=job['batch'], completed_groups=sum(t['groups'] for t in terminal))
            backup('cell-b'+str(job['batch']), out)
        save('complete' if all(t['accepted'] for t in terminal) else 'complete_with_failures',
             completed_groups=sum(t['groups'] for t in terminal),
             accepted_groups=sum(t['groups'] for t in terminal if t['accepted']))
        backup('terminal')
    except BaseException:
        failure = traceback.format_exc()
        (root/'failure.txt').write_text(failure)
        save('failed', exception=failure)
        try: backup('terminal')
        except Exception: traceback.print_exc()
        raise
    finally:
        policy = json.loads(policy_path.read_text())
        if policy.get('temporary_pid') == os.getpid():
            policy.update(temporary_pid=None, temporary_work_pid=None,
                          temporary_purpose='Finite middle12 independent64 ended; see terminal receipts')
            policy_path.write_text(json.dumps(policy, indent=2)+'\n')


if __name__ == '__main__': main(sys.argv[1])
