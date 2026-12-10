"""Finite resident-GPU queue with original terminal and direct GET backup receipts."""
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import traceback
import urllib.request

from bench.common import digest, read_json
from bench.recurrent.forest_evaluation import unseal
from scripts.run_shared_a800_cell import stage_failure


def main(root):
    root = Path(root)
    launch = read_json(root/'launch.json')
    policy_path = Path('/root/gs/cluster-policy.json')
    terminal = []

    def save(stage, **extra):
        (root/'status.json').write_text(json.dumps(dict(stage=stage, pid=os.getpid(),
            terminal=terminal, updated=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            **extra), indent=2)+'\n')

    def backup(phase):
        archive = root/(phase+'-evidence.tar.gz')
        with tarfile.open(archive, 'w:gz') as tar:
            for name in ('launch.json', 'preflight.json', 'cpu-validation.log', 'driver.py',
                         'launcher.py', 'status.json', 'worker.log', 'failure.txt'):
                if (root/name).is_file():
                    tar.add(root/name, arcname=name)
            tar.add(root/'repo/results/candidate-plan.json.gz', arcname='candidate-plan.json.gz')
            tar.add(root/'repo/results/controls', arcname='controls')
        raw = archive.read_bytes()
        checksum = hashlib.sha256(raw).hexdigest()
        url = launch['backup_prefix']+root.name+'-'+phase+'-evidence.tar.gz'
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(urllib.request.Request(url, data=raw, method='PUT'), timeout=45):
            pass
        with opener.open(url, timeout=45) as response:
            back = hashlib.sha256(response.read()).hexdigest()
        assert back == checksum
        (root/(phase+'-backup.json')).write_text(json.dumps(dict(url=url, bytes=len(raw),
            sha256=checksum, readback_sha256=back, readback_verified=True), indent=2)+'\n')

    try:
        with Path('/root/gs/forest-policy.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            policy = read_json(policy_path)
            assert policy['max_concurrent_gpus'] == 2 and policy['max_resident_gpus'] == 1
            assert policy['resident_gpu_index'] == launch['gpu'] == 7
            assert launch['gpu_uuid'] in policy['allowed_gpu_uuids']
            for key in ('active_work_pid', 'temporary_pid', 'temporary_work_pid'):
                pid = policy.get(key)
                if pid and (Path('/proc')/str(pid)/'cmdline').exists():
                    raise ValueError('Another recorded work process is live; do not replace its claim')
            policy.update(active_work_pid=os.getpid(), selection='Finite Ouro-2.6B B64 actual-slot common-arena qualification')
            policy_path.write_text(json.dumps(policy, indent=2)+'\n')
        save('prepared', formal_groups=0)
        backup('launch')
        for job in launch['jobs']:
            out = Path(job['output'])
            result = out/'result.json.gz'
            if result.exists():
                raise ValueError('Preserve the existing terminal result; do not time it again')
            log = out.with_name(out.name+'.log')
            save('actual_inference', batch=job['batch'])
            with log.open('x') as stream:
                process = subprocess.run(job['command'], cwd=root/'repo',
                    stdout=stream, stderr=subprocess.STDOUT)
            packet = unseal(result) if result.exists() else None
            accepted = False
            if packet is not None:
                binding = unseal(out/'binding.json')
                assert all(digest(packet[k]) == digest(v) for k, v in binding.items())
                expected = read_json(job['preflight'])
                assert hashlib.sha256(Path(job['preflight']).read_bytes()).hexdigest() == job['preflight_sha256']
                assert all(digest(packet[k]) == digest(v) for k, v in expected.items() if k != 'gpu_measurements')
                assert packet['code_commit'] == launch['code_commit']
                assert packet['gpu_uuid'] == launch['gpu_uuid']
                assert len(packet['summary']['methods']) == 14 and len(packet['cases']) == 1
                assert not packet['interrupted_attempts']
                accepted = process.returncode == 0 and packet['status'] == 'ok' and all(
                    m['matched_cases'] == 1 for m in packet['summary']['methods'].values())
            status = dict(batch=job['batch'], returncode=process.returncode, accepted=accepted,
                complete=result.exists(), failure=None if packet is not None else stage_failure(log, 0, process.returncode),
                result_sha256=hashlib.sha256(result.read_bytes()).hexdigest() if result.exists() else None,
                log_sha256=hashlib.sha256(log.read_bytes()).hexdigest())
            out.with_name(out.name+'.terminal.json').write_text(json.dumps(status, indent=2)+'\n')
            terminal.append(status)
            save('cell_terminal', batch=job['batch'])
            backup('cell-b'+str(job['batch']))
        save('complete' if all(r['accepted'] for r in terminal) else 'complete_with_failures',
            formal_groups=0, development_groups=1, planned_timed_arms=15)
        backup('terminal')
    except BaseException:
        error = traceback.format_exc()
        (root/'failure.txt').write_text(error)
        save('failed', exception=error)
        try:
            backup('terminal')
        except Exception:
            traceback.print_exc()
        raise
    finally:
        with Path('/root/gs/forest-policy.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            policy = read_json(policy_path)
            if policy.get('active_work_pid') == os.getpid():
                policy['active_work_pid'] = None
            policy_path.write_text(json.dumps(policy, indent=2)+'\n')


if __name__ == '__main__':
    main(sys.argv[1])
