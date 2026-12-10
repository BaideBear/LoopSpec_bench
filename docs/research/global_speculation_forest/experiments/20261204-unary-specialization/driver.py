"""Finite real work on GPU7 after the historical64 job has fully exited."""
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time
import traceback
import urllib.request

from bench.common import read_json
from scripts.audit_forest_probe import audit


def main(root):
    root = Path(root)
    repo = root/'repo'
    launch = read_json(root/'launch.json')
    policy_path = Path('/root/gs/cluster-policy.json')
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    state = {}

    def save(stage, **extra):
        state.update(stage=stage, pid=os.getpid(),
                     updated=datetime.datetime.now(datetime.timezone.utc).isoformat(), **extra)
        (root/'status.json').write_text(json.dumps(state, indent=2)+'\n')

    def backup(phase):
        archive = root/(phase+'-evidence.tar.gz')
        with tarfile.open(archive, 'w:gz') as tar:
            for name in ('launch.json', 'plan.json', 'cpu-validation.log', 'driver.py', 'launcher.py',
                         'status.json', 'worker.log', 'failure.txt', 'comparison.json'):
                if (root/name).is_file(): tar.add(root/name, arcname=name)
            if phase == 'terminal' and (repo/'results/unary-specialization').exists():
                tar.add(repo/'results/unary-specialization', arcname='receipts')
        raw = archive.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        url = launch['backup_prefix']+root.name+'-'+phase+'-evidence.tar.gz'
        with opener.open(urllib.request.Request(url, data=raw, method='PUT'), timeout=45): pass
        with opener.open(url, timeout=45) as response:
            back = hashlib.sha256(response.read()).hexdigest()
        assert sha == back
        (root/(phase+'-backup.json')).write_text(json.dumps(dict(
            url=url, bytes=len(raw), sha256=sha, readback_sha256=back, readback_verified=True), indent=2)+'\n')

    try:
        previous = launch['wait_for']
        save('waiting_existing_actual_work', previous=previous, waiting_without_gpu=True)
        backup('launch')
        while True:
            cmd = Path('/proc')/str(previous['pid'])/'cmdline'
            if cmd.exists() and previous['command_marker'].encode() in cmd.read_bytes():
                time.sleep(3)
                continue
            old = Path(previous['root'])
            terminal = read_json(old/'status.json')
            proof = read_json(old/'terminal-backup.json')
            assert terminal['stage'] == 'complete' and terminal['accepted_groups'] == 64
            assert proof['readback_verified'] and proof['sha256'] == proof['readback_sha256']
            with Path('/root/gs/forest-policy.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                policy = read_json(policy_path)
                assert policy['max_concurrent_gpus'] == 2 and policy['max_resident_gpus'] == 1
                uuid = subprocess.check_output(['nvidia-smi', '-i', '7', '--query-gpu=uuid',
                                                '--format=csv,noheader'], text=True).strip()
                assert uuid == launch['gpu_uuid'] and uuid in policy['allowed_gpu_uuids']
                occupied = subprocess.check_output(['nvidia-smi', '-i', '7', '--query-compute-apps=pid',
                    '--format=csv,noheader,nounits'], text=True).split()
                if policy.get('active_work_pid') is None and not occupied:
                    policy.update(active_work_pid=os.getpid(),
                        selection='Finite actual Ouro unary implementation controls after historical64')
                    policy_path.write_text(json.dumps(policy, indent=2)+'\n')
                    break
            time.sleep(3)
        command = [sys.executable, '-u', '-m', 'scripts.run_forest_work_queue', '--plan', str(root/'plan.json'),
                   '--output', str(repo/'results/unary-specialization'), '--gpus', '7']
        save('actual_inference', command=command, waiting_without_gpu=False)
        result = subprocess.run(command, cwd=repo)
        queue = read_json(repo/'results/unary-specialization/status.json')
        good = result.returncode == 0 and queue['stage'] == 'complete' and len(queue['terminal']) == 2
        comparisons = []
        if good:
            for index, batch in enumerate((64, 1)):
                path = repo/f'results/unary-specialization/{index:03d}.json.gz'
                audit(path)
                p = read_json(path)
                assert p['code_commit'] == launch['source_commit'] and p['gpu_uuid'] == launch['gpu_uuid']
                assert p['batch'] == batch and p['inputs_sha256'] == launch['inputs_sha256']
                unit = p['arms']['ouro_readout_unit']['timing']
                for name in ('ouro_unary_split', 'ouro_unary_packed'):
                    timing = p['arms'][name]['timing']
                    comparisons.append(dict(batch=batch, arm=name, observed_work_matches_unit=all(
                        timing[k] == unit[k] for k in ('recurrent_forwards', 'loop_rows', 'loop_steps', 'decoded_tokens'))))
            (root/'comparison.json').write_text(json.dumps(comparisons, indent=2)+'\n')
        save('complete' if good else 'failed', returncode=result.returncode, queue=queue)
        backup('terminal')
        if not good: raise RuntimeError('Finite unary study failed; preserve raw stage and failure signal')
    except BaseException:
        failure = traceback.format_exc()
        (root/'failure.txt').write_text(failure)
        save('failed', exception=failure)
        try: backup('terminal')
        except Exception: traceback.print_exc()
        raise
    finally:
        with Path('/root/gs/forest-policy.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            policy = read_json(policy_path)
            if policy.get('active_work_pid') == os.getpid():
                policy.update(active_work_pid=None, selection='Finite unary study ended; see terminal evidence')
                policy_path.write_text(json.dumps(policy, indent=2)+'\n')


if __name__ == '__main__': main(sys.argv[1])
