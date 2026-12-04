"""Wait for the existing GPU6 job, then run two finite development tasks."""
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

root = Path(sys.argv[1]); repo = root / 'repo'
py = '/root/gs/LoopSpec_runtime/.venvs/loopspec/bin/python'
policy_path = Path('/root/gs/cluster-policy.json')
launch = json.loads((root / 'launch.json').read_text())
state = {}
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def save(stage, **extra):
    state.update(stage=stage, pid=os.getpid(), updated=datetime.datetime.now(datetime.timezone.utc).isoformat(), **extra)
    (root / 'status.json').write_text(json.dumps(state, indent=2) + '\n')


def backup():
    archive = root / 'terminal-evidence.tar.gz'
    with tarfile.open(archive, 'w:gz') as tar:
        for name in ('launch.json', 'plan.json', 'cpu-validation.log', 'driver.py', 'launcher.py',
                     'status.json', 'worker.log', 'failure.txt'):
            if (root / name).is_file(): tar.add(root / name, arcname=name)
        out = repo / 'results/ambiguity-spare'
        if out.exists(): tar.add(out, arcname='receipts')
    raw = archive.read_bytes(); sha = hashlib.sha256(raw).hexdigest()
    url = launch['backup_prefix'] + root.name + '-terminal-evidence.tar.gz'
    with opener.open(urllib.request.Request(url, data=raw, method='PUT'), timeout=45): pass
    with opener.open(url, timeout=45) as response: back = hashlib.sha256(response.read()).hexdigest()
    assert back == sha
    (root / 'terminal-backup.json').write_text(json.dumps(dict(url=url, bytes=len(raw), sha256=sha,
        readback_sha256=back, readback_verified=True), indent=2) + '\n')


def claim_after_previous_job():
    previous = launch['wait_for']
    save('waiting_existing_actual_work', previous=previous, waiting_without_gpu=True)
    while True:
        cmdline = Path('/proc') / str(previous['pid']) / 'cmdline'
        if cmdline.exists() and previous['command_marker'].encode() in cmdline.read_bytes():
            time.sleep(3); continue
        with Path('/root/gs/forest-policy.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            policy = json.loads(policy_path.read_text())
            assert policy['max_concurrent_gpus'] == 2 and policy['max_resident_gpus'] == 1
            actual_uuid = subprocess.check_output(['nvidia-smi', '-i', '6', '--query-gpu=uuid', '--format=csv,noheader'], text=True).strip()
            assert actual_uuid == launch['gpu_uuid'] and actual_uuid in policy['allowed_gpu_uuids']
            assert 6 in policy['allowed_gpu_indices']
            occupied = subprocess.check_output(['nvidia-smi', '-i', '6', '--query-compute-apps=pid',
                                                '--format=csv,noheader,nounits'], text=True).split()
            if policy.get('temporary_pid') is None and not occupied:
                policy.update(temporary_pid=os.getpid(), temporary_work_pid=os.getpid(),
                              temporary_purpose='Finite Ouro ambiguity spare-budget development B32/B64')
                policy_path.write_text(json.dumps(policy, indent=2) + '\n')
                return
        time.sleep(3)


try:
    claim_after_previous_job()
    command = [py, '-u', '-m', 'scripts.run_forest_work_queue', '--plan', str(root / 'plan.json'),
               '--output', str(repo / 'results/ambiguity-spare'), '--gpus', '6']
    save('actual_inference', command=command, waiting_without_gpu=False)
    result = subprocess.run(command, cwd=repo)
    queue = json.loads((repo / 'results/ambiguity-spare/status.json').read_text())
    good = result.returncode == 0 and queue['stage'] == 'complete' and len(queue['terminal']) == 2
    save('complete' if good else 'failed', returncode=result.returncode, queue=queue)
    backup()
    if not good: raise RuntimeError('Finite ambiguity spare-budget study failed; original failure evidence preserved')
except BaseException:
    failure = traceback.format_exc(); (root / 'failure.txt').write_text(failure)
    save('failed', exception=failure)
    try: backup()
    except Exception: traceback.print_exc()
    raise
finally:
    with Path('/root/gs/forest-policy.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        policy = json.loads(policy_path.read_text())
        if policy.get('temporary_pid') == os.getpid():
            policy.update(temporary_pid=None, temporary_work_pid=None,
                          temporary_purpose='Finite ambiguity spare-budget study ended; see terminal receipts')
            policy_path.write_text(json.dumps(policy, indent=2) + '\n')
