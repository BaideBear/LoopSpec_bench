"""Four finite observed-slot controls after the existing GPU6 panel exits."""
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

from bench.common import digest, read_json
from bench.recurrent.forest_evaluation import unseal
from scripts.run_shared_a800_cell import stage_failure


def verify(packet, job, launch):
    header = unseal(Path(job['output'])/'binding.json')
    assert all(digest(packet[k]) == digest(v) for k,v in header.items())
    assert packet['code_commit'] == launch['code_commit']
    assert packet['gpu_uuid'] == launch['gpu_uuid']
    expected = read_json(job['preflight'])
    assert hashlib.sha256(Path(job['preflight']).read_bytes()).hexdigest() == job['preflight_sha256']
    assert all(digest(packet[k]) == digest(v) for k,v in expected.items() if k!='gpu_measurements')
    assert packet['formal_groups'] == 0 and packet['timed_executions_per_successful_arm'] == 1
    methods = [k for k in packet['profiles'] if k!='ar']
    assert len(methods) == 12 and len(packet['cases']) == 1
    summary = packet['summary']
    assert set(summary['methods']) == set(methods)
    assert all(m['matched_cases'] == 1 for m in summary['methods'].values())
    assert packet['status'] == 'ok' and not packet['interrupted_attempts']
    return summary


def main(root):
    root = Path(root)
    launch = read_json(root/'launch.json')
    policy_path = Path('/root/gs/cluster-policy.json')
    terminal = []
    def save(stage, **extra):
        (root/'status.json').write_text(json.dumps(dict(stage=stage,pid=os.getpid(),terminal=terminal,
            updated=datetime.datetime.now(datetime.timezone.utc).isoformat(),**extra),indent=2)+'\n')
    def backup(phase):
        archive = root/(phase+'-evidence.tar.gz')
        with tarfile.open(archive,'w:gz') as tar:
            for name in ('launch.json','preflight.json','cpu-validation.log','driver.py','launcher.py',
                         'status.json','predecessor-terminal.json','worker.log','failure.txt'):
                if (root/name).is_file(): tar.add(root/name,arcname=name)
            tar.add(root/'repo/results/candidate-plan.json.gz',arcname='candidate-plan.json.gz')
            tar.add(root/'repo/results/controls',arcname='controls')
        raw = archive.read_bytes();sha = hashlib.sha256(raw).hexdigest()
        url = launch['backup_prefix']+root.name+'-'+phase+'-evidence.tar.gz'
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(urllib.request.Request(url,data=raw,method='PUT'),timeout=45): pass
        with opener.open(url,timeout=45) as response: back=hashlib.sha256(response.read()).hexdigest()
        assert sha == back
        (root/(phase+'-backup.json')).write_text(json.dumps(dict(url=url,bytes=len(raw),sha256=sha,
            readback_sha256=back,readback_verified=True),indent=2)+'\n')
    try:
        previous=launch['wait_for']
        save('waiting_existing_actual_work',previous=previous,waiting_without_gpu=True)
        backup('launch')
        while True:
            cmd=Path('/proc')/str(previous['pid'])/'cmdline'
            if cmd.exists() and previous['command_marker'].encode() in cmd.read_bytes():
                time.sleep(3);continue
            old=Path(previous['root']);state=read_json(old/'status.json');proof=read_json(old/'terminal-backup.json')
            assert state['stage'] in ('complete','complete_with_failures','failed')
            assert proof['readback_verified'] and proof['sha256']==proof['readback_sha256']
            (root/'predecessor-terminal.json').write_text(json.dumps(dict(status=state,backup=proof),indent=2)+'\n')
            with Path('/root/gs/forest-policy.lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                policy=read_json(policy_path)
                assert policy['max_concurrent_gpus']==2 and policy['max_resident_gpus']==1
                uuid=subprocess.check_output(['nvidia-smi','-i','6','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
                assert uuid==launch['gpu_uuid'] and uuid in policy['allowed_gpu_uuids']
                occupied=subprocess.check_output(['nvidia-smi','-i','6','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).split()
                if policy.get('temporary_pid') is None and policy.get('temporary_work_pid') is None and not occupied:
                    policy.update(temporary_pid=os.getpid(),temporary_work_pid=os.getpid(),
                        temporary_purpose='Finite Ouro frozen middle-slot all-baseline controls')
                    policy_path.write_text(json.dumps(policy,indent=2)+'\n');break
            time.sleep(3)
        for job in launch['jobs']:
            out=Path(job['output']);result=out/'result.json.gz'
            # Do not turn a pre-existing terminal result into a second timing.
            if result.exists(): raise ValueError('Unexpected terminal control; preserve it and audit before resuming')
            log=out.with_name(out.name+'.log')
            save('actual_inference',batch=job['batch'],waiting_without_gpu=False)
            with log.open('x') as stream:
                process=subprocess.run(job['command'],cwd=root/'repo',stdout=stream,stderr=subprocess.STDOUT)
            packet=unseal(result) if result.exists() else None
            failure=None if packet is not None else stage_failure(log,0,process.returncode)
            accepted=False
            if packet is not None:
                verify(packet,job,launch);accepted=packet['status']=='ok'
            status=dict(batch=job['batch'],returncode=process.returncode,accepted=accepted,
                complete=result.exists(),failure=failure,result_sha256=hashlib.sha256(result.read_bytes()).hexdigest() if result.exists() else None,
                log_sha256=hashlib.sha256(log.read_bytes()).hexdigest())
            out.with_name(out.name+'.terminal.json').write_text(json.dumps(status,indent=2)+'\n')
            terminal.append(status);save('cell_terminal',batch=job['batch']);backup('cell-b'+str(job['batch']))
        save('complete' if all(r['accepted'] for r in terminal) else 'complete_with_failures',formal_groups=0,
            development_groups=4,planned_timed_arms=52)
        backup('terminal')
    except BaseException:
        error=traceback.format_exc();(root/'failure.txt').write_text(error);save('failed',exception=error)
        try: backup('terminal')
        except Exception: traceback.print_exc()
        raise
    finally:
        with Path('/root/gs/forest-policy.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX);policy=read_json(policy_path)
            if policy.get('temporary_pid')==os.getpid(): policy['temporary_pid']=None
            if policy.get('temporary_work_pid')==os.getpid(): policy['temporary_work_pid']=None
            policy_path.write_text(json.dumps(policy,indent=2)+'\n')


if __name__=='__main__': main(sys.argv[1])
