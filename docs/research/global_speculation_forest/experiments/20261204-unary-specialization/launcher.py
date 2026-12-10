"""A800-only setup: finite CPU waiter, no model/environment transfer."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def main(revision):
    root = Path('/root/gs/forest-unary-specialization-'+revision[:7])
    root.mkdir()
    repo = root/'repo'
    subprocess.run(['git', 'clone', '--shared', '--no-checkout',
        '/root/gs/forest-steady-0b4ad20.retry1/repo', str(repo)], check=True)
    subprocess.run(['git', '-C', str(repo), 'fetch', '/root/gs/forest-unary-main.bundle', 'HEAD'], check=True)
    subprocess.run(['git', '-C', str(repo), 'checkout', '--detach', revision], check=True)
    actual = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
    assert actual == revision
    for name in ('loopspec', 'copyloop'):
        p = repo/'third_party'/name
        p.rmdir()
        p.symlink_to(Path('/root/gs/LoopSpec_runtime/third_party')/name)
    py = '/root/gs/LoopSpec_runtime/.venvs/loopspec/bin/python'
    env = dict(os.environ, PATH=str(Path(py).parent)+':/usr/local/cuda/bin:'+os.environ['PATH'],
        LD_LIBRARY_PATH='/usr/local/cuda-13.0/compat', XDG_CACHE_HOME='/root/gs/LoopSpec_runtime/cache',
        HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONPATH=str(repo/'tests')+':'+str(repo))
    with (root/'cpu-validation.log').open('w') as log:
        subprocess.run([py, '-m', 'unittest', 'test_recurrent_unary', 'test_recurrent_forest_unit_scores',
            'test_recurrent_forest_ouro_load', 'test_recurrent_packloop.PackLoopTests',
            'test_audit_forest_probe', '-q'], cwd=repo, env=dict(env, CUDA_VISIBLE_DEVICES=''),
            stdout=log, stderr=subprocess.STDOUT, check=True)
    cpu = (root/'cpu-validation.log').read_text()
    assert 'Ran 29 tests' in cpu and 'skipped=' not in cpu
    inputs = repo/'docs/research/global_speculation_forest/validation-prompts-v1.json'
    inputs_sha = hashlib.sha256(inputs.read_bytes()).hexdigest()
    assert inputs_sha == 'ead6cffbb65e2616f9357ebd4be5cf3a4cfc89abee406231be43f0b009d564bf'
    plan = dict(role='development_only_not_mixed64', common=dict(assets='/root/gs/LoopSpec_runtime',
        cohort='/root/gs/LoopSpec_runtime/data/loopspec_bench/cohort.json', inputs=str(inputs),
        huginn_backend_root='/root/gs/LoopSpec_runtime/local/huginn_backends/loopspec', model='ouro-1.4b',
        draft=1, tokens=128, canonical_free_slots=True,
        arms=['ar', 'loopcache1', 'ouro_readout_unit', 'ouro_unary_split', 'ouro_unary_packed',
              'loopspec_dual', 'loopfill16']), tasks=[dict(batch=64), dict(batch=1)],
        study_context='Implementation and layout controls for the existing unary argmax policy; not a new algorithm; no calibration')
    (root/'plan.json').write_text(json.dumps(plan, indent=2)+'\n')
    launch = dict(source_commit=revision, gpu=7,
        gpu_uuid='GPU-58be08bf-a633-ff91-026d-3b66305e451e',
        created=datetime.datetime.now(datetime.timezone.utc).isoformat(), remote_cpu_tests=29,
        cpu_validation_sha256=hashlib.sha256((root/'cpu-validation.log').read_bytes()).hexdigest(),
        formal_groups=0, development_tasks=2, timed_arms=14, inputs_sha256=inputs_sha,
        wait_for=dict(pid=3269974, root='/root/gs/huginn-middle12-remaining55-188c396',
            command_marker='/root/gs/huginn-middle12-remaining55-188c396/driver.py'),
        backup_prefix='http://10.0.255.254:4918/Storage(default)/MyData/LoopSpec_bench_20261203/backups/')
    (root/'launch.json').write_text(json.dumps(launch, indent=2)+'\n')
    directory = repo/'docs/research/global_speculation_forest/experiments/20261204-unary-specialization'
    shutil.copyfile(directory/'driver.py', root/'driver.py')
    shutil.copyfile(__file__, root/'launcher.py')
    policy = json.loads(Path('/root/gs/cluster-policy.json').read_text())
    assert policy['max_concurrent_gpus'] == 2 and policy['max_resident_gpus'] == 1
    previous = Path('/proc/3269974/cmdline')
    if previous.exists(): assert launch['wait_for']['command_marker'].encode() in previous.read_bytes()
    else:
        terminal = json.loads((Path(launch['wait_for']['root'])/'status.json').read_text())
        assert terminal['stage'] == 'complete' and terminal['accepted_groups'] == 64
    with (root/'worker.log').open('w') as log:
        p = subprocess.Popen([py, str(root/'driver.py'), str(root)], cwd=repo, env=env,
                             stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    (root/'worker.pid').write_text(str(p.pid)+'\n')
    print(json.dumps(dict(root=str(root), pid=p.pid, gpu=7, waits_for=3269974,
                         starts_without_gpu=True, timed_arms=14)), flush=True)


if __name__ == '__main__': main(sys.argv[1])
