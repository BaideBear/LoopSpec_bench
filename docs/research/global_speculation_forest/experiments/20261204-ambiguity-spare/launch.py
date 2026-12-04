"""Cluster-side preparation; code bundle only, no model or environment relay."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import urllib.request

p = argparse.ArgumentParser(); p.add_argument('--revision', required=True); p.add_argument('--bundle', required=True)
args = p.parse_args()
root = Path('/root/gs') / ('forest-ambiguity-spare-' + args.revision[:7]); root.mkdir()
repo = root / 'repo'; runtime = Path('/root/gs/LoopSpec_runtime')
subprocess.run(['git', 'clone', '--shared', '--no-checkout', '/root/gs/forest-steady-0b4ad20.retry1/repo', str(repo)], check=True)
subprocess.run(['git', '-C', str(repo), 'fetch', args.bundle, 'HEAD'], check=True)
subprocess.run(['git', '-C', str(repo), 'checkout', '--detach', args.revision], check=True)
revision = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
assert revision.startswith(args.revision)
for name in ('loopspec', 'copyloop'):
    path = repo / 'third_party' / name; path.rmdir(); path.symlink_to(runtime / 'third_party' / name)
py = str(runtime / '.venvs/loopspec/bin/python')
env = dict(os.environ, PATH=str(Path(py).parent) + ':/usr/local/cuda/bin:' + os.environ['PATH'],
           LD_LIBRARY_PATH='/usr/local/cuda-13.0/compat', XDG_CACHE_HOME=str(runtime / 'cache'),
           HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONPATH=str(repo / 'tests') + ':' + str(repo))
tests = ['test_recurrent_ambiguity', 'test_recurrent_forest_unit_scores', 'test_recurrent_forest_incumbent', 'test_recurrent_forest', 'test_recurrent_forest_pruning',
         'test_recurrent_forest_generation', 'test_recurrent_forest_conditional_feedback',
         'test_recurrent_forest_active_bands', 'test_forest_disabled_mode_compat',
         'test_recurrent_ouro.OuroExecutorTests', 'test_recurrent_forest_ouro_load',
         'test_forest_mixed_execution', 'test_plan_forest_mixed64']
with (root / 'cpu-validation.log').open('w') as log:
    subprocess.run([py, '-m', 'unittest', *tests, '-q'], cwd=repo, env=env,
                   stdout=log, stderr=subprocess.STDOUT, check=True)
assert 'Ran 77 tests' in (root / 'cpu-validation.log').read_text()
common = dict(assets=str(runtime), cohort=str(runtime / 'data/loopspec_bench/cohort.json'),
              inputs=str(repo / 'docs/research/global_speculation_forest/validation-prompts-v1.json'),
              huginn_backend_root=str(runtime / 'local/huginn_backends/loopspec'), model='ouro-1.4b',
              draft=1, tokens=128, canonical_free_slots=True,
              arms=['ar', 'loopcache1', 'ouro_readout_unit', 'ambiguity_zero3', 'ambiguity_local3', 'ambiguity_global3'])
plan = dict(role='development_only_not_mixed64', common=common, tasks=[dict(batch=32), dict(batch=64)],
            study_context='Reserve complete primary paths; optional invested ambiguities share spare 3A budget; zero-gate and independent controls; once per arm; no calibration')
(root / 'plan.json').write_text(json.dumps(plan, indent=2) + '\n')
launch = dict(source_commit=revision, gpu=6, gpu_uuid='GPU-8b283d72-0185-bffe-2f96-79fe5a3bbf5d',
              created=datetime.datetime.now(datetime.timezone.utc).isoformat(), remote_cpu_tests=77,
              cpu_validation_sha256=hashlib.sha256((root / 'cpu-validation.log').read_bytes()).hexdigest(),
              formal_groups=0, development_tasks=2, timed_arms=12,
              inputs_sha256=hashlib.sha256(Path(common['inputs']).read_bytes()).hexdigest(),
              wait_for=dict(pid=3299534, command_marker='/root/gs/forest-unit-readout-b8e8020/driver.py'),
              backup_prefix='http://10.0.255.254:4918/Storage(default)/MyData/LoopSpec_bench_20261203/backups/')
(root / 'launch.json').write_text(json.dumps(launch, indent=2) + '\n')
study = repo / 'docs/research/global_speculation_forest/experiments/20261204-ambiguity-spare'
shutil.copyfile(study / 'driver.py', root / 'driver.py'); shutil.copyfile(study / 'launch.py', root / 'launcher.py')
archive = root / 'launch-evidence.tar.gz'
with tarfile.open(archive, 'w:gz') as tar:
    for name in ('launch.json', 'plan.json', 'cpu-validation.log', 'driver.py', 'launcher.py'):
        tar.add(root / name, arcname=name)
raw = archive.read_bytes(); sha = hashlib.sha256(raw).hexdigest()
url = launch['backup_prefix'] + root.name + '-launch-evidence.tar.gz'
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
with opener.open(urllib.request.Request(url, data=raw, method='PUT'), timeout=45): pass
with opener.open(url, timeout=45) as response: back = hashlib.sha256(response.read()).hexdigest()
assert sha == back
(root / 'launch-backup.json').write_text(json.dumps(dict(url=url, bytes=len(raw), sha256=sha,
    readback_sha256=back, readback_verified=True), indent=2) + '\n')
with (root / 'worker.log').open('w') as log:
    worker = subprocess.Popen([py, str(root / 'driver.py'), str(root)], cwd=repo, env=env,
                              stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
(root / 'worker.pid').write_text(str(worker.pid) + '\n')
print(json.dumps(dict(root=str(root), pid=worker.pid, gpu=6, stage='waiting_existing_actual_work', formal_groups=0)))
