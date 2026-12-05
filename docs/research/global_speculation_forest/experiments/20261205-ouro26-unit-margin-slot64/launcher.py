"""Prepare one B64 actual-slot arena variant; preserve the original KV rejection."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def main(revision, bundle):
    root = Path('/root/gs/forest-ouro26-unit-margin-slot64-'+revision[:7])
    root.mkdir()
    repo = root/'repo'
    subprocess.run(['git', 'clone', '--shared', '--no-checkout',
        '/root/gs/forest-ouro26-unit-margin-a40d457/repo', str(repo)], check=True)
    subprocess.run(['git', '-C', str(repo), 'fetch', bundle, 'HEAD'], check=True)
    subprocess.run(['git', '-C', str(repo), 'checkout', '--detach', revision], check=True)
    assert subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'],
        text=True).strip() == revision
    for name in ('loopspec', 'copyloop'):
        p = repo/'third_party'/name
        p.rmdir()
        p.symlink_to(Path('/root/gs/LoopSpec_runtime/third_party')/name)
    py = '/root/gs/LoopSpec_runtime/.venvs/loopspec/bin/python'
    env = dict(os.environ, PATH=str(Path(py).parent)+':/usr/local/cuda/bin:'+os.environ['PATH'],
        LD_LIBRARY_PATH='/usr/local/cuda-13.0/compat', XDG_CACHE_HOME='/root/gs/LoopSpec_runtime/cache',
        HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONPATH=str(repo/'tests')+':'+str(repo))
    tests = ['test_recurrent_forest_unit_incumbent', 'test_recurrent_forest_unit_scores', 'test_recurrent_forest_readout_bands', 'test_recurrent_forest_active_bands',
        'test_recurrent_forest_ouro_load', 'test_ouro_gap_controls', 'test_ouro_mid_controls',
        'test_recurrent_readout_gap', 'test_recurrent_unary']
    with (root/'cpu-validation.log').open('x') as log:
        subprocess.run([py, '-m', 'unittest', *tests, '-q'], cwd=repo,
            env=dict(env, CUDA_VISIBLE_DEVICES=''), stdout=log, stderr=subprocess.STDOUT, check=True)
    selection = {'ouro-1.4b':'load_joint16_ouro', 'ouro-2.6b':'load_joint16_ouro',
                 'huginn-3.5b':'load_single16_middle12_copy8_quiet_metadata'}
    (root/'candidate-selection.json').write_text(json.dumps(selection, indent=2)+'\n')
    frozen = repo/'docs/benchmarks/shared_a800_mixed64_20261202/frozen-plan.json.gz'
    plan = repo/'results/candidate-plan.json.gz'
    subprocess.run([py, '-m', 'scripts.plan_forest_mixed64', '--assets', '/root/gs/LoopSpec_runtime',
        '--cohort', '/root/gs/LoopSpec_runtime/data/loopspec_bench/cohort.json',
        '--mixed64-plan', str(frozen), '--candidates', str(root/'candidate-selection.json'),
        '--output', str(plan)], cwd=repo, env=env, check=True)
    evidence = repo/'docs/benchmarks/shared_a800_mixed64_20261202/evidence/a800-evidence-2026-12-03.tar.gz'
    jobs, preflights = [], []
    for batch in (64,):
        out = repo/f'results/controls/b{batch}'
        command = [py, '-u', '-m', 'scripts.run_ouro26_unit_margin_controls', '--assets',
            '/root/gs/LoopSpec_runtime', '--cohort',
            '/root/gs/LoopSpec_runtime/data/loopspec_bench/cohort.json',
            '--mixed64-plan', str(frozen), '--plan', str(plan), '--evidence', str(evidence),
            '--slot-arena', '--model', 'ouro-2.6b', '--batch', str(batch), '--gpu', '7', '--output', str(out)]
        subprocess.run(command+['--input-only'], cwd=repo,
            env=dict(env, CUDA_VISIBLE_DEVICES=''), check=True)
        preflight = out.with_name(out.name+'.input.json')
        record = json.loads(preflight.read_text())
        assert record['timed_arms'] == 15 and record['formal_groups'] == 0
        assert record['arena_scope'] == 'actual_original_slot0_all_arms'
        assert record['arena']['rows'] == 5120 and record['arena']['logical_slots'] == 16640
        preflights.append(record)
        jobs.append(dict(batch=batch, output=str(out), command=command, preflight=str(preflight),
            preflight_sha256=hashlib.sha256(preflight.read_bytes()).hexdigest()))
    launch = dict(code_commit=revision, gpu=7,
        gpu_uuid='GPU-58be08bf-a633-ff91-026d-3b66305e451e', model='ouro-2.6b', draft=1,
        workload='historical', formal_groups=0, development_groups=1, timed_arms=15,
        slot=0, batch_order=[64], original_frozen_sha256=hashlib.sha256(frozen.read_bytes()).hexdigest(),
        candidate_plan_sha256=hashlib.sha256(plan.read_bytes()).hexdigest(), jobs=jobs,
        backup_prefix='http://10.0.255.254:4918/Storage(default)/MyData/LoopSpec_bench_20261203/backups/')
    (root/'launch.json').write_text(json.dumps(launch, indent=2)+'\n')
    (root/'preflight.json').write_text(json.dumps(preflights, indent=2)+'\n')
    directory = repo/'docs/research/global_speculation_forest/experiments/20261205-ouro26-unit-margin-slot64'
    shutil.copyfile(directory/'driver.py', root/'driver.py')
    shutil.copyfile(__file__, root/'launcher.py')
    with (root/'worker.log').open('x') as log:
        worker = subprocess.Popen([py, str(root/'driver.py'), str(root)], cwd=repo, env=env,
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    (root/'worker.pid').write_text(str(worker.pid)+'\n')
    print(json.dumps(dict(root=str(root), pid=worker.pid, gpu=7, development_groups=1, timed_arms=15)))


if __name__ == '__main__':
    main(*sys.argv[1:])
