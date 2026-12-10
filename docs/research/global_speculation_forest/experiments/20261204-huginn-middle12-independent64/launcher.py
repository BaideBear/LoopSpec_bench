"""Run on A800 only; source/model/environment stay on that server."""
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

ROOT = Path('/root/gs/huginn-middle12-independent64-42cadee')
SOURCE = Path('/root/gs/huginn-b64-memory94-42cadee')
HISTORICAL = Path('/root/gs/huginn-middle12-b8-188c396')
CLOSURE = Path('/root/gs/huginn-independent-high-07b66de')
REVISION = '42cadee0c60ddec7fa4d6b5ec756328befd36f70'
HISTORICAL_REVISION = '188c396876ef05730eeef8f74d0099b8b43d94e9'
GPU_UUID = 'GPU-8b283d72-0185-bffe-2f96-79fe5a3bbf5d'


def main():
    ROOT.mkdir()
    repo = ROOT/'repo'
    subprocess.run(['git', 'clone', '--shared', '--no-checkout', str(SOURCE/'repo'), str(repo)], check=True)
    subprocess.run(['git', '-C', str(repo), 'checkout', '--detach', REVISION], check=True)
    assert subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip() == REVISION
    for name in ('loopspec', 'copyloop'):
        path = repo/'third_party'/name
        path.rmdir()
        path.symlink_to(Path('/root/gs/LoopSpec_runtime/third_party')/name)
    # Computation and candidate selection must be byte-identical to the historical arm.
    tracked = subprocess.check_output(['git', '-C', str(repo), 'ls-tree', '-r', '--name-only', REVISION,
        'bench/recurrent', 'scripts/probe_forest.py', 'scripts/plan_forest_mixed64.py'], text=True).splitlines()
    same = {}
    for name in tracked:
        before = subprocess.check_output(['git', '-C', str(repo), 'show', HISTORICAL_REVISION+':'+name])
        after = (repo/name).read_bytes()
        assert before == after, name
        same[name] = hashlib.sha256(after).hexdigest()
    (ROOT/'source-equivalence.json').write_text(json.dumps(dict(
        historical_commit=HISTORICAL_REVISION, execution_commit=REVISION, identical_files=same,
        runner_difference='Common memory budget CLI and evidence; B64 uses .94 for every arm'), indent=2)+'\n')
    py = '/root/gs/LoopSpec_runtime/.venvs/loopspec/bin/python'
    env = dict(os.environ, PATH=str(Path(py).parent)+':/usr/local/cuda/bin:'+os.environ['PATH'],
        LD_LIBRARY_PATH='/usr/local/cuda-13.0/compat', XDG_CACHE_HOME='/root/gs/LoopSpec_runtime/cache',
        HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONPATH=str(repo/'tests')+':'+str(repo))
    with (ROOT/'cpu-validation.log').open('w') as log:
        subprocess.run([py, '-m', 'unittest', 'test_forest_mixed_execution', 'test_huginn_panel_compat',
            'test_forest_evaluation', 'test_plan_forest_mixed64',
            'test_recurrent_sglang_compact_kv.CompactLayoutTests',
            'test_huginn_middle_band', 'test_huginn_single_band', '-q'],
            cwd=repo, env=dict(env, CUDA_VISIBLE_DEVICES=''), stdout=log, stderr=subprocess.STDOUT, check=True)
    assert 'Ran 23 tests' in (ROOT/'cpu-validation.log').read_text()
    sys.path.insert(0, str(repo))
    from bench.common import digest
    from bench.recurrent.forest_evaluation import unseal
    from scripts.plan_forest_mixed64 import BASELINES
    from scripts.run_forest_mixed64 import select_cell
    plan = repo/'results/candidate-plan.json.gz'
    plan.parent.mkdir(parents=True)
    shutil.copyfile(HISTORICAL/'repo/results/candidate-plan.json.gz', plan)
    payload = json.loads(gzip.decompress(plan.read_bytes()))
    assert payload['candidates']['huginn-3.5b'] == 'load_single16_middle12_copy8_quiet_metadata'
    assert hashlib.sha256(plan.read_bytes()).hexdigest() == 'ab4d6796d281dbfe0206aa89be3ada56b1e5aed6ba84cd0b47f277cf45664ef4'
    frozen = repo/'docs/benchmarks/shared_a800_mixed64_20261202/frozen-plan.json.gz'
    evidence = CLOSURE/'repo/results/exact-input-closure.tar.gz'
    closure = json.loads((CLOSURE/'closure.json').read_text())
    assert hashlib.sha256(evidence.read_bytes()).hexdigest() == closure['output_sha256']
    shutil.copyfile(CLOSURE/'closure.json', ROOT/'closure.json')
    common = [py, '-u', '-m', 'scripts.run_forest_mixed64', '--assets', '/root/gs/LoopSpec_runtime',
        '--cohort', '/root/gs/LoopSpec_runtime/data/loopspec_bench/cohort.json', '--mixed64-plan', str(frozen),
        '--plan', str(plan), '--evidence', str(evidence), '--model', 'huginn-3.5b', '--draft', '8',
        '--workload', 'independent', '--gpu', '6', '--huginn-backend-root',
        '/root/gs/LoopSpec_runtime/local/huginn_backends/loopspec', '--canonical-free-slots']
    jobs, preflight = [], []
    for batch in (64, 32, 16, 8, 4, 2, 1):
        fraction = .94 if batch == 64 else None
        args = SimpleNamespace(plan=plan, assets=Path('/root/gs/LoopSpec_runtime'),
            cohort=Path('/root/gs/LoopSpec_runtime/data/loopspec_bench/cohort.json'), mixed64_plan=frozen,
            evidence=evidence, model='huginn-3.5b', draft=8, workload='independent', batch=batch,
            mem_fraction_static=fraction)
        _, cell, records, slots, values, provenance = select_cell(args)
        out = repo/f'results/frozen64/independent-d8-b{batch}'
        command = common+['--batch', str(batch)]
        if fraction is not None: command += ['--mem-fraction-static', str(fraction)]
        command += ['--output', str(out)]
        jobs.append(dict(batch=batch, groups=len(slots), cell_sha256=digest(cell),
                         memory_fraction=fraction, output=str(out), command=command))
        preflight.append(dict(batch=batch, groups=len(slots), slots_sha256=cell['slots_sha256'],
                              memory_fraction=fraction, packloop_sources=provenance))
    assert [j['groups'] for j in jobs] == [6, 9, 9, 10, 10, 10, 10]
    assert sum(j['groups'] for j in jobs) == 64
    launch = dict(code_commit=REVISION, candidate=payload['candidates']['huginn-3.5b'],
        gpu=6, gpu_uuid=GPU_UUID, frozen_plan_sha256=payload['mixed64_plan_sha256'],
        candidate_plan_sha256=hashlib.sha256(plan.read_bytes()).hexdigest(), planned_groups=64,
        timed_arms=704, methods=[*BASELINES, 'forest'], cpu_checks=23,
        evidence_archive_sha256=closure['output_sha256'],
        backup_prefix='http://10.0.255.254:4918/Storage(default)/MyData/LoopSpec_bench_20261203/backups/',
        interpretation='Frozen-input independent confirmation after historical tuning; previous candidate high tiers already observed, not a pristine blind test',
        jobs=jobs)
    shutil.copyfile(Path(__file__).with_name('middle12-independent-driver.py'), ROOT/'driver.py')
    spec = importlib.util.spec_from_file_location('checked_independent_driver', ROOT/'driver.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Qualify the validator on a real completed receipt, including the shared .94 budget.
    prior = unseal(SOURCE/'repo/results/frozen64/independent-d8-b64/result.json.gz')
    prior_launch = dict(launch, candidate_plan_sha256=prior['plan_sha256'])
    prior_job = dict(jobs[0], cell_sha256=digest(prior['cell']))
    assert module.verify_cell(prior, prior_job, prior_launch)
    for key in ('code_commit', 'gpu_uuid', 'candidate_plan_sha256'):
        try: module.verify_cell(prior, prior_job, dict(prior_launch, **{key: 'wrong'}))
        except AssertionError: pass
        else: raise AssertionError('Receipt validator accepted changed '+key)
    (ROOT/'preflight.json').write_text(json.dumps(dict(status='all_original_inputs_and_existing_costs_verified',
        cells=preflight, groups=64, validator_checked_real_receipt_and_rejected_wrong_source_gpu_plan=True), indent=2)+'\n')
    (ROOT/'launch.json').write_text(json.dumps(launch, indent=2)+'\n')
    shutil.copyfile(__file__, ROOT/'launcher.py')
    policy_path = Path('/root/gs/cluster-policy.json')
    policy = json.loads(policy_path.read_text())
    assert policy['max_concurrent_gpus'] == 2 and policy['max_resident_gpus'] == 1
    assert policy['temporary_pid'] is None and policy['temporary_work_pid'] is None
    active = policy['active_work_pid']
    assert active == 3269974
    assert b'huginn-middle12-remaining55-188c396/driver.py' in Path(f'/proc/{active}/cmdline').read_bytes()
    assert subprocess.check_output(['nvidia-smi', '-i', '6', '--query-gpu=uuid', '--format=csv,noheader'], text=True).strip() == GPU_UUID
    assert not subprocess.check_output(['nvidia-smi', '-i', '6', '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True).split()
    with (ROOT/'worker.log').open('w') as log:
        worker = subprocess.Popen([py, str(ROOT/'driver.py'), str(ROOT)], cwd=repo, env=env,
                                  stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    (ROOT/'worker.pid').write_text(str(worker.pid)+'\n')
    policy = json.loads(policy_path.read_text())
    assert policy['temporary_pid'] is None
    policy.update(temporary_pid=worker.pid, temporary_work_pid=worker.pid,
                  temporary_purpose='Actual middle12 independent original64; seven batches, shared AR, no calibration')
    policy_path.write_text(json.dumps(policy, indent=2)+'\n')
    print(json.dumps(dict(root=str(ROOT), pid=worker.pid, gpu=6, groups=64, timed_arms=704)), flush=True)


if __name__ == '__main__': main()
