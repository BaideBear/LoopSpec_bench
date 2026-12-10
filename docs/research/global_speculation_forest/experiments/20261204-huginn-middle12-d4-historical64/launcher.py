"""A800-only frozen d4 setup; waits behind the finite GPU7 work."""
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

ROOT = Path('/root/gs/huginn-middle12-d4-historical64-42cadee')
SOURCE = Path('/root/gs/huginn-b64-memory94-42cadee')
HISTORICAL = Path('/root/gs/huginn-middle12-b8-188c396')
CLOSURE = Path('/root/gs/huginn-independent-high-07b66de')
REVISION = '42cadee0c60ddec7fa4d6b5ec756328befd36f70'
HISTORICAL_REVISION = '188c396876ef05730eeef8f74d0099b8b43d94e9'
GPU_UUID = 'GPU-58be08bf-a633-ff91-026d-3b66305e451e'


def main():
    ROOT.mkdir()
    repo = ROOT/'repo'
    subprocess.run(['git', 'clone', '--shared', '--no-checkout', str(SOURCE/'repo'), str(repo)], check=True)
    subprocess.run(['git', '-C', str(repo), 'checkout', '--detach', REVISION], check=True)
    assert subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip() == REVISION
    for name in ('loopspec', 'copyloop'):
        p = repo/'third_party'/name
        p.rmdir()
        p.symlink_to(Path('/root/gs/LoopSpec_runtime/third_party')/name)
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
        runner_difference='Memory budget CLI and evidence; this historical panel uses the common default'), indent=2)+'\n')
    py = '/root/gs/LoopSpec_runtime/.venvs/loopspec/bin/python'
    env = dict(os.environ, PATH=str(Path(py).parent)+':/usr/local/cuda/bin:'+os.environ['PATH'],
        LD_LIBRARY_PATH='/usr/local/cuda-13.0/compat', XDG_CACHE_HOME='/root/gs/LoopSpec_runtime/cache',
        HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONPATH=str(repo/'tests')+':'+str(repo))
    with (ROOT/'cpu-validation.log').open('w') as log:
        subprocess.run([py, '-m', 'unittest', 'test_forest_mixed_execution', 'test_huginn_panel_compat',
            'test_forest_evaluation', 'test_plan_forest_mixed64',
            'test_recurrent_sglang_compact_kv.CompactLayoutTests', 'test_huginn_middle_band',
            'test_huginn_single_band',
            'test_recurrent_sglang_huginn.HuginnTimelineTests.test_huginn_depth_four_dual_draft_rolls_back_coda_with_real_batch_geometry',
            '-q'], cwd=repo, env=dict(env, CUDA_VISIBLE_DEVICES=''),
            stdout=log, stderr=subprocess.STDOUT, check=True)
    cpu = (ROOT/'cpu-validation.log').read_text()
    assert 'Ran 24 tests' in cpu and 'skipped=' not in cpu
    sys.path.insert(0, str(repo))
    from bench.common import digest
    from bench.recurrent.forest_evaluation import unseal
    from scripts.plan_forest_mixed64 import BASELINES, arm_specs
    from scripts.run_forest_mixed64 import select_cell
    label = 'load_single16_middle12_copy8_quiet_metadata'
    assert digest(arm_specs('huginn-3.5b', 4, label)['forest']) == digest(arm_specs('huginn-3.5b', 8, label)['forest'])
    plan = repo/'results/candidate-plan.json.gz'
    plan.parent.mkdir(parents=True)
    shutil.copyfile(HISTORICAL/'repo/results/candidate-plan.json.gz', plan)
    payload = json.loads(gzip.decompress(plan.read_bytes()))
    assert payload['candidates']['huginn-3.5b'] == label
    assert hashlib.sha256(plan.read_bytes()).hexdigest() == 'ab4d6796d281dbfe0206aa89be3ada56b1e5aed6ba84cd0b47f277cf45664ef4'
    frozen = repo/'docs/benchmarks/shared_a800_mixed64_20261202/frozen-plan.json.gz'
    evidence = CLOSURE/'repo/results/exact-input-closure.tar.gz'
    closure = json.loads((CLOSURE/'closure.json').read_text())
    assert hashlib.sha256(evidence.read_bytes()).hexdigest() == closure['output_sha256']
    shutil.copyfile(CLOSURE/'closure.json', ROOT/'closure.json')
    shutil.copyfile('/root/gs/huginn-middle12-d4-preflight-42cadee.json', ROOT/'all-d4-input-preflight.json')
    common = [py, '-u', '-m', 'scripts.run_forest_mixed64', '--assets', '/root/gs/LoopSpec_runtime',
        '--cohort', '/root/gs/LoopSpec_runtime/data/loopspec_bench/cohort.json', '--mixed64-plan', str(frozen),
        '--plan', str(plan), '--evidence', str(evidence), '--model', 'huginn-3.5b', '--draft', '4',
        '--workload', 'historical', '--gpu', '7', '--huginn-backend-root',
        '/root/gs/LoopSpec_runtime/local/huginn_backends/loopspec', '--canonical-free-slots']
    jobs, preflight = [], []
    for batch in (64, 32, 16, 8, 4, 2, 1):
        args = SimpleNamespace(plan=plan, assets=Path('/root/gs/LoopSpec_runtime'),
            cohort=Path('/root/gs/LoopSpec_runtime/data/loopspec_bench/cohort.json'), mixed64_plan=frozen,
            evidence=evidence, model='huginn-3.5b', draft=4, workload='historical', batch=batch,
            mem_fraction_static=None, allow_huginn_b64_costs=batch == 32)
        _, cell, records, slots, values, provenance = select_cell(args)
        out = repo/f'results/frozen64/historical-d4-b{batch}'
        command = common+['--batch', str(batch)]
        if batch == 32: command += ['--allow-huginn-b64-costs']
        command += ['--output', str(out)]
        jobs.append(dict(batch=batch, groups=len(slots), cell_sha256=digest(cell),
                         memory_fraction=None, output=str(out), command=command))
        preflight.append(dict(batch=batch, groups=len(slots), slots_sha256=cell['slots_sha256'],
                              arena=cell['arena'], packloop_sources=provenance))
    assert [j['groups'] for j in jobs] == [9, 9, 9, 9, 9, 9, 10]
    assert sum(j['groups'] for j in jobs) == 64
    launch = dict(code_commit=REVISION, candidate=label, draft=4, workload='historical',
        gpu=7, gpu_uuid=GPU_UUID, frozen_plan_sha256=payload['mixed64_plan_sha256'],
        candidate_plan_sha256=hashlib.sha256(plan.read_bytes()).hexdigest(), planned_groups=64,
        timed_arms=704, methods=[*BASELINES, 'forest'], cpu_checks=24,
        evidence_archive_sha256=closure['output_sha256'],
        backup_prefix='http://10.0.255.254:4918/Storage(default)/MyData/LoopSpec_bench_20261203/backups/',
        interpretation='Same candidate frozen before observing this new d4 run; previous matrix is known, not a pristine blind test',
        wait_for=dict(pid=3332782, root='/root/gs/forest-unary-specialization-cfca957',
                      command_marker='/root/gs/forest-unary-specialization-cfca957/driver.py'), jobs=jobs)
    shutil.copyfile(Path(__file__).with_name('middle12-d4-historical-driver.py'), ROOT/'driver.py')
    spec = importlib.util.spec_from_file_location('checked_d4_driver', ROOT/'driver.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    prior = unseal(SOURCE/'repo/results/frozen64/independent-d8-b64/result.json.gz')
    prior_launch = dict(launch, candidate_plan_sha256=prior['plan_sha256'],
                       gpu_uuid=prior['gpu_uuid'], draft=8, workload='independent')
    prior_job = dict(jobs[0], cell_sha256=digest(prior['cell']), groups=6, memory_fraction=.94)
    assert module.verify_cell(prior, prior_job, prior_launch)
    for key, wrong in [('code_commit', 'wrong'), ('gpu_uuid', 'wrong'), ('candidate_plan_sha256', 'wrong'),
                       ('draft', 4), ('workload', 'historical')]:
        try: module.verify_cell(prior, prior_job, dict(prior_launch, **{key: wrong}))
        except AssertionError: pass
        else: raise AssertionError('Receipt validator accepted changed '+key)
    (ROOT/'preflight.json').write_text(json.dumps(dict(status='all_historical_original_inputs_and_existing_costs_verified',
        cells=preflight, groups=64, candidate_same_as_d8=True,
        validator_checked_real_receipt_and_rejected_wrong_source_gpu_plan_draft_workload=True), indent=2)+'\n')
    (ROOT/'launch.json').write_text(json.dumps(launch, indent=2)+'\n')
    shutil.copyfile(__file__, ROOT/'launcher.py')
    policy = json.loads(Path('/root/gs/cluster-policy.json').read_text())
    assert policy['max_concurrent_gpus'] == 2 and policy['max_resident_gpus'] == 1
    previous = Path('/proc/3332782/cmdline')
    if previous.exists(): assert launch['wait_for']['command_marker'].encode() in previous.read_bytes()
    else:
        terminal = json.loads((Path(launch['wait_for']['root'])/'status.json').read_text())
        assert terminal['stage'] in ('complete', 'failed')
    with (ROOT/'worker.log').open('w') as log:
        worker = subprocess.Popen([py, str(ROOT/'driver.py'), str(ROOT)], cwd=repo, env=env,
                                  stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    (ROOT/'worker.pid').write_text(str(worker.pid)+'\n')
    print(json.dumps(dict(root=str(ROOT), pid=worker.pid, gpu=7, groups=64, timed_arms=704,
                         waits_for=3332782, starts_without_gpu=True)), flush=True)


if __name__ == '__main__': main()
