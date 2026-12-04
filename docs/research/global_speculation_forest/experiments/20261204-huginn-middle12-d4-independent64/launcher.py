"""Freeze the last Huginn panel; reuse existing costs without calibration."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace


def main(revision):
    root = Path('/root/gs/huginn-middle12-d4-independent64-'+revision[:7])
    root.mkdir()
    repo = root/'repo'
    subprocess.run(['git', 'clone', '--shared', '--no-checkout',
        '/root/gs/forest-steady-0b4ad20.retry1/repo', str(repo)], check=True)
    subprocess.run(['git', '-C', str(repo), 'fetch', '/root/gs/forest-cost-domain-main.bundle', 'HEAD'], check=True)
    subprocess.run(['git', '-C', str(repo), 'checkout', '--detach', revision], check=True)
    assert subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip() == revision
    for name in ('loopspec', 'copyloop'):
        p = repo/'third_party'/name
        p.rmdir()
        p.symlink_to(Path('/root/gs/LoopSpec_runtime/third_party')/name)
    kernels = {}
    for path in ('runtime.py', 'policies.py', 'sglang_huginn.py', 'sglang_ouro.py', 'loopspec.py',
                 'copyloop.py', 'loopcache.py', 'sglang_native_packloop.py', 'sglang_native_packloop_kernel.py'):
        name = 'bench/recurrent/'+path
        raw = (repo/name).read_bytes()
        assert raw == subprocess.check_output(['git', '-C', str(repo), 'show', '42cadee:'+name]), name
        kernels[name] = hashlib.sha256(raw).hexdigest()
    (root/'source-equivalence.json').write_text(json.dumps(dict(
        execution_commit=revision, unchanged_kernel_and_runtime_sha256=kernels,
        forest_check='Independent old-controller trace regression for both N16/N3 and N16/N12/N3, all later switches neutral',
        plan='New plan bytes include explicit neutral research fields; original input hash unchanged'), indent=2)+'\n')
    py = '/root/gs/LoopSpec_runtime/.venvs/loopspec/bin/python'
    env = dict(os.environ, PATH=str(Path(py).parent)+':/usr/local/cuda/bin:'+os.environ['PATH'],
        LD_LIBRARY_PATH='/usr/local/cuda-13.0/compat', XDG_CACHE_HOME='/root/gs/LoopSpec_runtime/cache',
        HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONPATH=str(repo/'tests')+':'+str(repo))
    tests = ['test_forest_cost_independent_borrow','test_forest_costs','test_forest_cost_closure',
        'test_forest_mixed_execution','test_plan_forest_mixed64','test_huginn_panel_compat','test_forest_evaluation',
        'test_recurrent_sglang_compact_kv.CompactLayoutTests','test_huginn_middle_band','test_huginn_single_band',
        'test_recurrent_sglang_huginn.HuginnTimelineTests.test_huginn_depth_four_dual_draft_rolls_back_coda_with_real_batch_geometry']
    with (root/'cpu-validation.log').open('w') as log:
        subprocess.run([py, '-m', 'unittest', *tests, '-q'], cwd=repo, env=dict(env, CUDA_VISIBLE_DEVICES=''),
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    cpu = (root/'cpu-validation.log').read_text()
    assert 'Ran 40 tests' in cpu and 'skipped=' not in cpu
    selection = {'ouro-1.4b':'load_joint16_ouro','ouro-2.6b':'load_joint16_ouro',
                 'huginn-3.5b':'load_single16_middle12_copy8_quiet_metadata'}
    (root/'candidate-selection.json').write_text(json.dumps(selection, indent=2)+'\n')
    frozen = repo/'docs/benchmarks/shared_a800_mixed64_20261202/frozen-plan.json.gz'
    plan = repo/'results/candidate-plan.json.gz'
    subprocess.run([py,'-m','scripts.plan_forest_mixed64','--assets','/root/gs/LoopSpec_runtime',
        '--cohort','/root/gs/LoopSpec_runtime/data/loopspec_bench/cohort.json','--mixed64-plan',str(frozen),
        '--candidates',str(root/'candidate-selection.json'),'--output',str(plan)],cwd=repo,env=env,check=True)
    sys.path.insert(0,str(repo))
    from bench.common import digest, read_json
    from bench.recurrent.forest_costs import bind_costs
    from bench.recurrent.forest_evaluation import unseal
    from bench.recurrent.matrix import CONFIG
    from scripts.plan_forest_mixed64 import BASELINES, ORIGINAL_FROZEN_SHA
    from scripts.run_forest_mixed64 import select_cell
    evidence = repo/'docs/benchmarks/shared_a800_mixed64_20261202/evidence/a800-evidence-2026-12-03.tar.gz'
    common = [py,'-u','-m','scripts.run_forest_mixed64','--assets','/root/gs/LoopSpec_runtime',
        '--cohort','/root/gs/LoopSpec_runtime/data/loopspec_bench/cohort.json','--mixed64-plan',str(frozen),
        '--plan',str(plan),'--evidence',str(evidence),'--model','huginn-3.5b','--draft','4','--workload','independent',
        '--gpu','7','--huginn-backend-root','/root/gs/LoopSpec_runtime/local/huginn_backends/loopspec','--canonical-free-slots']
    jobs, preflight = [], []
    for batch in (64,32,16,8,4,2,1):
        fraction = .94 if batch==64 else None
        args = SimpleNamespace(plan=plan,assets=Path('/root/gs/LoopSpec_runtime'),
            cohort=Path('/root/gs/LoopSpec_runtime/data/loopspec_bench/cohort.json'),mixed64_plan=frozen,
            evidence=evidence,model='huginn-3.5b',draft=4,workload='independent',batch=batch,
            mem_fraction_static=fraction,allow_huginn_b64_costs=batch==32)
        payload,cell,records,slots,values,provenance = select_cell(args)
        # Pure CPU table validation; the real engine identity is rebound by the
        # measured worker after model load. No GPU sample or calibration here.
        _,transfer = bind_costs(values,values['calibration']['identity'],cell,records,128,read_json(CONFIG),plan_sha=ORIGINAL_FROZEN_SHA)
        out = repo/f'results/frozen64/independent-d4-b{batch}'
        command = common+['--batch',str(batch)]
        if batch==32: command += ['--allow-huginn-b64-costs']
        if fraction is not None: command += ['--mem-fraction-static',str(fraction)]
        command += ['--output',str(out)]
        jobs.append(dict(batch=batch,groups=len(slots),cell_sha256=digest(cell),memory_fraction=fraction,
                         output=str(out),command=command))
        preflight.append(dict(batch=batch,groups=len(slots),slots_sha256=cell['slots_sha256'],
                              memory_fraction=fraction,packloop_sources=dict(provenance,**transfer)))
    assert [j['groups'] for j in jobs] == [6,9,9,10,10,10,10]
    assert sum(j['groups'] for j in jobs)==64
    launch = dict(code_commit=revision,candidate=selection['huginn-3.5b'],draft=4,workload='independent',
        gpu=7,gpu_uuid='GPU-58be08bf-a633-ff91-026d-3b66305e451e',
        frozen_plan_sha256=ORIGINAL_FROZEN_SHA,candidate_plan_sha256=hashlib.sha256(plan.read_bytes()).hexdigest(),
        planned_groups=64,timed_arms=704,methods=[*BASELINES,'forest'],cpu_checks=40,
        evidence_archive_sha256=hashlib.sha256(evidence.read_bytes()).hexdigest(),
        backup_prefix='http://10.0.255.254:4918/Storage(default)/MyData/LoopSpec_bench_20261203/backups/',
        wait_for=dict(pid=3336643,root='/root/gs/huginn-middle12-d4-historical64-42cadee',
                      command_marker='/root/gs/huginn-middle12-d4-historical64-42cadee/driver.py'),jobs=jobs)
    directory = repo/'docs/research/global_speculation_forest/experiments/20261204-huginn-middle12-d4-independent64'
    shutil.copyfile(directory/'driver.py',root/'driver.py')
    spec = importlib.util.spec_from_file_location('checked_d4_independent_driver',root/'driver.py')
    module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    prior = unseal('/root/gs/huginn-middle12-independent64-42cadee/repo/results/frozen64/independent-d8-b64/result.json.gz')
    prior_launch = dict(launch,code_commit=prior['code_commit'],gpu_uuid=prior['gpu_uuid'],
                        candidate_plan_sha256=prior['plan_sha256'],draft=8)
    prior_job = dict(jobs[0],cell_sha256=digest(prior['cell']))
    assert module.verify_cell(prior,prior_job,prior_launch)
    rejected = []
    for key, value in (('code_commit','wrong-source'),('gpu_uuid','wrong-card'),
                       ('candidate_plan_sha256','wrong-plan'),('draft',4),('workload','historical')):
        try: module.verify_cell(prior,prior_job,dict(prior_launch,**{key:value}))
        except AssertionError: rejected.append(key)
        else: raise ValueError('Receipt guard accepted wrong '+key)
    (root/'validator.json').write_text(json.dumps(dict(real_receipt_accepted=True,
        wrong_bindings_rejected=rejected),indent=2)+'\n')
    (root/'launch.json').write_text(json.dumps(launch,indent=2)+'\n')
    (root/'preflight.json').write_text(json.dumps(dict(status='seven_original_cells_and_cpu_cost_bindings_verified',
        cells=preflight,gpu_measurements=0,groups=64),indent=2)+'\n')
    shutil.copyfile(__file__,root/'launcher.py')
    policy = read_json('/root/gs/cluster-policy.json')
    assert policy['max_concurrent_gpus']==2 and policy['max_resident_gpus']==1
    cmd = Path('/proc/3336643/cmdline')
    if cmd.exists(): assert launch['wait_for']['command_marker'].encode() in cmd.read_bytes()
    else: assert read_json(Path(launch['wait_for']['root'])/'status.json')['stage'] in ('complete','complete_with_failures','failed')
    with (root/'worker.log').open('w') as log:
        worker = subprocess.Popen([py,str(root/'driver.py'),str(root)],cwd=repo,env=env,
            stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    (root/'worker.pid').write_text(str(worker.pid)+'\n')
    print(json.dumps(dict(root=str(root),pid=worker.pid,gpu=7,groups=64,timed_arms=704,
                         waits_for=3336643,starts_without_gpu=True)),flush=True)


if __name__=='__main__': main(sys.argv[1])
