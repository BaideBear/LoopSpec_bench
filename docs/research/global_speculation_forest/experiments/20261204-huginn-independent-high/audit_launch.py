"""Audit frozen high-batch dispatch; this is not a terminal timing result."""
import gzip,json,tarfile
from hashlib import sha256
from pathlib import Path
from bench.common import ROOT,digest,read_json
from scripts.plan_forest_mixed64 import ORIGINAL_FROZEN_SHA,arm_specs
from bench.recurrent.matrix import sha256_file

HERE=Path(__file__).resolve().parent


def main():
    proof=read_json(HERE/'launch-backup.json');launch=read_json(HERE/'launch.json')
    closure=read_json(HERE/'closure.json');preflight=read_json(HERE/'preflight.json')
    assert proof['readback_verified'] and proof['sha256']==proof['readback_sha256']==sha256_file(HERE/'launch-evidence.tar.gz')
    assert (HERE/'launch-evidence.tar.gz').stat().st_size==proof['bytes']
    assert sha256_file(ROOT/'docs/benchmarks/shared_a800_mixed64_20261202/frozen-plan.json.gz')==ORIGINAL_FROZEN_SHA==launch['frozen_plan_sha256']
    assert launch['code_commit']=='07b66deb1537d09d570bb6b7c63faaf4336155a7' and launch['gpu']==6
    assert launch['candidate']=='load_single16_copy8_quiet_metadata' and launch['no_new_calibration']
    assert [j['batch'] for j in launch['jobs']]==[32,64] and [j['groups'] for j in launch['jobs']]==[9,6]
    assert launch['planned_groups']==15 and launch['formal_panel_planned_groups']==64
    assert closure['original_archive_sha256']=='17b3be9ff12bb50a8036843f2795d22a02c37c3ee07c11d4905de793fbd6df3b'
    assert closure['output_sha256']==launch['evidence_archive_sha256']
    addition,=closure['added_dependencies']
    recovered=ROOT/'docs/research/global_speculation_forest/experiments/20261204-cost-dependencies/huginn-d8-b32-independent-calibration.json'
    assert addition['sha256']==sha256_file(recovered)=='470ba6790b1c0870e8ea9ca870be518bd47f3d194826a5a771cf541b9198fa14'
    assert addition['bytes']==recovered.stat().st_size==27621 and addition['recovery']=='exact_original_reference_bytes'
    with tarfile.open(HERE/'launch-evidence.tar.gz') as tar:
        raw=tar.extractfile('candidate-plan.json.gz').read()
        assert sha256(raw).hexdigest()==launch['candidate_plan_sha256']
        plan=json.loads(gzip.decompress(raw))
        assert plan['tokens']==128 and plan['warmup_tokens_per_arm']==4
        assert plan['timed_executions_per_arm_per_slot']==1 and plan['mixed64_plan_sha256']==ORIGINAL_FROZEN_SHA
        assert plan['comparison']=='same_gpu_sglang_ar'
        for batch,count in ((32,9),(64,6)):
            cell,=[c for c in plan['cells'] if (c['model'],c['draft'],c['workload'],c['batch'])==('huginn-3.5b',8,'independent',batch)]
            assert cell['timed_cases']==len(cell['samples'])==count and not cell['share_prompt_kv']
            assert digest(cell['arms'])==digest(arm_specs('huginn-3.5b',8,launch['candidate']))
            observed,=[c for c in preflight['cells'] if c['batch']==batch]
            assert observed['slots_sha256']==cell['slots_sha256'] and observed['arena']==cell['arena']
            if batch==32:assert observed['packloop_sources']['calibration']['sha256']==addition['sha256']
        assert tar.extractfile('recovered-original-input.json').read()==recovered.read_bytes()
    assert 'Ran 17 tests' in (HERE/'cpu-validation.log').read_text() and '\nOK' in (HERE/'cpu-validation.log').read_text()
    failures=[read_json(p) for p in sorted(HERE.glob('setup-failure-*.json'))]
    assert len(failures)==4 and all(f['no_timed_arms_started'] for f in failures)
    report=dict(status='verified_launch_and_exact_inputs_only',terminal_timing=False,goal_complete=False,
        candidate=launch['candidate'],source_commit=launch['code_commit'],planned_groups=15,planned_timed_arms=165,
        panel_planned_groups=64,original_frozen_sha256=ORIGINAL_FROZEN_SHA,cpu_checks=17,
        startup_failures_before_gpu_inference=4,timed_arms_repeated_during_preprocessing=0,
        recovered_bytes=27621,recovered_sha256=addition['sha256'],original_archive_unchanged=True,
        scope='B32 nine groups and B64 six groups queued; no speed or capacity success claimed by this launch audit')
    (HERE/'launch-audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))


if __name__=='__main__':main()
