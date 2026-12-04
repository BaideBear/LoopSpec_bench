"""Explicit estimates keep model/precision/context constraints and raw evidence."""
from copy import deepcopy
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from bench.common import ROOT, decode_json_bytes, digest, read_json
from bench.recurrent import paired64
from bench.recurrent.forest_cost_extrapolation import BatchBoundaryCosts, comparison_estimated_inputs, qualify_estimate
from bench.recurrent.forest_costs import archived_inputs, bind_costs
from bench.recurrent.matrix import CONFIG
from bench.recurrent.packloop_calibration import LAYOUT_SCHEMA, calibration_rows, layout_costs
from scripts.plan_forest_mixed64 import ORIGINAL_FROZEN_SHA


class BatchEstimateTests(TestCase):
    def fixture(self):
        identity=dict(model='ouro-2.6b',dtype='torch.float16')
        rows=calibration_rows((1,2,4,8,16),(8,64),(3,8),4,1,8,
            lambda n,c,first,end,w:.0001+n*(c+10)*(end-first)*w*1e-6)
        artifact=dict(schema=LAYOUT_SCHEMA,identity=identity,depth=4,draft_depth=1,block=8,
            batches=[1,2,4,8,16],contexts=[8,64],widths=[3,8],rows_by_layout=dict(packed=rows,split=deepcopy(rows)))
        costs=layout_costs(artifact,identity=identity,depth=4,draft_depth=1,block=8,require_measured_layouts=True)
        target=dict(model='ouro-2.6b',target_depth=4,draft=1,batch=64,workload='independent',share_prompt_kv=False)
        source=dict(target,batch=16,workload='historical')
        return artifact,costs,target,source

    def test_measured_domain_is_exact_and_ragged_scaling_preserves_the_context_mixture(self):
        artifact,costs,_,_=self.fixture();original=deepcopy(artifact)
        for measured in costs.values():
            estimate=BatchBoundaryCosts(measured,64)
            for n in range(1,17):
                contexts=tuple(8+i%57 for i in range(n))
                for width in (3,8): self.assertEqual(estimate(contexts,width),measured(contexts,width))
            for n in (17,32,64):
                contexts=tuple(8+i%57 for i in range(n))
                for width in (3,8):
                    boundary=[measured((c,)*16,width) for c in contexts]
                    expected=tuple(sum(row[k] for row in boundary)/16 for k in (0,1))
                    for a,b in zip(estimate(contexts,width),expected):self.assertAlmostEqual(a,b,places=12)
            self.assertEqual((estimate.measured_lookups,estimate.estimated_lookups),(32,6))
        self.assertEqual(artifact,original)

    def test_context_precision_and_batch_bounds_are_not_relaxed(self):
        artifact,costs,target,source=self.fixture();estimate=BatchBoundaryCosts(costs['packed'],32)
        for contexts,width in (((),3),((8,)*33,3),((7,)*32,3),((65,)*32,3),((8,)*32,True)):
            with self.assertRaises(ValueError): estimate(contexts,width)
        self.assertEqual(estimate.estimated_lookups,0)
        for args in ((33,8,64,(3,8)),(32,7,64,(3,8)),(32,8,65,(3,8)),(32,8,64,(4,))):
            with self.assertRaises(ValueError):estimate.require_coverage(*args)
        for changes in (dict(model='ouro-1.4b'),dict(draft=2),dict(batch=16),dict(batch=128),dict(share_prompt_kv=True)):
            with self.assertRaises(ValueError):qualify_estimate(dict(target,**changes),source,artifact)
        with self.assertRaises(ValueError):qualify_estimate(target,source,dict(artifact,identity=dict(artifact['identity'],dtype='torch.bfloat16')))

    def test_exact_original_inputs_win_and_corruption_does_not_trigger_an_estimate(self):
        artifact,_,target,source=self.fixture();original=dict(calibration=artifact,width={'original':True})
        with patch('bench.recurrent.forest_costs.archived_inputs',return_value=(original,{'original':True})):
            values,_=comparison_estimated_inputs('archive',target,source)
        self.assertIs(values,original);self.assertNotIn('batch_cost_estimation',values)
        with patch('bench.recurrent.forest_costs.archived_inputs',side_effect=ValueError('Archived checksum mismatch')):
            with self.assertRaisesRegex(ValueError,'checksum'):comparison_estimated_inputs('archive',target,source)

    def test_all_six_real_missing_inputs_keep_their_width_and_reject_default_silent_fallback(self):
        archive=ROOT/'docs/benchmarks/shared_a800_mixed64_20261202/evidence/a800-evidence-2026-12-03.tar.gz'
        launch=ROOT/'docs/research/global_speculation_forest/experiments/20261204-huginn-middle12-d4-historical64/launch-evidence.tar.gz'
        with tarfile.open(launch) as tar:
            plan=decode_json_bytes('candidate-plan.json.gz',tar.extractfile('candidate-plan.json.gz').read())
        cells={(c['model'],c['draft'],c['workload'],c['batch']):c for c in plan['cells']}
        matrix=read_json(CONFIG)
        with TemporaryDirectory() as tmp:
            assets=Path(tmp)
            with tarfile.open(archive) as tar:
                manifest=json.load(tar.extractfile('manifest.json'))
                for checksum,path in ((matrix['canonical']['sha256'],assets/matrix['canonical']['path']),
                                      (matrix['independent_cohort_sha256'],assets/'cohort.json')):
                    item,=[r for r in manifest['files'] if r['sha256']==checksum]
                    path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(tar.extractfile(item['path']).read())
            checked=0
            for draft,batches in ((1,(32,64)),(2,(64,))):
                source=cells['ouro-2.6b',draft,'historical' if draft==1 else 'independent',16 if draft==1 else 32]
                raw_source,_=archived_inputs(archive,source);before=digest(raw_source)
                for panel in ('historical','independent'):
                    for batch in batches:
                        cell=cells['ouro-2.6b',draft,panel,batch]
                        records,_=paired64.load_cases(matrix,assets,assets/'cohort.json' if panel=='independent' else None,'ouro-2.6b',panel,batch)
                        with self.assertRaisesRegex(ValueError,'Missing original calibration bytes'):archived_inputs(archive,cell)
                        values,provenance=comparison_estimated_inputs(archive,cell,source)
                        self.assertEqual(values['calibration'],raw_source['calibration'])
                        costs,transfer=bind_costs(values,values['calibration']['identity'],cell,records,128,matrix,plan_sha=ORIGINAL_FROZEN_SHA)
                        self.assertTrue(transfer['scheduling_costs_approximate']);self.assertEqual(costs['narrow_at'],8)
                        self.assertEqual(provenance['width']['sha256'],'14d9ca1e253c782be3ee60c37711fd82ce6f3f1f4ddfb5d31445c4a262b29054')
                        self.assertEqual(len(transfer['batch_cost_estimation']['estimated_live_batches']),batch-source['batch'])
                        for group in cell['samples']:
                            for n in (1,source['batch'],source['batch']+1,batch):
                                contexts=tuple(len(records[k][0])+i%128 for i,k in enumerate(group[:n]))
                                for cost in costs['costs'].values():
                                    for width in (3,8):self.assertGreater(min(cost(contexts,width)),0)
                        self.assertEqual(digest(raw_source),before);checked+=1
            self.assertEqual(checked,6)
