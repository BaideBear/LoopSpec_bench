from copy import deepcopy
from pathlib import Path
from unittest import TestCase

from bench.common import ROOT, read_json
from bench.recurrent.forest_costs import archived_inputs, bind_costs
from bench.recurrent.matrix import CONFIG


class ForestCostTests(TestCase):
    archive = ROOT / 'docs/benchmarks/shared_a800_mixed64_20261202/evidence/a800-evidence-2026-12-03.tar.gz'

    def test_real_archived_ouro_inputs_support_all_seven_batch_tiers(self):
        matrix = read_json(CONFIG)
        for draft in (1, 2):
            for batch in (1, 2, 4, 8, 16, 32, 64):
                cell = dict(model='ouro-1.4b', draft=draft, workload='historical', batch=batch,
                            target_depth=4, samples=[['a']*batch])
                values, provenance = archived_inputs(self.archive, cell)
                source = deepcopy(values)
                identity = dict(values['calibration']['identity'], gpu_uuid='new-gpu', native_packloop_sha256='new-source')
                costs, transfer = bind_costs(values, identity, cell, {'a': (tuple(range(16)), None)}, 128, matrix)
                self.assertTrue(transfer['scheduling_costs_approximate'])
                self.assertEqual(set(transfer['differing_fields']), {'gpu_uuid', 'native_packloop_sha256'})
                self.assertEqual(values, source)
                self.assertGreater(costs['costs']['packed']((64,)*batch, 3)[0], 0)
                self.assertEqual(len(provenance['calibration']['sha256']), 64)

    def test_rejects_unmatched_dtype_model_and_context(self):
        cell = dict(model='ouro-1.4b', draft=1, workload='historical', batch=1, target_depth=4, samples=[['a']])
        values, _ = archived_inputs(self.archive, cell)
        identity = values['calibration']['identity']
        for field, wrong in (('dtype', 'torch.bfloat16'), ('model', 'ouro-2.6b'), ('torch', 'different')):
            with self.assertRaisesRegex(ValueError, 'incompatible'):
                bind_costs(values, dict(identity, **{field: wrong}), cell, {'a': ((1,)*16, None)}, 128, read_json(CONFIG))
        with self.assertRaises(ValueError):
            bind_costs(values, identity, cell, {'a': ((1,)*2048, None)}, 128, read_json(CONFIG))

    def test_ragged_b64_reuses_source_geometry_and_discloses_transfer_without_mutation(self):
        from unittest.mock import patch
        from test_packloop_ragged import RaggedPackloopCostsTests
        from bench.common import digest
        from bench.recurrent.runtime import Request
        artifact,args=RaggedPackloopCostsTests().binding('historical')
        values=dict(calibration=artifact,width={'source':'existing-width'})
        identity=dict(args['identity'],gpu_uuid='new-card',native_packloop_sha256='new-source')
        cell=dict(model='huginn-3.5b',draft=8,target_depth=32,batch=64,workload='historical',
                  samples=args['slots'],share_prompt_kv=True)
        before=digest(values)
        with patch('bench.recurrent.forest_costs.verify_width_artifact',return_value=3) as width:
            pack,transfer=bind_costs(values,identity,cell,args['records'],5,{},plan_sha='mixed64')
            width.assert_called_once_with(values['width'],args['identity'],64,{})
            with self.assertRaises(ValueError):
                bind_costs(values,identity,cell,args['records'],5,{},plan_sha='different-plan')
            with self.assertRaisesRegex(ValueError,'incompatible'):
                bind_costs(values,dict(identity,dtype='different'),cell,args['records'],5,{},plan_sha='mixed64')
        self.assertEqual(digest(values),before)
        self.assertTrue(transfer['scheduling_costs_approximate'])
        self.assertEqual(set(transfer['differing_fields']),{'gpu_uuid','native_packloop_sha256'})
        self.assertEqual(transfer['ragged_costs']['estimated_points'],0)
        requests=[Request(str(i),args['records']['short'][0],5) for i in range(64)]
        self.assertGreater(pack['costs']['packed'].for_requests(requests)((7,)*64,3)[0],0)
