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
