from copy import deepcopy
from unittest import TestCase

from bench.common import ROOT, digest
from bench.recurrent.forest_evaluation import unseal
from scripts.plan_forest_mixed64 import BASELINES
from scripts.run_ouro_mid_controls import profiles_for


class OuroMiddleControlsTests(TestCase):
    def test_all_original_controls_are_preserved_and_the_three_candidates_are_explicit(self):
        root=ROOT/'docs/research/global_speculation_forest/experiments/20261204-frozen64-ouro14-d1-historical'
        for batch in (4,8,16,32):
            cell=unseal(root/f'b{batch}.json.gz')['cell']
            checksum=digest(cell)
            profiles=profiles_for(cell)
            self.assertEqual(len(profiles),13)
            self.assertEqual({k:digest(profiles[k]) for k in ('ar',*BASELINES)},
                             {k:digest(cell['arms'][k]) for k in ('ar',*BASELINES)})
            self.assertTrue(profiles['forest_unit']['config']['unit_winner_scores'])
            self.assertEqual(profiles['linear_split']['implementation'],'ouro_unary_split')
            self.assertIsNone(profiles['linear_split'].get('config'))
            wide=profiles['forest_wide16q4']
            self.assertEqual((wide['config']['prune_nodes'],wide['loopfill']['suffix_budget']),(16,4))
            self.assertEqual(tuple(wide['config']['readout_depths']),(1,2,3))
            self.assertFalse(wide['config']['share_readout_cache'])
            profiles['loopcache1']['layout']='changed'
            self.assertEqual(digest(cell),checksum)

    def test_endpoint_or_other_draft_cannot_be_silently_used_as_a_middle_control(self):
        path=ROOT/'docs/research/global_speculation_forest/experiments/20261204-frozen64-ouro14-d1-historical/b4.json.gz'
        cell=unseal(path)['cell']
        for changes in (dict(batch=1),dict(batch=64),dict(draft=2),dict(workload='independent'),
                        dict(model='huginn-3.5b',target_depth=32)):
            with self.assertRaises(ValueError): profiles_for(dict(deepcopy(cell),**changes))
