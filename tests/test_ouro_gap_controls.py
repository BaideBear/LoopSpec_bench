from copy import deepcopy
from unittest import TestCase

from bench.common import ROOT,digest
from bench.recurrent.forest_evaluation import unseal
from scripts.run_ouro_gap_controls import ORDER,profiles_for


class OuroGapControlsTests(TestCase):
    def test_same_input_original_controls_and_gap_only_ranking_change(self):
        root=ROOT/'docs/research/global_speculation_forest/experiments/20261204-frozen64-ouro14-d1-historical'
        for batch in (1,16,64):
            cell=unseal(root/f'b{batch}.json.gz')['cell'];before=digest(cell)
            p=profiles_for(cell)
            self.assertEqual(tuple(p),ORDER)
            for name in ORDER[:5]:self.assertEqual(digest(p[name]),digest(cell['arms'][name]))
            gap=deepcopy(p['forest_gap']);gap['implementation']='forest';gap['alias']='load_joint16_ouro'
            self.assertEqual(digest(gap),digest(p['forest']))
            self.assertTrue(p['forest_unit']['config']['unit_winner_scores'])
            self.assertEqual(p['linear_split']['implementation'],'ouro_unary_split')
            p['forest_gap']['config']['prune_nodes']=999
            self.assertEqual(digest(cell),before)

    def test_other_cells_or_changed_base_config_cannot_enter_this_screen(self):
        root=ROOT/'docs/research/global_speculation_forest/experiments/20261204-frozen64-ouro14-d1-historical'
        cell=unseal(root/'b16.json.gz')['cell']
        for changes in (dict(batch=2),dict(batch=32),dict(draft=2),dict(model='ouro-2.6b'),dict(workload='independent')):
            with self.assertRaises(ValueError):profiles_for(dict(deepcopy(cell),**changes))
        cell['arms']['forest']['config']['min_confidence']=.2
        with self.assertRaises(ValueError):profiles_for(cell)
