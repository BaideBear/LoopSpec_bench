from copy import deepcopy
from unittest import TestCase
from bench.common import ROOT,digest
from bench.recurrent.forest_evaluation import unseal
from bench.recurrent.forest import ForestConfig,ForestController
from bench.recurrent.runtime import Request,Runtime
from scripts.plan_forest_mixed64 import cell_geometry
from scripts.run_huginn_suffix_factor import validate_reference,factor_profiles
import test_huginn_suffix_factor as suffix_fixture
from test_recurrent_forest_depth_feedback import DepthOracle


class HuginnWidthFactorTests(TestCase):
    @classmethod
    def setUpClass(cls):
        suffix_fixture.HuginnSuffixFactorTests.setUpClass.__func__(cls)
        cls.reference=unseal(ROOT/'docs/research/global_speculation_forest/experiments/20261204-huginn-single-band/b8.json.gz')

    def test_original_b8_slots_and_only_width_change_in_a_common_arena(self):
        cell,records,slots=validate_reference(self.reference,self.assets,self.frozen,batch=8)
        self.assertEqual((len(slots),len(slots[0])),(9,8))
        self.assertEqual(list(slots[0]),self.reference['cases'][0]['samples'])
        specs=factor_profiles(cell,'width');self.assertEqual(len(specs),6)
        normalized=[]
        for n in (8,12,16):
            s=specs[f'forest_n{n}'];self.assertEqual((s['config']['cells_per_request'],s['config']['prune_nodes']),(n+1,n))
            self.assertEqual(s['loopfill']['suffix_budget'],4)
            normalized.append({k:v for k,v in s['config'].items() if k not in ('cells_per_request','prune_nodes')})
        self.assertEqual(normalized[0],normalized[1]);self.assertEqual(normalized[1],normalized[2])
        geometry=deepcopy(cell['arms']);geometry['forest']=specs['forest_n16']
        arena=cell_geometry('huginn-3.5b',8,8,slots,records,128,True,geometry)
        self.assertEqual(digest(arena),digest(cell['arena']))

    def test_rejects_the_wrong_batch_and_modified_frozen_slot(self):
        with self.assertRaisesRegex(ValueError,'original Huginn'):validate_reference(self.reference,self.assets,self.frozen)
        bad=deepcopy(self.reference);bad['cell']['input_sha256'][0][0]='different'
        with self.assertRaisesRegex(ValueError,'input tokens'):validate_reference(bad,self.assets,self.frozen,batch=8)
        with self.assertRaisesRegex(ValueError,'Unknown'):factor_profiles(self.reference['cell'],'other')

    def test_n16_control_physically_matches_accepted_b8_producer_and_all_widths_are_exact(self):
        specs=factor_profiles(self.reference['cell'],'width')
        requests=[Request(str(i),(1+i%3,2,1),8) for i in range(8)]
        snapshots={}
        for label,s in [('current',self.reference['cell']['arms']['forest']),*((f'n{n}',specs[f'forest_n{n}']) for n in (8,12,16))]:
            c=ForestController(32,(4,8),config=ForestConfig(**s['config']),loopfill=s['loopfill'],batch_capacity=8)
            e=DepthOracle(8*49);r=Runtime(e,8,8*49,quiet_window=8).run(requests,c.make_policy,batch_policy=c)
            snapshots[label]=(e.batches,e.commits,e.discarded,{k:v.tokens for k,v in r.requests.items()},c.diagnostics()['work'],c.diagnostics()['suffix'])
        self.assertEqual(snapshots['current'],snapshots['n16'])
        for n in (8,12):self.assertEqual(snapshots[f'n{n}'][3],snapshots['current'][3])
