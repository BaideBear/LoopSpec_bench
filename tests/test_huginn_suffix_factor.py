from copy import deepcopy
from pathlib import Path
import json,tarfile,tempfile
from unittest import TestCase
from bench.common import ROOT,digest,read_json
from bench.recurrent.forest_evaluation import unseal
from bench.recurrent.matrix import CONFIG
from scripts.run_huginn_suffix_factor import validate_reference,factor_profiles
from scripts.plan_forest_mixed64 import cell_geometry


class HuginnSuffixFactorTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();cls.addClassCleanup(cls.tmp.cleanup)
        cls.assets=Path(cls.tmp.name);config=read_json(CONFIG)
        destination=cls.assets/config['canonical']['path'];destination.parent.mkdir(parents=True)
        archive=ROOT/'docs/benchmarks/shared_a800_mixed64_20261202/evidence/a800-evidence-2026-12-03.tar.gz'
        with tarfile.open(archive) as tar:
            manifest=json.load(tar.extractfile('manifest.json'))
            entry,=[e for e in manifest['files'] if e['sha256']==config['canonical']['sha256']]
            destination.write_bytes(tar.extractfile(entry['path']).read())
        cls.reference=unseal(ROOT/'docs/research/global_speculation_forest/experiments/20261204-huginn-frozen64-d8-historical/b4.json.gz')
        cls.frozen=ROOT/'docs/benchmarks/shared_a800_mixed64_20261202/frozen-plan.json.gz'

    def test_original_first_slot_keeps_request_order_and_exact_token_ids(self):
        cell,records,slots=validate_reference(self.reference,self.assets,self.frozen)
        self.assertEqual(len(slots),9)
        self.assertEqual(list(slots[0]),self.reference['cases'][0]['samples'])
        self.assertEqual([digest(records[k][0]) for k in slots[0]],cell['input_sha256'][0])
        self.assertEqual(len(slots[0]),4)

    def test_rejects_mutated_frozen_binding_and_changed_sample(self):
        bad=deepcopy(self.reference);bad['original_frozen_sha256']='different'
        with self.assertRaisesRegex(ValueError,'original Huginn'):validate_reference(bad,self.assets,self.frozen)
        bad=deepcopy(self.reference);bad['cell']['samples'][0][0]='gsm8k:99999'
        with self.assertRaisesRegex(ValueError,'sample IDs'):validate_reference(bad,self.assets,self.frozen)
        bad=deepcopy(self.reference);bad['seed']+=1
        with self.assertRaisesRegex(ValueError,'original Huginn'):validate_reference(bad,self.assets,self.frozen)

    def test_only_q_changes_and_common_arena_covers_both(self):
        cell,records,slots=validate_reference(self.reference,self.assets,self.frozen)
        profiles=factor_profiles(cell);zero=profiles['forest_q0'];four=profiles['forest_q4']
        self.assertEqual(zero['config'],four['config'])
        self.assertEqual({k:v for k,v in zero['loopfill'].items() if k!='suffix_budget'},
                         {k:v for k,v in four['loopfill'].items() if k!='suffix_budget'})
        self.assertEqual((zero['loopfill']['suffix_budget'],four['loopfill']['suffix_budget']),(0,4))
        self.assertEqual(profiles['copyloop']['bulk_execution'],'metadata')
        self.assertTrue(profiles['copyloop']['atomic_cycles'])
        geometry_specs=deepcopy(cell['arms']);geometry_specs['forest']=four
        geometry=cell_geometry('huginn-3.5b',8,4,slots,records,128,True,geometry_specs)
        self.assertGreaterEqual(geometry['rows'],4*17)
        self.assertIn(32,geometry['stored_readout_depths'])
        self.assertNotIn(24,geometry['stored_readout_depths'],'R24 uses the shared coda timeline')
