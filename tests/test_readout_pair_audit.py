from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch
from bench.common import ROOT,read_json
from scripts.audit_forest_probe import audit


class ReadoutPairAuditTests(TestCase):
    def fixture(self):
        path=ROOT/'docs/research/global_speculation_forest/experiments/20261204-steady-row-budget/001.json.gz'
        receipt=deepcopy(read_json(path));label='load_joint16_ouro'
        record=receipt['arms'][label]
        receipt['requested_arms']=['ar',label];receipt['readout_comparison']=True
        receipt['order']=['ar',label+'/legacy',label+'/fused']
        receipt['arms']={'ar':receipt['arms']['ar'],label+'/legacy':deepcopy(record),label+'/fused':deepcopy(record)}
        for name,r in receipt['arms'].items():
            fused=name.endswith('/fused')
            r['draft_readout']=dict(backend='fused' if fused else 'legacy',calls=3 if fused else 0,rows=12 if fused else 0)
        return path,receipt

    def test_pairs_require_backend_evidence_and_conserved_counters(self):
        path,receipt=self.fixture()
        with patch('scripts.audit_forest_probe.read_json',return_value=receipt):self.assertEqual(len(audit(path)),3)
        key=receipt['order'][-1]
        for change in (dict(backend='legacy'),dict(calls=-1),dict(calls=0),dict(calls=0,rows=0),dict(rows=1)):
            bad=deepcopy(receipt);bad['arms'][key]['draft_readout'].update(change)
            with patch('scripts.audit_forest_probe.read_json',return_value=bad):
                with self.assertRaisesRegex(ValueError,'Readout'):audit(path)
        bad=deepcopy(receipt);bad['arms'][key].pop('draft_readout')
        with patch('scripts.audit_forest_probe.read_json',return_value=bad):
            with self.assertRaisesRegex(ValueError,'Readout'):audit(path)

    def test_incomplete_pairs_are_rejected(self):
        path,receipt=self.fixture();receipt['order'].pop();receipt['arms'].pop('load_joint16_ouro/fused')
        with patch('scripts.audit_forest_probe.read_json',return_value=receipt):
            with self.assertRaisesRegex(ValueError,'Readout comparison'):audit(path)

    def test_target_only_methods_and_ar_are_not_repeated(self):
        from scripts.probe_forest import readout_arm_runs
        labels=['ar','loopcache1','copyloop','loopfill16','load_joint16_ouro']
        runs=readout_arm_runs(labels,True)
        self.assertEqual([key for _,_,key in runs],['ar','loopcache1','copyloop',
            'loopfill16/legacy','loopfill16/fused','load_joint16_ouro/legacy','load_joint16_ouro/fused'])
        self.assertEqual(readout_arm_runs(labels,False),[(label,'legacy',label) for label in labels])
