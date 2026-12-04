from unittest import TestCase
import torch
from bench.readout_probe.baseline import run_kernel
from bench.readout_probe.regressions import examine,fixtures


class ReadoutRegressionTests(TestCase):
    def test_distinct_raw_runner_up_can_have_identical_softmax_rows(self):
        meta,x,indices=next(fixtures('cpu',(49152,)))
        p=x.float().softmax(-1)
        self.assertTrue(meta['finite_input_contract'])
        self.assertTrue(torch.equal(p[0],p[1]))
        second=x.clone();second[:,0]=-float('inf')
        self.assertNotEqual(int(second[0].argmax()),int(second[1].argmax()))
        self.assertTrue(torch.equal(p[0].topk(2).indices,p[1].topk(2).indices))

    def test_original_operator_handles_all_witnesses(self):
        report=examine(run_kernel,'cpu')
        self.assertEqual(report['count'],18)
        self.assertEqual(report['finite_contract_failures'],0)
        self.assertEqual(report['masked_chunk_failures'],0)
        self.assertTrue(report['all_inputs_and_target_argmax_unchanged'])
