from unittest import TestCase
import torch
from bench.readout_probe.baseline import run_kernel
from bench.readout_probe.reference import reference
from bench.readout_probe.benchmark import statistics, verify_sample, sanitizer_clean


class TypedReadoutBenchmarkTests(TestCase):
    def test_sanitizer_summaries_require_no_errors_or_races(self):
        self.assertTrue(sanitizer_clean('memcheck','========= ERROR SUMMARY: 0 errors'))
        self.assertFalse(sanitizer_clean('memcheck','========= ERROR SUMMARY: 1 errors'))
        self.assertTrue(sanitizer_clean('racecheck','========= RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)'))
        self.assertFalse(sanitizer_clean('racecheck','========= RACECHECK SUMMARY: 1 hazards displayed (0 errors, 1 warnings)'))
        self.assertFalse(sanitizer_clean('racecheck',''))

    def inputs(self):
        return dict(logits=torch.randn(4,257),indices=torch.tensor([3,1,3,0]),
                    ids=torch.empty(4,2,dtype=torch.int64),probs=torch.empty(4,2))

    def test_contract_pass_comes_from_execution_and_independent_outputs(self):
        result=verify_sample(run_kernel,reference,self.inputs())
        self.assertEqual(result['contract_pass'],'pass')
        self.assertTrue(result['ids_exact'] and result['inputs_unchanged'])
        with self.assertRaises(ValueError):verify_sample(lambda **kw:None,reference,self.inputs())
        with self.assertRaises(ValueError):verify_sample(run_kernel,lambda **kw:None,self.inputs())

    def test_invalid_alias_and_index_contracts_are_rejected(self):
        data=self.inputs();data['indices'][0]=99
        with self.assertRaisesRegex(ValueError,'bounds'):verify_sample(run_kernel,reference,data)
        data=self.inputs();data['probs']=data['logits'][:,:2]
        with self.assertRaisesRegex(ValueError,'separate storage'):verify_sample(run_kernel,reference,data)

    def test_real_samples_determine_stability_and_invalid_times_fail(self):
        self.assertEqual(statistics([1,1.01,1,1.02,.99])['stability'],'stable')
        self.assertEqual(statistics([1,3,8,20,100])['stability'],'unstable')
        for values in ([],[0],[float('nan')],[-1]):
            with self.assertRaises(ValueError):statistics(values)
