from unittest import TestCase
import torch
from bench.readout_probe.baseline import run_kernel
from bench.readout_probe.validate import validate


class ReadoutAdversarialTests(TestCase):
    def test_existing_operator_matches_independent_reference(self):
        report = validate(run_kernel)
        self.assertEqual(report['count'], 18)
        self.assertTrue(all(r['indices_exact'] and r['inputs_unchanged'] for r in report['cases']))

    def test_two_candidate_normalizer_is_rejected(self):
        def wrong(logits, indices, ids, probs):
            values, tokens = logits[indices].float().topk(2, dim=-1)
            ids.copy_(tokens); probs.copy_(values.softmax(dim=-1))
        with self.assertRaises(AssertionError): validate(wrong)

    def test_reference_outputs_cannot_make_an_empty_operator_pass(self):
        with self.assertRaisesRegex(ValueError, 'token IDs'):
            validate(lambda **kwargs: None)

    def test_input_mutation_and_different_draft_indices_are_rejected(self):
        def mutate(logits, indices, ids, probs):
            run_kernel(logits, indices, ids, probs)
            logits.add_(1)
        with self.assertRaisesRegex(ValueError, 'mutation'): validate(mutate)
        def wrong_ids(logits, indices, ids, probs):
            run_kernel(logits, indices, ids, probs)
            ids.add_(1)
        with self.assertRaisesRegex(ValueError, 'token IDs'): validate(wrong_ids)

    def test_full_vocabulary_retains_independent_math_disagreements(self):
        report = validate(run_kernel, full=True)
        self.assertEqual(report['count'], 54)
        # Backend-dependent reduction differences are recorded even though the
        # baseline, by definition, satisfies the separate legacy contract.
        self.assertEqual(report['mathematical_difference_cases'],
                         sum(not c['mathematical_probabilities_close'] for c in report['cases']))
        self.assertTrue(all(c['max_absolute_probability_error'] == 0 for c in report['cases']))
