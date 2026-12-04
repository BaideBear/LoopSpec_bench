from types import SimpleNamespace
from unittest import TestCase
import torch

from bench.readout_probe.baseline import normalized_top2, run_kernel
from bench.readout_probe.reference import reference
from bench.recurrent.ouro import _readout_batch


class ReadoutProbeTests(TestCase):
    def test_reference_populates_output_buffers_when_return_value_is_ignored(self):
        logits = torch.tensor([[1., 3., 0.], [2., 0., 1.]])
        indices = torch.tensor([1, 0])
        ids = torch.full((2, 2), -1, dtype=torch.int64)
        probs = torch.full((2, 2), float('nan'))
        reference(logits, indices, ids, probs)
        expected_ids, expected_probs = normalized_top2(logits, indices)
        self.assertTrue(torch.equal(ids, expected_ids))
        torch.testing.assert_close(probs, expected_probs)

    def test_matches_real_readout_for_ties_underflow_and_duplicate_rows(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            logits = torch.tensor([[1, 1, 1, 1], [100, -100, -101, -102],
                                   [-8, -4, -2, 0], [0, 0, 2, 2]], dtype=dtype)
            indices = torch.tensor([3, 1, 3, 0, 2])
            ids = torch.empty(5, 2, dtype=torch.int64)
            probs = torch.empty(5, 2)
            run_kernel(logits, indices, ids, probs)
            expected = reference(logits, indices, torch.empty_like(ids), torch.empty_like(probs))
            self.assertTrue(torch.equal(ids, expected['ids']))
            torch.testing.assert_close(probs, expected['probs'], rtol=1e-5, atol=1e-7)
            lanes = [SimpleNamespace(key=i, sample=None, topk=2, readout='draft', compare_token=None)
                     for i in range(5)]
            actual = _readout_batch(logits.index_select(0, indices), lanes)
            for i, readout in actual.items():
                self.assertEqual(tuple(t for t, _ in readout.top), tuple(ids[i].tolist()))
                self.assertEqual(tuple(p for _, p in readout.top), tuple(probs[i].tolist()))

    def test_reference_agrees_for_uneven_vocab_and_each_input_precision(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            for seed in (7, 19, 41):
                logits = torch.randn(4, 257, dtype=dtype, generator=torch.Generator().manual_seed(seed))
                indices = torch.tensor([3, 0, 2])
                ids, probs = normalized_top2(logits, indices)
                expected = reference(logits, indices, torch.empty_like(ids), torch.empty_like(probs))
                self.assertTrue(torch.equal(ids, expected['ids']))
                torch.testing.assert_close(probs, expected['probs'], rtol=1e-5, atol=1e-7)

    def test_keeps_full_vocabulary_denominator(self):
        logits = torch.zeros(2, 1024)
        ids, probs = normalized_top2(logits, torch.tensor([1, 0]))
        self.assertEqual(tuple(probs.shape), (2, 2))
        self.assertTrue(torch.equal(probs, torch.full((2, 2), 1/1024)))
        self.assertTrue((probs.sum(dim=-1) < 1).all())


class ReadoutIntegrationTests(TestCase):
    def test_opt_in_preserves_target_gains_and_mixed_draft_rows(self):
        logits = torch.tensor([[1., 4., 0., -1.], [5., 0., -1., 2.],
                               [0., 2., 4., 1.], [1., 0., 2., 6.]])
        lanes = [SimpleNamespace(key=i, sample=None, topk=k, readout=kind, compare_token=compare)
                 for i, (k,kind,compare) in enumerate(((2,'draft',0),(1,'target',1),
                                                     (1,'draft',3),(2,'draft',None)))]
        expected = _readout_batch(logits, lanes)
        calls=[]
        def candidate(values, indices):
            calls.append(indices.tolist())
            return normalized_top2(values, indices)
        actual = _readout_batch(logits, lanes, draft_top2=candidate)
        self.assertEqual(actual, expected)
        self.assertEqual(calls, [[0,2,3]])
        # Target-only and larger Top-k retain their original execution path.
        def forbidden(*args): raise AssertionError('Unexpected fused call')
        for kind,k in (('target',2),('draft',1),('draft',3)):
            subset=[SimpleNamespace(key=0,sample=None,topk=k,readout=kind,compare_token=None)]
            self.assertEqual(_readout_batch(logits[:1],subset,draft_top2=forbidden),
                             _readout_batch(logits[:1],subset))

    def test_sampled_choices_and_audit_intervals_are_unchanged(self):
        from bench.recurrent.sampling import PositionSampling
        sampling = PositionSampling(temperature=.8,seed=42,stream_id='readout-integration')
        logits = torch.tensor([[1.,2.,3.,4.],[2.,0.,3.,1.]])
        lanes=[SimpleNamespace(key=i,sample=sampling.draw(i),topk=2,readout='draft',compare_token=0)
               for i in range(2)]
        original, fused = {}, {}
        self.assertEqual(_readout_batch(logits,lanes,intervals=original),
                         _readout_batch(logits,lanes,intervals=fused,draft_top2=normalized_top2))
        self.assertEqual(original,fused)
