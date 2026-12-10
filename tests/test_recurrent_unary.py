"""Qualify a restricted Forest implementation before attributing any speed."""
from dataclasses import replace
from itertools import product
from random import Random
from unittest import TestCase

import torch

from bench.recurrent.benchmark import policy_for, run_arm
from bench.recurrent.forest import ForestConfig, ForestController
from bench.recurrent.ouro import OuroExecutor
from bench.recurrent.policies import GreedyPipeline
from bench.recurrent.runtime import Request, Runtime
from bench.recurrent.sampling import PositionSampling
from bench.recurrent.unary import UnaryChain
from scripts.probe_forest import ARMS, probe_depths
from test_recurrent_forest_depth_feedback import prediction
from test_recurrent_forest_unit_scores import ScoreOracle
from test_recurrent_ouro import tiny_ouro, dense_recurrent
from test_recurrent_runtime import OracleExecutor


class TraceOracle(ScoreOracle):
    def __init__(self, bound, ties=False):
        super().__init__(bound, ties)
        self.physical = []

    def advance(self, batch):
        result = super().advance(batch)
        # The backend ignores topk on target rows; Forest leaves its default
        # placeholder at one while PackLoop's chain writes zero explicitly.
        self.physical.append(tuple((l.key[0], self.nodes[l.key][0], l.loop, l.readout,
                                    l.topk if l.readout == 'draft' else 0)
                                   for l in batch))
        return result


def forest(runtime, requests, **options):
    _, loopfill, config = ARMS['ouro_readout_unit']
    c = ForestController(4, (1, 2), config=ForestConfig(**config), loopfill=loopfill)
    return runtime.run(requests, c.make_policy, batch_policy=c, **options)


class UnaryTests(TestCase):
    def test_nonmonotonic_feedback_matches_each_computed_prefix_and_ar(self):
        requests = [Request('a', (1, 3, 1), 18), Request('b', (4, 5), 13, frozenset({7})),
                    Request('c', (3, 9), 20)]
        expected = Runtime(OracleExecutor(prediction), 3, 3).run(
            requests, lambda r: GreedyPipeline(r, 4))
        for ties, continuous in product((False, True), repeat=2):
            rs = [replace(r, arrival_tick=i*3 if continuous else 0) for i, r in enumerate(requests)]
            records = []
            for implementation in ('forest', 'split', 'packed'):
                e = TraceOracle(12, ties)
                runtime = Runtime(e, 3, 12)
                result = (forest(runtime, rs, continuous=continuous) if implementation == 'forest'
                          else runtime.run(rs, lambda r: UnaryChain(r, packed=implementation == 'packed'),
                                           continuous=continuous))
                self.assertEqual({k: r.tokens for k, r in result.requests.items()},
                                 {k: r.tokens for k, r in expected.requests.items()})
                records.append((e.physical, result.forwards, {k: r.loop_rows for k, r in result.requests.items()}))
                self.assertFalse(e.nodes or e.prompts)
                for batch in e.batches:
                    self.assertTrue(all(l.topk == 0 for l in batch if l.readout == 'draft'))
                    self.assertLessEqual(len(batch), 12)
                    for rid in {l.key[0] for l in batch}:
                        loops = [l.loop for l in batch if l.key[0] == rid]
                        self.assertEqual(len(loops), len(set(loops)))
            self.assertEqual(records[0], records[1])
            self.assertEqual(records[1], records[2])

    def test_random_request_lengths_eos_and_tail_avoid_unneeded_input_work(self):
        rng = Random(420904)
        for case in range(40):
            requests = [Request(str(i), tuple(rng.randrange(67) for _ in range(rng.randrange(1, 6))),
                rng.randrange(0, 22), frozenset({rng.randrange(67)})) for i in range(3)]
            snapshots = []
            for implementation in ('forest', 'linear'):
                e = TraceOracle(12)
                runtime = Runtime(e, 3, 12)
                result = (forest(runtime, requests) if implementation == 'forest'
                          else runtime.run(requests, UnaryChain))
                snapshots.append((e.physical, {k: (r.tokens, r.stop, r.loop_rows)
                                               for k, r in result.requests.items()}))
                self.assertFalse(e.nodes or e.prompts)
            with self.subTest(case=case): self.assertEqual(*snapshots)

    def test_actual_tensor_kv_and_ties_match_dense_full_target(self):
        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous)
        requests = [Request('a', (1, 4, 1, 4), 14), Request('b', (8, 2), 11)]
        for ties in (False, True):
            model = tiny_ouro()
            if ties:
                with torch.no_grad(): model.lm_head.weight.zero_()
            expected = {}
            with torch.inference_mode():
                for r in requests:
                    tokens = []
                    for _ in range(r.max_new_tokens):
                        hidden, _ = dense_recurrent(model, r.prompt+tuple(tokens), 4)
                        tokens.append(int(model.lm_head(hidden[-1][-1]).argmax()))
                    expected[r.request_id] = tuple(tokens)
                snapshots = []
                for implementation in ('forest', 'split', 'packed'):
                    e = OuroExecutor(model, 4, capacity=160)
                    runtime = Runtime(e, 2, 8)
                    result = (forest(runtime, requests) if implementation == 'forest'
                              else runtime.run(requests, lambda r: UnaryChain(r, packed=implementation == 'packed')))
                    self.assertEqual({k: r.tokens for k, r in result.requests.items()}, expected)
                    snapshots.append((result.forwards, {k: r.loop_rows for k, r in result.requests.items()}))
                    self.assertFalse(e.sequences)
                    self.assertEqual(sorted(e.free), list(range(160)))
                self.assertEqual(snapshots[0], snapshots[1])
                self.assertEqual(snapshots[1], snapshots[2])

    def test_dispatch_and_scope_leave_native_method1_unchanged(self):
        request = Request('a', (1,), 8)
        self.assertEqual(policy_for('loopcache1', 1)(request).margin, .125)
        for label in ('ouro_unary_split', 'ouro_unary_packed'):
            self.assertEqual(probe_depths('ouro-1.4b', [label]), (4, (1, 2, 3)))
            with self.assertRaises(ValueError): probe_depths('huginn-3.5b', [label])
            result, diagnostics = run_arm(Runtime(OracleExecutor(), 1, 4), [request], label, 1)
            self.assertEqual(len(result.requests['a'].tokens), 8)
            self.assertFalse(diagnostics['unary_specialization']['target_wait'])
            for depth, draft in ((4, 2), (32, 8)):
                with self.assertRaisesRegex(ValueError, 'T4/R1'):
                    run_arm(Runtime(OracleExecutor(), 1, 4), [request], label, draft, target_depth=depth)
        for depth, draft, packed in ((32, 8, False), (4, 2, False), (4, 1, 1)):
            with self.assertRaises(ValueError): UnaryChain(request, depth, draft, packed=packed)
        with self.assertRaises(ValueError):
            UnaryChain(replace(request, sampling=PositionSampling(.7, 42, 'test')))
