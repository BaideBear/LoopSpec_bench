from dataclasses import replace
from itertools import product
from unittest import TestCase

from bench.recurrent.forest import ForestConfig, ForestController
from bench.recurrent.policies import GreedyPipeline
from bench.recurrent.runtime import Readout, Request, Runtime
from test_recurrent_forest_depth_feedback import DepthOracle, prediction
from test_recurrent_runtime import OracleExecutor


class ConditionalOracle(DepthOracle):
    def advance(self, batch):
        values = super().advance(batch)
        for lane in batch:
            if lane.readout == 'draft':
                prefix, _ = self.nodes[lane.key]
                first, second = values[lane.key].top
                values[lane.key] = Readout(first[0], ((first[0], .9 if len(prefix) % 2 else .6), second))
        return values


class ConditionalFeedbackTests(TestCase):
    def test_skips_only_later_feedback_with_a_retained_confident_child(self):
        cfg = ForestConfig(5, prune_nodes=4, branching='single', skip_feedback_confidence=.8)
        controller = ForestController(4, (1, 2), config=cfg, loopfill=dict(suffix_budget=0))
        policy = controller.make_policy(Request('a', (1, 2), 12)); policy.start(3)
        root = policy.nodes[policy.root]
        self.assertEqual(policy.plan()[0].readout, 'draft')
        root.completed = 1
        policy._shallow(root, Readout(4, ((4, .9), (5, .05))))
        self.assertIsNone(policy.plan()[0].readout)
        policy.keep({root.key})  # No child left: R2 must offer a new proposal.
        self.assertEqual(policy.plan()[0].readout, 'draft')
        policy._shallow(root, Readout(4, ((4, .6), (5, .3))))
        self.assertEqual(policy.plan()[0].readout, 'draft')
        root.completed = 3
        self.assertEqual(policy.plan()[0].readout, 'target')
        self.assertEqual(policy.output, [3])

    def test_confident_errors_still_require_exact_target_with_eos_and_arrivals(self):
        requests = [Request('a', (1, 3, 1), 18), Request('b', (4, 5), 13, eos_ids=frozenset((7,))),
                    Request('c', (3, 9), 20)]
        for (depth, depths), allocation, continuous, fast in product(
                ((4, (1, 2, 3)), (32, (8, 16))), ('global', 'independent'), (False, True), (False, True)):
            cfg = ForestConfig(5, prune_nodes=4, readout_depths=depths, branching='single',
                               allocation=allocation, skip_feedback_confidence=.8, fast_plan=fast)
            controller = ForestController(depth, depths, config=cfg, loopfill=dict(suffix_budget=0))
            executor = ConditionalOracle(15)
            arrivals = [replace(r, arrival_tick=i * 3 if continuous else 0) for i, r in enumerate(requests)]
            result = Runtime(executor, 3, 15).run(arrivals, controller.make_policy,
                                                 batch_policy=controller, continuous=continuous)
            expected = Runtime(OracleExecutor(prediction), 3, 3).run(requests, lambda r: GreedyPipeline(r, depth))
            self.assertEqual({k: r.tokens for k, r in result.requests.items()},
                             {k: r.tokens for k, r in expected.requests.items()})
            report = controller.diagnostics()
            self.assertGreater(sum(v['skipped'] for ds in report['readout_gates'].values() for v in ds.values()), 0)
            for key, counters in report['readout_gates'].items():
                for checkpoint, counts in counters.items():
                    actual = sum(lane.key[0] == key and lane.loop + 1 == checkpoint and lane.readout == 'draft'
                                 for batch in executor.batches for lane in batch)
                    self.assertEqual(counts['executed'], actual)
                    self.assertEqual(counts['eligible'], counts['executed'] + counts['skipped'])
                    if checkpoint == min(depths): self.assertEqual(counts['skipped'], 0)
            self.assertFalse(executor.nodes or executor.prompts)
            for work in report['work'].values():
                self.assertEqual(work['executed'], work['committed'] + work['discarded'])
                self.assertEqual(work['outstanding'], 0)

    def test_disabling_gate_keeps_original_physical_readouts(self):
        controller = ForestController(4, (1, 2, 3), config=ForestConfig(5, prune_nodes=4, branching='single'),
                                      loopfill=dict(suffix_budget=0))
        executor = ConditionalOracle(5)
        Runtime(executor, 1, 5).run([Request('a', (1, 3), 18)], controller.make_policy, batch_policy=controller)
        for batch in executor.batches:
            for lane in batch:
                self.assertEqual(lane.readout, 'target' if lane.loop == 3 else 'draft')
        self.assertEqual(controller.diagnostics()['readout_gates'], {'a': {}})

    def test_invalid_gates_fail_early(self):
        for threshold in (True, 0, -1, 1.01, float('inf'), float('nan')):
            with self.assertRaises(ValueError):
                ForestConfig(5, prune_nodes=4, branching='single', skip_feedback_confidence=threshold)
        with self.assertRaises(ValueError): ForestConfig(skip_feedback_confidence=.8)
        with self.assertRaises(ValueError): ForestConfig(5, prune_nodes=4, skip_feedback_confidence=.8)
