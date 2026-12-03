from dataclasses import replace
from itertools import product
from unittest import TestCase

from bench.recurrent.forest import ForestConfig, ForestController
from bench.recurrent.policies import GreedyPipeline
from bench.recurrent.runtime import Readout, Request, Runtime
from test_recurrent_forest_pruning import BoundedOracle
from test_recurrent_runtime import OracleExecutor


def controlled_prediction(prefix, kind):
    target = (sum(prefix) + len(prefix)) % 67
    wrong = (target + 1) % 67
    top = (((target, .8), (wrong, .1)), ((wrong, .4), (target, .35)),
           ((wrong, .04), (target, .03)), ((wrong, .85), (target, .1)))[len(prefix) % 4]
    return Readout(target if kind == "target" else top[0][0], top if kind == "draft" else ())


class GenerationTests(TestCase):
    def test_development_baseline_depth_is_explicit_and_model_specific(self):
        from scripts.probe_forest import baseline_draft

        self.assertEqual(baseline_draft("huginn-3.5b", None), 4)
        self.assertEqual(baseline_draft("huginn-3.5b", 8), 8)
        self.assertEqual(baseline_draft("ouro-2.6b", 2), 2)
        for model, draft in (("huginn-3.5b", 2), ("ouro-1.4b", 8)):
            with self.assertRaises(ValueError):
                baseline_draft(model, draft)

    def policy(self, **options):
        control = ForestController(4, (1, 2), config=ForestConfig(9, prune_nodes=8, **options),
                                   loopfill=dict(suffix_budget=0))
        policy = control.make_policy(Request("a", (7, 3), 20))
        policy.start(1)
        policy.nodes[policy.root].completed = 1
        return control, policy, policy.nodes[policy.root]

    def test_margin_forks_only_for_concentrated_competing_candidates(self):
        for probabilities, expected in (((.8, .1), 1), ((.4, .35), 2), ((.04, .03), 1)):
            _, p, node = self.policy(branching="margin")
            p._shallow(node, Readout(2, ((2, probabilities[0]), (3, probabilities[1]))))
            self.assertEqual(len(node.children), expected)
            self.assertEqual(p.generation_counts[1]["proposed"], expected)
        # Top-k tie ordering need not agree with the argmax kernel's tie order.
        _, p, node = self.policy(branching="single")
        p._shallow(node, Readout(3, ((2, .4), (3, .4))))
        self.assertEqual(set(node.children), {2})

    def test_wait_defers_creation_but_keeps_parent_running_and_refreshes_feedback(self):
        c, p, node = self.policy(branching="margin", wait_top1=.2)
        existing = p._new(2, node, .9)
        p._shallow(node, Readout(2, ((2, .04), (3, .03))))
        self.assertEqual(set(node.children), {2})
        self.assertEqual(existing.weight, .04)
        self.assertEqual(p.generation_counts[1]["wait"], 1)
        c.prepare((p,))
        self.assertIn(node.key, {lane.key for lane in c.plan((p,))[0]})
        node.completed = 2
        p._shallow(node, Readout(3, ((3, .4), (4, .35))))
        self.assertEqual(p.generation_counts[2]["fork"], 1)
        self.assertIn(existing.key, p.nodes)
        self.assertEqual(existing.weight, 0.0)
        self.assertEqual(set(node.children), {2, 3, 4})

    def test_latest_checkpoint_preserves_target_readout_and_removes_early_reads(self):
        c, p, node = self.policy(checkpoints="last", branching="single")
        self.assertEqual(p.draft_depths, (2,))
        for completed, expected in ((0, None), (1, "draft"), (2, None), (3, "target")):
            node.completed = completed
            self.assertEqual(p.plan()[0].readout, expected)
        self.assertEqual(c.draft_depths, (2,))

    def test_exact_outputs_and_bounded_states_despite_confident_errors_and_waits(self):
        reqs = [Request("a", (1, 3, 1, 3), 24), Request("b", (4, 5), 18, eos_ids=frozenset((7,))),
                Request("c", (6, 3), 20)]
        for branching, wait, allocation, checkpoints, continuous in product(
                ("single", "margin", "all"), (0.0, .2), ("global", "independent"),
                ("all", "last"), (False, True)):
            with self.subTest(branching=branching, wait=wait, allocation=allocation,
                              checkpoints=checkpoints, continuous=continuous):
                requests = [replace(r, arrival_tick=i*3 if continuous else 0) for i, r in enumerate(reqs)]
                executor = BoundedOracle(15)
                executor.predict = controlled_prediction
                c = ForestController(4, (1, 2), config=ForestConfig(5, prune_nodes=4, branching=branching,
                                     wait_top1=wait, allocation=allocation, checkpoints=checkpoints),
                                     loopfill=dict(indexed=True))
                actual = Runtime(executor, 3, 15).run(requests, c.make_policy, batch_policy=c, continuous=continuous)
                expected = Runtime(OracleExecutor(controlled_prediction), 3, 3).run(
                    reqs, lambda r: GreedyPipeline(r, 4))
                self.assertEqual({k:r.tokens for k,r in actual.requests.items()},
                                 {k:r.tokens for k,r in expected.requests.items()})
                self.assertFalse(executor.nodes or executor.prompts)
                diagnostics = c.diagnostics()
                for key, work in diagnostics["work"].items():
                    self.assertEqual(work["committed"], 4*(len(actual.requests[key].tokens)-1))
                    self.assertEqual(work["executed"], work["committed"]+work["discarded"])
                    self.assertEqual(work["outstanding"], 0)

    def test_invalid_generation_information_cannot_silently_change_policy(self):
        for kwargs in (dict(branching="wrong"), dict(checkpoints="wrong"), dict(fork_margin=float("nan")),
                       dict(wait_top1=-1), dict(fork_mass=2), dict(branching="single")):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ForestConfig(**kwargs)
        for top in (((2,.2),), ((2,.2),(2,.1)), ((2,.2),(3,.3)), ((2,.8),(3,.7)), ((2,float("nan")),(3,.1))):
            _, p, node = self.policy(branching="margin")
            with self.subTest(top=top), self.assertRaises(ValueError):
                p._shallow(node, Readout(2, top))
        with self.assertRaises(ValueError):
            ForestController(4, (1,2), config=ForestConfig(5, prune_nodes=4, branching="margin"),
                             loopfill=dict(topk=1))
