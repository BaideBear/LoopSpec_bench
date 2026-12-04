from dataclasses import replace
from itertools import product
from unittest import TestCase

from bench.recurrent.forest import ForestConfig, ForestController
from bench.recurrent.policies import GreedyPipeline
from bench.recurrent.runtime import Readout, Request, Runtime
from test_recurrent_forest_depth_feedback import DepthOracle, prediction
from test_recurrent_runtime import OracleExecutor


def config(unit=False, **changes):
    options = dict(cells_per_request=4, prune_nodes=3, branching='single', readout_depths=(1, 2, 3),
                   winner_only_feedback=True, min_confidence=1e-300, argmax_winner=True,
                   unit_winner_scores=unit)
    return ForestConfig(**(options | changes))


class ScoreOracle(DepthOracle):
    def __init__(self, bound, ties=False):
        super().__init__(bound); self.ties = ties

    def advance(self, batch):
        values = super().advance(batch)
        for lane in batch:
            if lane.readout == 'draft':
                r = values[lane.key]
                top = (((r.token + 1) % 67, 1/3), ((r.token + 2) % 67, 1/3)) if self.ties else r.top
                values[lane.key] = replace(r, top=top if lane.topk else ())
        return values


class UnitScoreTests(TestCase):
    def test_normalized_and_unit_argmax_have_identical_work_even_when_top2_omits_argmax(self):
        requests = [Request('a', (1, 3, 1), 18), Request('b', (4, 5), 13, eos_ids=frozenset((7,))),
                    Request('c', (3, 9), 20)]
        expected = Runtime(OracleExecutor(prediction), 3, 3).run(requests, lambda r: GreedyPipeline(r, 4))
        for ties, fast, allocation, continuous in product((False, True), (False, True),
                                                        ('global', 'independent'), (False, True)):
            snapshots = []
            for unit in (False, True):
                c = ForestController(4, (1, 2), config=config(unit, fast_plan=fast, allocation=allocation),
                                     loopfill=dict(suffix_budget=0))
                e = ScoreOracle(12, ties)
                rs = [replace(r, arrival_tick=i*3 if continuous else 0) for i, r in enumerate(requests)]
                result = Runtime(e, 3, 12).run(rs, c.make_policy, batch_policy=c, continuous=continuous)
                self.assertEqual({k: r.tokens for k, r in result.requests.items()},
                                 {k: r.tokens for k, r in expected.requests.items()})
                self.assertTrue(all(l.topk == (0 if unit else 2) for b in e.batches for l in b if l.readout == 'draft'))
                d = c.diagnostics(); self.assertLessEqual(d['pruning']['max_request_candidates'], 3)
                snapshots.append(([[replace(l, topk=0) for l in b] for b in e.batches], e.commits,
                                  e.discarded, d['work'], d['generation']))
                self.assertFalse(e.nodes or e.prompts)
            self.assertEqual(snapshots[0], snapshots[1])

    def test_ordinary_top2_tie_policy_is_not_silently_called_argmax_equivalent(self):
        for argmax, unit, expected in ((False, False, 2), (True, False, 7), (True, True, 7)):
            c = ForestController(4, (1, 2), config=config(unit, argmax_winner=argmax),
                                 loopfill=dict(suffix_budget=0))
            p = c.make_policy(Request('a', (1,), 10)); p.start(3)
            root = p.nodes[p.root]; root.completed = 1
            p._shallow(root, Readout(7, () if unit else ((2, .3), (3, .3))))
            self.assertEqual(set(root.children), {expected})
            self.assertEqual(p.output, [3])

    def test_unit_mode_rejects_a_backend_that_still_returns_top2(self):
        c = ForestController(4, (1, 2), config=config(True), loopfill=dict(suffix_budget=0))
        p = c.make_policy(Request('a', (1,), 10)); p.start(3)
        with self.assertRaisesRegex(ValueError, 'must not request'):
            p._shallow(p.nodes[p.root], Readout(7, ((7, .8), (8, .1))))

    def test_structural_proof_scope_is_explicit_and_model_specific(self):
        for change in (dict(unit_winner_scores=1), dict(argmax_winner=1), dict(argmax_winner=False),
                       dict(min_confidence=1e-12), dict(prune_nodes=2, cells_per_request=3),
                       dict(skip_feedback_confidence=.8), dict(minimum_candidates=16),
                       dict(suffix_max_active=2), dict(incumbent_compare=True), dict(winner_only_feedback=False)):
            with self.assertRaises(ValueError): config(True, **change)
        with self.assertRaises(ValueError): ForestController(4, (1, 2), config=config(True))
        with self.assertRaises(ValueError): ForestController(32, (8, 16), config=config(False))
        from scripts.probe_forest import ARMS, probe_depths
        for label in ('ouro_readout_top2', 'ouro_readout_argmax', 'ouro_readout_unit'):
            self.assertEqual(ARMS[label][1]['suffix_budget'], 0)
            self.assertEqual(probe_depths('ouro-1.4b', [label]), (4, (1, 2, 3)))
            with self.assertRaisesRegex(ValueError, 'Ouro'):
                probe_depths('huginn-3.5b', [label])
