from dataclasses import replace
from itertools import product
from math import nextafter
from unittest import TestCase

from bench.recurrent.ambiguity import AmbiguityController
from bench.recurrent.forest import ForestController
from bench.recurrent.policies import GreedyPipeline
from bench.recurrent.runtime import Readout, Request, Runtime
from test_recurrent_forest_incumbent import EarlyGapOracle
from test_recurrent_forest_unit_scores import config
from test_recurrent_forest_depth_feedback import prediction
from test_recurrent_runtime import OracleExecutor


class RawGapOracle(EarlyGapOracle):
    def advance(self, batch):
        values = super().advance(batch)
        return {key: replace(value, top=()) for key, value in values.items()}


class AmbiguityTests(TestCase):
    def policy(self, allocation='global', margin=.125):
        c = AmbiguityController(allocation=allocation, margin=margin)
        p = c.make_policy(Request('a', (1, 2), 12)); p.start(3)
        root = p.nodes[p.root]; root.completed = 2
        old = p._new(5, root, 1.0); old.completed = 1
        return c, p, root, old

    def test_weak_old_child_is_optional_while_new_argmax_is_primary(self):
        for gap, offered in ((0, True), (.05, True), (.125, False), (.25, False)):
            c, p, root, old = self.policy()
            p.plan(); root.completed = 3; old.completed = 2
            p._shallow(root, Readout(4, advantage=gap))
            new = p.nodes[root.children[4]]
            self.assertEqual(new.weight, 1)
            self.assertEqual(old.weight > 0, offered)
            self.assertLess(old.weight, 1)
            self.assertEqual(p.primary_path(), (new.key,))
            self.assertEqual(p.output, [3])
            c.prepare((p,))
            if offered: self.assertTrue(p.ambiguity_events[0]['survived_next_prepare'])

    def test_global_budget_really_borrows_spare_slots_and_keeps_every_primary(self):
        for allocation in ('global', 'independent'):
            c, p, root, old = self.policy(allocation)
            grand = p._new(8, old, 1.0)
            p.plan(); root.completed = 3; old.completed = 2; grand.completed = 1
            p._new(9, grand, 1.0)
            p._shallow(root, Readout(4, advantage=.05))
            empty = c.make_policy(Request('b', (4,), 12)); empty.start(6)
            primary = p.primary_path()
            c.prepare((p, empty))
            self.assertTrue(set(primary) <= p.nodes.keys())
            self.assertIn(empty.root, empty.nodes)
            self.assertLessEqual(len(p.nodes) + len(empty.nodes), 8)
            if allocation == 'global':
                self.assertEqual(len(p.nodes) - 1, 4)
                self.assertEqual(c.ambiguity_budget['borrowed_optional_nodes'], 1)
                self.assertEqual(c.ambiguity_budget['borrowing_passes'], 1)
            else:
                self.assertEqual(len(p.nodes) - 1, 3)
                self.assertEqual(c.ambiguity_budget['borrowed_optional_nodes'], 0)

    def test_zero_gap_optional_edge_cannot_win_a_primary_tie(self):
        c, p, root, old = self.policy('independent')
        p.plan(); root.completed = 3; old.completed = 2
        p._shallow(root, Readout(4, advantage=0.0))
        new = p.nodes[root.children[4]]
        first = p._new(10, new, 1.0); p._new(11, first, 1.0)
        self.assertEqual(old.weight, nextafter(1.0, 0.0))
        primary = p.primary_path(); self.assertEqual(len(primary), 3)
        c.prepare((p,))
        self.assertTrue(set(primary) <= p.nodes.keys())
        self.assertNotIn(old.key, p.nodes)

    def test_comparator_uses_actual_most_invested_child_and_rejects_stale_or_unexecuted(self):
        _, p, root, old = self.policy()
        other = p._new(7, root, .9); other.completed = 0
        self.assertEqual(next(l for l in p.plan() if l.key == root.key).compare_token, old.token)
        p.keep({root.key}); root.completed = 3
        p._shallow(root, Readout(4, advantage=.05))
        self.assertEqual(p.ambiguity_counts['stale'], 1)
        self.assertEqual(p.ambiguity_counts['offered'], 0)
        _, p, root, old = self.policy(); old.completed = 0
        p.plan(); root.completed = 3  # The scheduled old child never actually advanced.
        p._shallow(root, Readout(4, advantage=.05))
        self.assertEqual(p.ambiguity_counts['stale'], 1)

    def test_missing_or_invalid_exact_gap_is_never_replaced_with_a_probability_proxy(self):
        for gap in (None, -.1, float('nan'), float('inf')):
            _, p, root, old = self.policy(); p.plan(); root.completed = 3
            with self.assertRaisesRegex(ValueError, 'exact logit gap'):
                p._shallow(root, Readout(4, advantage=gap))

    def test_target_rejects_optional_subtree_and_resolves_its_observation(self):
        c, p, root, old = self.policy(); p.plan(); root.completed = 3; old.completed = 2
        p._shallow(root, Readout(4, advantage=.05)); c.prepare((p,))
        lanes = p.plan(); values = {}
        for l in lanes:
            if l.readout == 'target': values[l.key] = Readout(9)
            elif l.readout: values[l.key] = Readout(7, advantage=0 if l.compare_token == 7 else .25)
        result = p.step(lanes, values)
        self.assertEqual(p.output, [3, 9])
        self.assertIn(old.key, result.discarded)
        self.assertEqual(p.ambiguity_events[0]['target_token'], 9)
        self.assertFalse(p.ambiguity_events[0]['parent_discarded_before_target'])

    def test_eos_closes_an_offer_without_inventing_a_later_prepare(self):
        c, p, root, old = self.policy()
        p.request = replace(p.request, eos_ids=frozenset((9,)))
        p.plan(); root.completed = 3; old.completed = 2
        p._shallow(root, Readout(4, advantage=.05))
        lanes = p.plan(); values = {l.key: Readout(9) if l.readout == 'target'
                                   else Readout(7, advantage=.25) for l in lanes if l.readout}
        p.step(lanes, values)
        self.assertEqual(p.stop, 'eos')
        event = p.ambiguity_events[0]
        self.assertEqual(event['target_token'], 9)
        self.assertFalse(event['survived_next_prepare'])
        self.assertEqual(event['prepare_observation'], 'terminated_before_next_prepare')
        self.assertFalse(p.pending_prepare)

    def test_zero_margin_matches_unit_control_at_each_physical_lane_and_retention(self):
        requests = [Request('a', (1, 3, 1), 18), Request('b', (4, 5), 13)]
        for fast, allocation in product((False, True), ('global', 'independent')):
            snapshots = []
            for zero in (False, True):
                c = (AmbiguityController(margin=0, allocation=allocation, fast_plan=fast) if zero else
                     ForestController(4, (1, 2), config=config(True, fast_prepare=True,
                         fast_plan=fast, allocation=allocation, event_accounting=True),
                         loopfill=dict(nodes=16, indexed=True, topk=2, suffix_budget=0, scale=.7, requery=True)))
                e = RawGapOracle(8)
                result = Runtime(e, 2, 8).run(requests, c.make_policy, batch_policy=c)
                snapshots.append(([[replace(l, compare_token=None) for l in b] for b in e.batches],
                    e.commits, e.discarded, c.diagnostics()['work'],
                    {k: v.tokens for k, v in result.requests.items()}))
                if zero: self.assertEqual(sum(s['offered'] for s in c.diagnostics()['ambiguity_feedback'].values()), 0)
            self.assertEqual(snapshots[0], snapshots[1])

    def test_ar_equality_causality_eos_arrivals_and_cell_conservation(self):
        reqs = [Request('a', (1, 3, 1), 18), Request('b', (4, 5), 13, eos_ids=frozenset((7,))),
                Request('c', (3, 9), 20)]
        expected = Runtime(OracleExecutor(prediction), 3, 3).run(reqs, lambda r: GreedyPipeline(r, 4))
        for fast, allocation, continuous in product((False, True), ('global', 'independent'), (False, True)):
            c = AmbiguityController(fast_plan=fast, allocation=allocation)
            e = RawGapOracle(12)
            rs = [replace(r, arrival_tick=i*3 if continuous else 0) for i, r in enumerate(reqs)]
            result = Runtime(e, 3, 12).run(rs, c.make_policy, batch_policy=c, continuous=continuous)
            self.assertEqual({k: r.tokens for k, r in result.requests.items()},
                             {k: r.tokens for k, r in expected.requests.items()})
            report = c.diagnostics()
            self.assertGreater(sum(s['offered'] for s in report['ambiguity_feedback'].values()), 0)
            for counts in report['work'].values():
                self.assertEqual(counts['executed'], counts['committed'] + counts['discarded'])
            events = [e for es in report['ambiguity_events'].values() for e in es]
            self.assertTrue(all(e['target_token'] is not None or e['parent_discarded_before_target'] for e in events))
            self.assertTrue(all(e['survived_next_prepare'] is not None for e in events if e['offered']))
            if allocation == 'global' and not continuous:
                self.assertGreater(report['ambiguity_budget']['borrowing_passes'], 0)
                self.assertGreater(report['ambiguity_budget']['executed_borrowed_cells'], 0)
            if allocation == 'independent':
                self.assertEqual(report['ambiguity_budget']['executed_borrowed_cells'], 0)
            self.assertEqual(report['ambiguity_budget']['executed_optional_cells'],
                             report['ambiguity_budget']['optional_candidate_steps'])
            self.assertFalse(e.prompts or e.nodes)

    def test_benchmark_dispatch_and_probe_allocate_the_actual_r3_checkpoint(self):
        from bench.recurrent.benchmark import run_arm
        from scripts.probe_forest import probe_depths
        for arm in ('ambiguity_zero3', 'ambiguity_local3', 'ambiguity_global3'):
            self.assertEqual(probe_depths('ouro-1.4b', [arm]), (4, (1, 2, 3)))
            with self.assertRaisesRegex(ValueError, 'Ouro'): probe_depths('huginn-3.5b', [arm])
            _, d = run_arm(Runtime(RawGapOracle(8), 2, 8), [Request('a', (1, 3), 12), Request('b', (4, 5), 12)],
                              arm, 1, loopfill=dict(suffix_budget=0))
            self.assertIn('ambiguity_budget', d['forest'])
        for bad in (True, -1, float('nan'), float('inf')):
            with self.assertRaises(ValueError): AmbiguityController(margin=bad)
        with self.assertRaises(ValueError): AmbiguityController(32)
        with self.assertRaises(ValueError): AmbiguityController(loopfill=dict(suffix_budget=4))
