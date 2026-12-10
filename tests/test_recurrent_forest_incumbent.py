from dataclasses import replace
from itertools import product
from unittest import TestCase

from bench.recurrent.forest import ForestConfig, ForestController
from bench.recurrent.policies import GreedyPipeline
from bench.recurrent.runtime import Readout, Request, Runtime
from test_recurrent_forest_depth_feedback import DepthOracle, prediction
from test_recurrent_runtime import OracleExecutor


class GapOracle(DepthOracle):
    def advance(self, batch):
        values = super().advance(batch)
        for lane in batch:
            if lane.compare_token is not None:
                read = values[lane.key]
                prefix, _ = self.nodes[lane.key]
                gap = 0.0 if read.token == lane.compare_token else (.05 if sum(prefix) % 2 else .25)
                values[lane.key] = replace(read, advantage=gap)
        return values


class EarlyGapOracle(GapOracle):
    def advance(self, batch):
        values = super().advance(batch)
        for lane in batch:
            if lane.readout == 'draft' and lane.loop == 1:
                previous = values[lane.key].token
                challenger = (previous + 1) % 67
                gap = (None if lane.compare_token is None else
                       .05 if lane.compare_token == previous else .25)
                values[lane.key] = Readout(challenger, ((challenger, .6), (previous, .3)), gap)
        return values


class IncumbentFeedbackTests(TestCase):
    def setup_policy(self, margin=.125, fast=False, candidates=4):
        cfg = ForestConfig(candidates + 1, prune_nodes=candidates, branching='single',
                           readout_depths=(1, 2, 3), incumbent_compare=True,
                           incumbent_margin=margin, fast_plan=fast)
        control = ForestController(4, (1, 2), config=cfg, loopfill=dict(suffix_budget=0))
        policy = control.make_policy(Request('a', (1, 2), 10)); policy.start(3)
        root = policy.nodes[policy.root]; root.completed = 1
        child = policy._new(4, root, .7); child.completed = 1
        return control, policy, root, child

    def test_comparison_captures_only_a_sole_previously_executed_child(self):
        for fast in (False, True):
            _, p, root, child = self.setup_policy(fast=fast)
            self.assertEqual(p.plan()[0].compare_token, 4)
            child.completed = 0
            self.assertIsNone(p.plan()[0].compare_token)
            child.completed = 1
            p._new(5, root, .1)
            self.assertIsNone(p.plan()[0].compare_token)

    def test_exact_old_child_gap_not_top2_proxy_and_boundary(self):
        # Existing token4 is rank3; a narrow Top1/Top2 margin is irrelevant.
        for gap, held in ((.05, True), (.125, False), (.25, False)):
            _, p, root, child = self.setup_policy()
            p.plan(); root.completed = 2
            p._shallow(root, Readout(5, ((5, .4), (6, .39)), gap))
            self.assertEqual(set(root.children), {4} if held else {4, 5})
            self.assertEqual(child.weight, .7 if held else 0)
            self.assertEqual(p.incumbent_feedback['held'], int(held))
            self.assertEqual(p.output, [3])

    def test_hold_expires_at_the_next_readout(self):
        _, p, root, child = self.setup_policy()
        p.plan(); root.completed = 2
        p._shallow(root, Readout(5, ((5, .6), (4, .3)), .05))
        p.plan(); root.completed = 3
        p._shallow(root, Readout(5, ((5, .6), (4, .3)), .25))
        self.assertEqual(set(root.children), {4, 5})
        self.assertEqual(child.weight, .3)
        self.assertEqual(p.incumbent_feedback['held'], 1)
        self.assertEqual(p.incumbent_feedback['allowed'], 1)

    def test_stale_child_binding_cannot_protect_another_branch(self):
        _, p, root, child = self.setup_policy()
        p.plan(); p.keep({root.key}); p._new(9, root, .8)
        root.completed = 2
        p._shallow(root, Readout(5, ((5, .6), (9, .3)), .05))
        self.assertEqual(set(root.children), {5, 9})
        self.assertEqual(p.incumbent_feedback['stale'], 1)
        self.assertEqual(p.incumbent_feedback['held'], 0)

    def test_held_child_remains_subject_to_ordinary_capacity_pruning(self):
        c, p, root, child = self.setup_policy(candidates=1)
        p.plan(); root.completed = 2
        p._shallow(root, Readout(5, ((5, .6), (4, .3)), .05))
        better = p._new(9, root, .99)
        removed = c.prepare((p,))
        self.assertIn(child.key, removed.discarded)
        self.assertEqual(set(root.children), {better.token})

    def test_full_target_rejects_held_subtree_without_any_margin_gate(self):
        _, p, root, child = self.setup_policy()
        descendant = p._new(8, child, .8); descendant.completed = 1
        p.plan(); root.completed = 2
        p._shallow(root, Readout(5, ((5, .6), (4, .3)), .05))
        root.completed = 3
        lanes = p.plan()
        root_lane = next(l for l in lanes if l.key == root.key)
        self.assertEqual(root_lane.readout, 'target')
        self.assertIsNone(root_lane.compare_token)
        reads = {l.key: Readout(9) if l.readout == 'target'
                 else Readout(7, ((7, .7), (6, .2)), .25) for l in lanes if l.readout}
        delta = p.step(lanes, reads)
        self.assertEqual(p.output, [3, 9])
        self.assertIn(child.key, delta.discarded)
        self.assertIn(descendant.key, delta.discarded)
        self.assertEqual(p.nodes[p.root].token, 9)
        self.assertEqual(p.incumbent_events[0]['target_token'], 9)
        self.assertFalse(p.incumbent_events[0]['parent_discarded_before_target'])

    def test_gather_only_preserves_stock_physical_work_and_commit_trace(self):
        requests = [Request('a', (1, 3, 1), 18), Request('b', (4, 5), 13), Request('c', (3, 9), 20)]
        for fast, allocation in product((False, True), ('global', 'independent')):
            runs = []
            for compare in (False, True):
                cfg = ForestConfig(5, prune_nodes=4, branching='single', readout_depths=(1, 2, 3),
                                   fast_plan=fast, allocation=allocation, incumbent_compare=compare)
                c = ForestController(4, (1, 2), config=cfg, loopfill=dict(suffix_budget=0))
                executor = GapOracle(15)
                result = Runtime(executor, 3, 15).run(requests, c.make_policy, batch_policy=c)
                lanes = [[replace(l, compare_token=None) for l in b] for b in executor.batches]
                runs.append((result, lanes, executor.commits, executor.discarded, c.diagnostics()['work']))
            a, b = runs
            self.assertEqual({k: v.tokens for k, v in a[0].requests.items()},
                             {k: v.tokens for k, v in b[0].requests.items()})
            self.assertEqual(a[1:], b[1:])

    def test_holds_preserve_ar_causality_eos_arrivals_and_work_conservation(self):
        reqs = [Request('a', (1, 3, 1), 18), Request('b', (4, 5), 13, eos_ids=frozenset((7,))),
                Request('c', (3, 9), 20)]
        for fast, allocation, continuous in product((False, True), ('global', 'independent'), (False, True)):
            cfg = ForestConfig(5, prune_nodes=4, branching='single', readout_depths=(1, 2, 3),
                               fast_plan=fast, allocation=allocation, incumbent_compare=True,
                               incumbent_margin=.125)
            c = ForestController(4, (1, 2), config=cfg, loopfill=dict(suffix_budget=0))
            executor = GapOracle(15)
            rs = [replace(r, arrival_tick=i*3 if continuous else 0) for i, r in enumerate(reqs)]
            result = Runtime(executor, 3, 15).run(rs, c.make_policy, batch_policy=c, continuous=continuous)
            expected = Runtime(OracleExecutor(prediction), 3, 3).run(reqs, lambda r: GreedyPipeline(r, 4))
            self.assertEqual({k: r.tokens for k, r in result.requests.items()},
                             {k: r.tokens for k, r in expected.requests.items()})
            report = c.diagnostics()
            self.assertGreater(sum(s['held'] for s in report['incumbent_feedback'].values()), 0)
            events = [e for rows in report['incumbent_events'].values() for e in rows]
            self.assertTrue(all(e['child_loops_at_plan'] > 0 for e in events))
            self.assertTrue(all(e['target_token'] is not None or e['parent_discarded_before_target']
                                for e in events))
            self.assertTrue(all(not e['held'] or e['gap'] < .125 for e in events))
            for w in report['work'].values():
                self.assertEqual(w['executed'], w['committed'] + w['discarded'])
                self.assertEqual(w['outstanding'], 0)
            self.assertFalse(executor.prompts or executor.nodes)

    def test_missing_or_invalid_exact_gap_fails_instead_of_using_top2(self):
        for gap in (None, float('inf'), float('nan'), -.1):
            _, p, root, _ = self.setup_policy(); p.plan(); root.completed = 2
            with self.assertRaisesRegex(ValueError, 'exact finite nonnegative'):
                p._shallow(root, Readout(5, ((5, .6), (4, .3)), gap))

    def test_configuration_is_explicit_bounded_and_ouro_only(self):
        for change in (dict(incumbent_compare=1), dict(incumbent_margin=True),
                       dict(incumbent_margin=-.1), dict(incumbent_margin=float('nan')),
                       dict(incumbent_margin=float('inf')), dict(branching='all'),
                       dict(skip_feedback_confidence=.8), dict(feedback_decay=.9)):
            options = dict(cells_per_request=5, prune_nodes=4, branching='single', incumbent_compare=True)
            with self.assertRaises(ValueError): ForestConfig(**(options | change))
        with self.assertRaises(ValueError): ForestConfig(incumbent_margin=.125)
        cfg = ForestConfig(5, prune_nodes=4, branching='single', incumbent_compare=True)
        for depth, depths in ((32, (8, 16)), (4, (1, 2))):
            with self.assertRaisesRegex(ValueError, 'Ouro T4'):
                ForestController(depth, depths, config=cfg)

    def test_development_controls_share_stock_budget_and_reject_huginn_before_loading(self):
        from scripts.probe_forest import ARMS, BULK_QUIET_ARMS, probe_depths
        base = ARMS['load_joint16_ouro'][2]
        for label, margin in (('gather', None), ('hold0125', .125)):
            name = 'load_joint16_ouro_incumbent_' + label
            cfg = ARMS[name][2]
            self.assertEqual(cfg, dict(base, incumbent_compare=True, incumbent_margin=margin))
            self.assertNotIn(name, BULK_QUIET_ARMS)
            self.assertEqual(probe_depths('ouro-1.4b', [name]), (4, (1, 2, 3)))
            with self.assertRaisesRegex(ValueError, 'Ouro T4'):
                probe_depths('huginn-3.5b', [name])

    def early_policy(self, margin=.125):
        cfg = ForestConfig(5, prune_nodes=4, branching='single', readout_depths=(1, 2, 3),
                           winner_only_feedback=True, min_confidence=1e-12,
                           incumbent_compare=True, incumbent_margin=margin, incumbent_min_completed=0)
        c = ForestController(4, (1, 2), config=cfg, loopfill=dict(suffix_budget=0))
        p = c.make_policy(Request('a', (1, 2), 10)); p.start(3)
        root = p.nodes[p.root]; root.completed = 1
        child = p._new(4, root, .7)
        return c, p, root, child

    def test_early_hold_requires_the_planned_child_to_actually_execute(self):
        c, p, root, child = self.early_policy()
        lanes = p.plan(); self.assertEqual(lanes[0].compare_token, 4)
        root.completed = 2; child.completed = 1
        p._shallow(root, Readout(5, ((5, .6), (4, .3)), .05))
        c.prepare((p,))
        self.assertEqual(set(root.children), {4})
        self.assertEqual(p.incumbent_events[0]['child_loops_at_plan'], 0)
        self.assertEqual(p.incumbent_events[0]['child_loops_at_readout'], 1)
        # A comparison cannot be used if the child did not actually run.
        _, p, root, child = self.early_policy(); p.plan(); root.completed = 2
        p._shallow(root, Readout(5, ((5, .6), (4, .3)), .05))
        self.assertEqual(p.incumbent_feedback['held'], 0)
        self.assertEqual(p.incumbent_feedback['stale'], 1)
        # No scheduled first loop means no comparison is requested at all.
        _, p, root, child = self.early_policy()
        root_lane, = [l for l in p.plan() if l.key == root.key]
        root_lane, = p._gate_feedback((replace(root_lane, compare_token=None),))
        self.assertIsNone(root_lane.compare_token)

    def test_exclusive_challenger_discards_old_work_before_another_forward(self):
        c, p, root, child = self.early_policy()
        descendant = p._new(8, child, .8)
        p.plan(); root.completed = 2; child.completed = 1
        p._shallow(root, Readout(5, ((5, .6), (4, .3)), .25))
        delta = c.prepare((p,))
        self.assertEqual(set(root.children), {5})
        self.assertIn(child.key, delta.discarded)
        self.assertIn(descendant.key, delta.discarded)
        self.assertEqual(p.discarded_cells, 1)
        self.assertEqual(p.output, [3])

    def test_early_exclusive_modes_preserve_ar_and_gather_only_physical_work(self):
        reqs = [Request('a', (1, 3, 1), 18), Request('b', (4, 5), 13, eos_ids=frozenset((7,))),
                Request('c', (3, 9), 20)]
        expected = Runtime(OracleExecutor(prediction), 3, 3).run(reqs, lambda r: GreedyPipeline(r, 4))
        for fast, allocation, continuous in product((False, True), ('global', 'independent'), (False, True)):
            snapshots = []
            for compare, margin in ((False, None), (True, None), (True, .125)):
                cfg = ForestConfig(5, prune_nodes=4, branching='single', readout_depths=(1, 2, 3),
                    fast_plan=fast, allocation=allocation, winner_only_feedback=True, min_confidence=1e-12,
                    incumbent_compare=compare, incumbent_margin=margin, incumbent_min_completed=0 if compare else 1)
                c = ForestController(4, (1, 2), config=cfg, loopfill=dict(suffix_budget=0))
                executor = EarlyGapOracle(15)
                rs = [replace(r, arrival_tick=i*3 if continuous else 0) for i, r in enumerate(reqs)]
                actual = Runtime(executor, 3, 15).run(rs, c.make_policy, batch_policy=c, continuous=continuous)
                self.assertEqual({k: r.tokens for k, r in actual.requests.items()},
                                 {k: r.tokens for k, r in expected.requests.items()})
                snapshots.append(([[replace(l, compare_token=None) for l in b] for b in executor.batches],
                                  executor.commits, executor.discarded, c.diagnostics()['work']))
                for w in c.diagnostics()['work'].values():
                    self.assertEqual(w['executed'], w['committed'] + w['discarded'])
                self.assertFalse(executor.nodes or executor.prompts)
                if margin is not None:
                    events = [e for es in c.diagnostics()['incumbent_events'].values() for e in es]
                    self.assertTrue(any(e['child_loops_at_plan'] == 0 and e['held'] for e in events))
            self.assertEqual(snapshots[0], snapshots[1])

    def test_early_comparison_configuration_and_aliases_are_explicit(self):
        from scripts.probe_forest import ARMS, probe_depths
        for value in (True, -1, 2, .5, None):
            with self.assertRaises(ValueError): ForestConfig(incumbent_min_completed=value)
        with self.assertRaises(ValueError): ForestConfig(incumbent_min_completed=0)
        with self.assertRaises(ValueError):
            ForestConfig(5, prune_nodes=4, branching='single', incumbent_compare=True, incumbent_min_completed=0)
        for name in ('ouro_exclusive_stock', 'ouro_exclusive', 'ouro_exclusive_gather', 'ouro_exclusive_hold0125'):
            self.assertEqual(ARMS[name][1]['suffix_budget'], 0)
            self.assertEqual(probe_depths('ouro-1.4b', [name]), (4, (1, 2, 3)))
            with self.assertRaisesRegex(ValueError, 'Ouro'):
                probe_depths('huginn-3.5b', [name])

    def test_prior_measured_incumbent_modes_match_their_actual_producer(self):
        import subprocess, sys, types
        from dataclasses import fields
        from bench.common import ROOT
        from scripts.probe_forest import ARMS
        source = subprocess.check_output(['git', '-C', str(ROOT), 'show',
                                         '1725035973f47739959416be71df49b1627a362a:bench/recurrent/forest.py'])
        name = 'bench.recurrent._incumbent_1725035_forest'
        old = types.ModuleType(name); old.__package__ = 'bench.recurrent'; sys.modules[name] = old
        self.addCleanup(sys.modules.pop, name, None)
        exec(compile(source, '1725035:bench/recurrent/forest.py', 'exec'), old.__dict__)
        for label in ('load_joint16_ouro', 'load_joint16_ouro_incumbent_gather',
                      'load_joint16_ouro_incumbent_hold0125'):
            _, options, cfg = ARMS[label]
            snapshots = []
            for config_type, controller_type in ((old.ForestConfig, old.ForestController),
                                                 (ForestConfig, ForestController)):
                accepted = {f.name for f in fields(config_type)}
                c = controller_type(4, (1, 2), config=config_type(**{k: v for k, v in cfg.items() if k in accepted}),
                                    loopfill=options)
                e = GapOracle(98)
                Runtime(e, 2, 98).run([Request('a', (1, 3, 1), 18), Request('b', (4, 5), 13)],
                                     c.make_policy, batch_policy=c)
                d = c.diagnostics()
                snapshots.append((e.batches, e.commits, e.discarded, d['work'],
                                  d.get('incumbent_feedback'), d.get('incumbent_events')))
            self.assertEqual(snapshots[0], snapshots[1], label)
