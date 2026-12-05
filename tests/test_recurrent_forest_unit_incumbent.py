from dataclasses import replace
from itertools import product
from unittest import TestCase

import torch

from bench.common import ROOT, digest
from bench.recurrent.forest import ForestConfig, ForestController
from bench.recurrent.forest_evaluation import unseal
from bench.recurrent.ouro import OuroExecutor
from bench.recurrent.runtime import Readout, Request, Runtime
from scripts.probe_forest import ARMS
from scripts.run_ouro_unit_margin_controls import ORDER, profiles_for
from test_recurrent_ouro import tiny_ouro, dense_recurrent


class RecordingExecutor(OuroExecutor):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.lanes = []
        self.retentions = []

    def advance(self, batch):
        self.lanes.append(tuple(batch))
        return super().advance(batch)

    def retain(self, delta):
        self.retentions.append(delta)
        return super().retain(delta)


class UnitIncumbentTests(TestCase):
    def test_tensor_kv_outputs_match_dense_and_fast_path_preserves_every_lane_and_retention(self):
        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous)
        requests = [Request('a', (1, 4, 1, 4), 14), Request('b', (8, 2), 11)]
        for ties, continuous in product((False, True), repeat=2):
            model = tiny_ouro()
            if ties:
                with torch.no_grad():
                    model.lm_head.weight.zero_()
            expected = {}
            with torch.inference_mode():
                for r in requests:
                    tokens = []
                    for _ in range(r.max_new_tokens):
                        hidden, _ = dense_recurrent(model, r.prompt+tuple(tokens), 4)
                        tokens.append(int(model.lm_head(hidden[-1][-1]).argmax()))
                    expected[r.request_id] = tuple(tokens)
                snapshots = []
                for fast in (False, True):
                    label = 'ouro_readout_unit_hold0125'+('_fast' if fast else '')
                    _, options, cfg = ARMS[label]
                    controller = ForestController(4, (1, 2), config=ForestConfig(**cfg), loopfill=options)
                    executor = RecordingExecutor(model, 4, capacity=160)
                    rs = [replace(r, arrival_tick=i*3 if continuous else 0) for i,r in enumerate(requests)]
                    result = Runtime(executor, 2, 8).run(
                        rs, controller.make_policy, batch_policy=controller, continuous=continuous)
                    self.assertEqual({k:r.tokens for k,r in result.requests.items()}, expected)
                    self.assertFalse(executor.sequences)
                    self.assertEqual(sorted(executor.free), list(range(160)))
                    self.assertTrue(all(l.topk == 0 for lanes in executor.lanes
                                        for l in lanes if l.readout == 'draft'))
                    self.assertTrue(any(l.compare_token is not None for lanes in executor.lanes for l in lanes))
                    d = controller.diagnostics()
                    self.assertLessEqual(d['pruning']['max_request_candidates'], 3)
                    self.assertTrue(all(w['executed'] == w['committed']+w['discarded']
                                        and not w['outstanding'] for w in d['work'].values()))
                    snapshots.append((executor.lanes, executor.retentions, d['work'], d['incumbent_feedback']))
                self.assertEqual(snapshots[0], snapshots[1])

    def test_unit_marker_floor_handles_zero_ancestor_and_ignores_root_weight(self):
        _, options, cfg = ARMS['ouro_readout_unit_fast']
        controller = ForestController(4, (1, 2), config=ForestConfig(**cfg), loopfill=options)
        policy = controller.make_policy(Request('a', (1, 2), 12))
        policy.start(3)
        root = policy.nodes[policy.root]
        root.weight = 0
        child = policy._new(4, root, 1)
        policy._new(5, child, 1)
        self.assertTrue(controller._passes_floor([policy]))
        child.weight = 0
        self.assertFalse(controller._passes_floor([policy]))
        child.weight = .5
        with self.assertRaisesRegex(ValueError, 'zero or one'):
            controller._passes_floor([policy])

    def test_unit_margin_scope_remains_explicit(self):
        _, options, cfg = ARMS['ouro_readout_unit_hold0125']
        for change in (dict(incumbent_margin=None), dict(incumbent_min_completed=1),
                       dict(unit_winner_scores=False)):
            with self.assertRaises(ValueError):
                ForestConfig(**(cfg | change))
        controller = ForestController(4, (1, 2), config=ForestConfig(**cfg), loopfill=options)
        self.assertEqual(controller.config.incumbent_margin, .125)

    def test_first_loop_comparison_holds_only_strictly_below_exact_margin(self):
        _, options, cfg = ARMS['ouro_readout_unit_hold0125']
        for gap, held in ((.124999, True), (.125, False), (.125001, False)):
            controller = ForestController(4, (1, 2), config=ForestConfig(**cfg), loopfill=options)
            policy = controller.make_policy(Request('a', (1, 2), 12))
            policy.start(3)
            root = policy.nodes[policy.root]
            root.completed = 1
            child = policy._new(7, root, 1)
            lanes = policy.plan()
            parent_lane, = [lane for lane in lanes if lane.key == root.key]
            self.assertEqual(child.completed, 0)
            self.assertEqual(parent_lane.compare_token, 7)
            root.completed += 1
            child.completed += 1
            policy._shallow(root, Readout(8, advantage=gap))
            self.assertEqual(policy.incumbent_feedback['held'], int(held))
            self.assertEqual(child.weight, 1 if held else 0)
            self.assertEqual(8 in root.children, not held)
            self.assertEqual(policy.output, [3])

    def test_screen_preserves_original_baselines_and_only_declared_factors_differ(self):
        root = ROOT/'docs/research/global_speculation_forest/experiments/20261204-frozen64-ouro14-d1-historical'
        for batch in (16, 64):
            cell = unseal(root/f'b{batch}.json.gz')['cell']
            before = digest(cell)
            p = profiles_for(cell)
            self.assertEqual(tuple(p), ORDER)
            for name in ORDER[:10]:
                self.assertEqual(digest(p[name]), digest(cell['arms'][name]))
            for regular, fast in (('forest_unit', 'forest_unit_fast'), ('unit_hold', 'unit_hold_fast')):
                self.assertEqual(p[fast]['config'], dict(p[regular]['config'], fast_plan=True))
                self.assertEqual(p[regular]['loopfill'], p[fast]['loopfill'])
            hold = p['unit_hold']['config']
            self.assertEqual(hold['incumbent_margin'], .125)
            self.assertEqual(hold['incumbent_min_completed'], 0)
            self.assertTrue(hold['unit_winner_scores'])
            self.assertEqual(digest(cell), before)
        with self.assertRaises(ValueError):
            profiles_for(unseal(root/'b1.json.gz')['cell'])

    def test_ouro26_qualification_is_explicit_and_does_not_relabel_the_model(self):
        from copy import deepcopy
        from scripts.run_ouro26_unit_margin_controls import profiles_for as ouro26_profiles
        root = ROOT/'docs/research/global_speculation_forest/experiments/20261204-frozen64-ouro14-d1-historical'
        cell = deepcopy(unseal(root/'b16.json.gz')['cell'])
        with self.assertRaises(ValueError):
            ouro26_profiles(cell)
        cell['model'] = 'ouro-2.6b'  # Metadata-only fixture, never used for model inference.
        before = digest(cell)
        with self.assertRaises(ValueError):
            profiles_for(cell)
        qualified = ouro26_profiles(cell)
        self.assertEqual(tuple(qualified), ORDER)
        self.assertEqual(cell['model'], 'ouro-2.6b')
        self.assertEqual(digest(cell), before)
        for name in ORDER[:10]:
            self.assertEqual(digest(qualified[name]), digest(cell['arms'][name]))

    def test_common_slot_arena_reserves_actual_input_and_all_baseline_rows(self):
        from scripts.run_ouro_mid_controls import control_arena
        root = ROOT/'docs/research/global_speculation_forest/experiments/20261204-frozen64-ouro14-d1-historical'
        cell = unseal(root/'b16.json.gz')['cell']
        profiles = profiles_for(cell)
        records = {'short': ((1, 2), {}), 'long': ((1,)*200, {})}
        slots = [('short',)*16, ('long',)*16]
        before = digest(cell)
        full = control_arena(cell, profiles, 'unit_hold_fast', slots, records)
        actual = control_arena(cell, profiles, 'unit_hold_fast', slots, records, slot_only=True)
        self.assertEqual(actual['rows'], full['rows'])
        self.assertEqual(actual['stored_readout_depths'], full['stored_readout_depths'])
        self.assertEqual(actual['actual_readout_depths'], full['actual_readout_depths'])
        self.assertGreaterEqual(actual['logical_slots'], 16*(2+128)+actual['rows'])
        self.assertEqual(full['logical_slots']-actual['logical_slots'], 16*(200-2))
        self.assertEqual(digest(cell), before)
