from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase

import torch

from bench.common import ROOT, digest
from bench.recurrent.forest import ForestConfig, ForestController
from bench.recurrent.forest_evaluation import unseal
from bench.recurrent.ouro import OuroExecutor
from bench.recurrent.runtime import Readout, Request, Runtime
from bench.recurrent.sglang_ouro import SGLangOuroExecutor
from scripts.probe_forest import ARMS, probe_depths
from scripts.run_ouro_depth_breadth_controls import ORDER, profiles_for
from test_recurrent_ouro import tiny_ouro, dense_recurrent


class Recorder(OuroExecutor):
    def __init__(self, *args, controller=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.controller = controller
        self.calls = []
        self.head_rows = []
        self.advancing = False
        self.head_hook = self.model.lm_head.register_forward_pre_hook(self.head)

    def head(self, module, args):
        if self.advancing:
            self.head_rows.append(args[0].shape[0])

    def advance(self, batch):
        depths = (self.controller.depth_control['transitions'][-1]['draft_depths']
                  if self.controller and self.controller.config.readout_bands else None)
        self.calls.append((tuple(batch), depths))
        self.advancing = True
        try:
            return super().advance(batch)
        finally:
            self.advancing = False


class ReadoutBandTests(TestCase):
    def setUp(self):
        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous)

    def run_candidate(self, label, requests, capacity, *, quiet=1, fast_plan=False):
        model = tiny_ouro()
        _, options, cfg = ARMS[label]
        cfg = dict(cfg, fast_plan=fast_plan)
        controller = ForestController(4, (1, 2), config=ForestConfig(**cfg), loopfill=options)
        executor = Recorder(model, 4, capacity=512, controller=controller)
        try:
            with torch.inference_mode():
                result = Runtime(executor, capacity, 80, quiet_window=quiet).run(
                    requests, controller.make_policy, batch_policy=controller, continuous=quiet == 1)
            self.assertFalse(executor.sequences)
            self.assertEqual(sorted(executor.free), list(range(512)))
            self.assertEqual(sum(executor.head_rows), sum(
                lane.readout is not None for lanes, _ in executor.calls for lane in lanes))
            for lanes, depths in executor.calls:
                if depths is not None:
                    self.assertTrue(all(l.readout != 'draft' or l.loop+1 in depths for l in lanes))
                self.assertTrue(all(l.readout != 'target' or l.loop == 3 for l in lanes))
            return result, controller.diagnostics(), executor.calls, executor.head_rows
        finally:
            executor.head_hook.remove()

    def test_low_load_online_matches_static_r12_top2_in_every_physical_call(self):
        requests = [Request('a', (1, 4, 1, 4), 16)]
        for fast in (False, True):
            static = self.run_candidate('ouro_depth_r12_all', requests, 1, fast_plan=fast)
            online = self.run_candidate('ouro_depth_breadth_online', requests, 1, fast_plan=fast)
            self.assertEqual({k:r.tokens for k,r in static[0].requests.items()},
                             {k:r.tokens for k,r in online[0].requests.items()})
            self.assertEqual([x[0] for x in static[2]], [x[0] for x in online[2]])
            self.assertEqual(static[3], online[3])
            self.assertEqual(static[1]['work'], online[1]['work'])
            self.assertTrue(any(l.loop == 2 and l.readout is None for lanes, _ in online[2] for l in lanes))
            self.assertFalse(any(l.loop == 2 and l.readout == 'draft' for lanes, _ in online[2] for l in lanes))

    def test_arrivals_and_tail_change_future_readouts_without_replay_or_target_drift(self):
        requests = [Request('a', (1, 4, 1, 4), 18),
                    Request('b', (8, 2), 8, arrival_tick=4),
                    Request('c', (3, 6), 10, arrival_tick=9)]
        model = tiny_ouro()
        expected = {}
        with torch.inference_mode():
            for r in requests:
                tokens = []
                for _ in range(r.max_new_tokens):
                    hidden, _ = dense_recurrent(model, r.prompt+tuple(tokens), 4)
                    tokens.append(int(model.lm_head(hidden[-1][-1]).argmax()))
                expected[r.request_id] = tuple(tokens)
        for quiet in (1, 4):
            result, diagnostics, calls, _ = self.run_candidate(
                'ouro_depth_breadth_online',
                requests if quiet == 1 else [replace(r, arrival_tick=0) for r in requests],
                3, quiet=quiet)
            self.assertEqual({k:r.tokens for k,r in result.requests.items()}, expected)
            control = diagnostics['depth_control']
            self.assertEqual(control['logical_prepares'], diagnostics['steps'])
            seen = {t['active'] for t in control['transitions']}
            self.assertTrue({1, 2, 3} <= seen)
            for transition in control['transitions']:
                self.assertEqual(tuple(transition['draft_depths']),
                                 (1, 2) if transition['active'] <= 2 else (1, 2, 3))
            self.assertTrue(any(l.loop == 2 and l.readout == 'draft' for lanes, _ in calls for l in lanes))
            self.assertTrue(all(w['executed'] == w['committed']+w['discarded']
                                and not w['outstanding'] for w in diagnostics['work'].values()))

    def test_bad_bands_and_unallocated_or_huginn_checkpoints_rejected(self):
        base = ForestConfig(**ARMS['ouro_depth_breadth_online'][2])
        for bands in (((True, (1, 2)),), ((0, (1,)),), ((2, ()),), ((2, (2, 1)),),
                      ((2, (True,)),), ((2, (1, 1)),), ((2, (1,)), (1, (2,)))):
            with self.assertRaises(ValueError):
                replace(base, readout_bands=bands)
        for changes in (dict(share_readout_cache=True), dict(checkpoints='last'),
                        dict(skip_feedback_confidence=.8), dict(wait_top1=.8)):
            with self.assertRaises(ValueError):
                replace(base, **changes)
        with self.assertRaises(ValueError):
            ForestController(32, (4, 8), config=base)
        with self.assertRaises(ValueError):
            ForestController(4, (1, 2), config=replace(base, readout_bands=((2, (3,)),),
                                                     readout_depths=(1, 2)))
        for label in ('ouro_depth_r12_single', 'ouro_depth_r12_all', 'ouro_depth_breadth_online'):
            with self.assertRaises(ValueError):
                probe_depths('huginn-3.5b', [label])
            self.assertEqual(probe_depths('ouro-1.4b', [label])[0], 4)

    def test_real_sglang_advance_filters_r3_before_coda_and_lm_head(self):
        executor = object.__new__(SGLangOuroExecutor)
        executor.device = torch.device('cpu')
        executor.depth, executor.capacity = 4, 256
        executor.sequences, executor._partial_prefills = {}, {}
        executor.free, executor._slot_ids = list(range(255, -1, -1)), list(range(1024))
        executor.audit = executor.pass_timer = None
        executor.make_state = SimpleNamespace
        executor.model = SimpleNamespace(pre_executor=SimpleNamespace(
            embed_tokens=lambda ids: ids[:, None].float()))
        calls, post_rows, head_rows = [], [], []

        def core(lanes, rows, hidden):
            calls.append(tuple(lanes))
            return SimpleNamespace(hidden=hidden+10)

        def post(tokens, positions):
            post_rows.append(len(tokens))
            return SimpleNamespace(positions=positions)

        def readout(state, post):
            head_rows.append(len(state.hidden))
            return torch.nn.functional.one_hot((state.hidden[:, 0].long()+1) % 23, 23).float()*12

        executor.bridge = SimpleNamespace(core_lanes=core, post_only=post, readout=readout)

        def prefill(batch):
            executor._open_prompts(batch)
            return {p.request.request_id: Readout((p.request.prompt[-1]+1) % 23) for p in batch}

        executor.prefill = prefill
        executor.use_tensor_state_bank(False)
        executor.use_frontier_state_cache(False)
        _, options, cfg = ARMS['ouro_depth_breadth_online']
        controller = ForestController(4, (1, 2), config=ForestConfig(**cfg), loopfill=options)
        result = Runtime(executor, 1, 80).run(
            [Request('a', (1, 4, 1, 4), 14)], controller.make_policy, batch_policy=controller)
        selected = [[l for l in lanes if l.readout is not None] for lanes in calls]
        self.assertEqual(post_rows, [len(lanes) for lanes in selected if lanes])
        self.assertEqual(head_rows, post_rows)
        self.assertTrue(any(l.loop == 2 and l.readout is None for lanes in calls for l in lanes))
        self.assertFalse(any(l.loop == 2 and l.readout == 'draft' for lanes in calls for l in lanes))
        self.assertEqual(len(result.requests['a'].tokens), 14)
        self.assertFalse(executor.sequences)
        self.assertEqual(sorted(executor.free), list(range(256)))

    def test_development_profiles_preserve_original_references_and_inputs(self):
        root = ROOT/'docs/research/global_speculation_forest/experiments/20261204-frozen64-ouro14-d1-historical'
        for batch in (1, 16, 64):
            cell = unseal(root/f'b{batch}.json.gz')['cell']
            original = digest(cell)
            profiles = profiles_for(cell)
            self.assertEqual(tuple(profiles), ORDER)
            self.assertEqual(len(profiles), 15)
            for name in ORDER[:11]:
                self.assertEqual(digest(profiles[name]), digest(cell['arms'][name]))
            cfg = profiles['depth_breadth']['config']
            self.assertEqual(cfg['readout_bands'], ((2, (1, 2)),))
            self.assertEqual(cfg['active_bands'], ((2, 16, 'all'),))
            self.assertEqual(tuple(profiles['r12_single']['draft_depths']), (1, 2))
            profiles['r12_all']['config']['prune_nodes'] = 999
            self.assertEqual(digest(cell), original)
            for changes in (dict(draft=2), dict(workload='independent'), dict(model='ouro-2.6b')):
                with self.assertRaises(ValueError):
                    profiles_for(dict(deepcopy(cell), **changes))
