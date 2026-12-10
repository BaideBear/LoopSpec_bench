"""Ouro load control against independently recomputed dense target logits."""
from unittest import TestCase

import torch
from bench.recurrent.forest import ForestConfig, ForestController
from bench.recurrent.ouro import OuroExecutor
from bench.recurrent.runtime import Request, Runtime
from scripts.audit_forest_probe import audit_load_control
from scripts.probe_forest import ARMS, LOW_LOAD_COPY_ARMS, BULK_QUIET_ARMS, probe_depths
from test_recurrent_ouro import tiny_ouro, dense_recurrent


class OuroLoadTests(TestCase):
    def test_ambiguity_raw_gap_and_shared_cache_match_dense_full_target(self):
        from bench.recurrent.ambiguity import AmbiguityController
        previous = torch.get_num_threads(); torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous)
        model = tiny_ouro()
        requests = [Request('a', (1, 4, 1, 4), 15), Request('b', (8, 2), 12)]
        expected = {}
        with torch.inference_mode():
            for r in requests:
                tokens = []
                for _ in range(r.max_new_tokens):
                    hidden, _ = dense_recurrent(model, r.prompt + tuple(tokens), 4)
                    tokens.append(int(model.lm_head(hidden[-1][-1]).argmax()))
                expected[r.request_id] = tuple(tokens)
            for allocation in ('global', 'independent'):
                for margin in (0, .125, 10):
                    c = AmbiguityController(margin=margin, allocation=allocation)
                    e = OuroExecutor(model, 4, capacity=160)
                    actual = Runtime(e, 2, 8).run(requests, c.make_policy, batch_policy=c)
                    self.assertEqual({k: r.tokens for k, r in actual.requests.items()}, expected)
                    self.assertFalse(e.sequences)
                    self.assertEqual(sorted(e.free), list(range(160)))
                    for work in c.diagnostics()['work'].values():
                        self.assertEqual(work['executed'], work['committed'] + work['discarded'])
                    if margin == 10:
                        self.assertGreater(sum(s['offered'] for s in c.diagnostics()['ambiguity_feedback'].values()), 0)

    def test_unit_and_normalized_argmax_match_dense_target_and_each_physical_lane(self):
        from dataclasses import replace
        from test_recurrent_forest_unit_scores import config
        class Recorder(OuroExecutor):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs); self.batches = []; self.retained = []
            def advance(self, batch):
                self.batches.append(tuple(replace(l, topk=0) for l in batch))
                return super().advance(batch)
            def retain(self, delta):
                self.retained.append(delta); return super().retain(delta)
        previous = torch.get_num_threads(); torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous)
        requests = [Request('a', (1, 4), 12), Request('b', (8, 2), 10)]
        for ties in (False, True):
            model = tiny_ouro()
            if ties:
                with torch.no_grad(): model.lm_head.weight.zero_()
            expected = {}
            with torch.inference_mode():
                for r in requests:
                    tokens = []
                    for _ in range(r.max_new_tokens):
                        hidden, _ = dense_recurrent(model, r.prompt + tuple(tokens), 4)
                        tokens.append(int(model.lm_head(hidden[-1][-1]).argmax()))
                    expected[r.request_id] = tuple(tokens)
                snapshots = []
                for unit in (False, True):
                    c = ForestController(4, (1, 2), config=config(unit), loopfill=dict(suffix_budget=0))
                    e = Recorder(model, 4, capacity=160)
                    actual = Runtime(e, 2, 8).run(requests, c.make_policy, batch_policy=c)
                    self.assertEqual({k: r.tokens for k, r in actual.requests.items()}, expected)
                    snapshots.append((e.batches, e.retained, c.diagnostics()['work']))
                    self.assertFalse(e.sequences)
                    self.assertEqual(sorted(e.free), list(range(160)))
                self.assertEqual(snapshots[0], snapshots[1])

    def test_incumbent_exact_gather_and_hold_match_dense_target_and_release_kv(self):
        previous = torch.get_num_threads(); torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous)
        model = tiny_ouro()
        requests = [Request('a', (1, 4, 1, 4), 15), Request('b', (8, 2), 12)]
        expected = {}
        with torch.inference_mode():
            for r in requests:
                tokens = []
                for _ in range(r.max_new_tokens):
                    hidden, _ = dense_recurrent(model, r.prompt + tuple(tokens), 4)
                    tokens.append(int(model.lm_head(hidden[-1][-1]).argmax()))
                expected[r.request_id] = tuple(tokens)
            for exclusive, minimum, margin in ((False, 1, None), (False, 1, .125),
                                               (True, 0, None), (True, 0, .125)):
                cfg = ForestConfig(4, prune_nodes=3, branching='single', readout_depths=(1, 2, 3),
                                   incumbent_compare=True, incumbent_margin=margin,
                                   incumbent_min_completed=minimum, winner_only_feedback=exclusive,
                                   min_confidence=1e-12 if exclusive else 0)
                c = ForestController(4, (1, 2), config=cfg, loopfill=dict(suffix_budget=0))
                e = OuroExecutor(model, 4, capacity=160)
                actual = Runtime(e, 2, 8).run(requests, c.make_policy, batch_policy=c)
                self.assertEqual({k: r.tokens for k, r in actual.requests.items()}, expected)
                self.assertGreater(sum(v['reads'] for v in c.diagnostics()['incumbent_feedback'].values()), 0)
                self.assertFalse(e.sequences)
                self.assertEqual(sorted(e.free), list(range(160)))

    def test_aliases_keep_load_rules_and_change_only_model_specific_readouts(self):
        for label in LOW_LOAD_COPY_ARMS:
            original = ARMS[label]; actual = ARMS[label+'_ouro']
            self.assertEqual(actual[:2],original[:2])
            self.assertEqual(actual[2],dict(original[2],readout_depths=(1,2,3),share_readout_cache=False))
            self.assertNotIn(label+'_ouro',BULK_QUIET_ARMS)
            for model in ('ouro-1.4b','ouro-2.6b'):
                self.assertEqual(probe_depths(model,[label+'_ouro']),(4,(1,2,3)))
            with self.assertRaisesRegex(ValueError,'four-loop'):probe_depths('huginn-3.5b',[label+'_ouro'])

    def test_tensor_cache_outputs_match_dense_full_prefix_ar_at_all_four_loops(self):
        previous = torch.get_num_threads(); torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads,previous)
        model = tiny_ouro(); depth = 4
        requests = [Request('a',(1,4,1,4),15),Request('b',(8,2),12),Request('c',(3,6),8)]
        expected = {}
        with torch.inference_mode():
            for r in requests:
                tokens = []
                for _ in range(r.max_new_tokens):
                    hidden,_ = dense_recurrent(model,r.prompt+tuple(tokens),depth)
                    tokens.append(int(model.lm_head(hidden[-1][-1]).argmax()))
                expected[r.request_id] = tuple(tokens)
            for label in LOW_LOAD_COPY_ARMS:
                _,options,config = ARMS[label+'_ouro']
                c = ForestController(depth,(1,2),config=ForestConfig(**config),loopfill=options)
                e = OuroExecutor(model,depth,capacity=160)
                actual = Runtime(e,3,80).run(requests,c.make_policy,batch_policy=c)
                self.assertEqual({k:r.tokens for k,r in actual.requests.items()},expected,label)
                d = c.diagnostics(); audit_load_control(d,3)
                self.assertFalse(e.sequences)
                self.assertEqual(sorted(e.free),list(range(160)))
                self.assertLessEqual(actual.max_width,max(3*config['cells_per_request'],19))
