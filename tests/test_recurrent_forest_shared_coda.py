from itertools import product
from types import SimpleNamespace
from unittest import TestCase

import torch

from bench.recurrent.forest import ForestConfig, ForestController
from bench.recurrent.policies import GreedyPipeline
from bench.recurrent.runtime import Prefill, Request, Runtime
from bench.recurrent.sglang_compat import DecodeRow
import test_recurrent_sglang_huginn as huginn_tests


class DepthAwareCoda(huginn_tests._RecordingBridge):
    """A target reads prefix-sensitive logits only from full-depth coda KV."""
    def __init__(self, test, target=8):
        super().__init__(test)
        self.target = target
        self.cache = {}
        self.exact_reads = self.wrong_drafts = self.same_forward_target_parents = 0

    def coda(self, hidden, *, rows=None, batch=None):
        super().coda(hidden, rows=rows, batch=batch)
        levels = [int(h[0]) // 10 for h in hidden]
        if batch is not None:
            i = 0
            paths = []
            for tokens, slots in batch:
                for token, slot in zip(tokens, slots):
                    self.cache[slot] = (token, levels[i]); i += 1
                paths.append(slots)
            selected_levels = [self.cache[path[-1]][1] for path in paths]
            writes = set()
        else:
            for row, depth in zip(rows, levels, strict=True):
                self.cache[row.kv_path[-1]] = (row.token, depth)
            paths = [row.kv_path for row in rows]
            selected_levels = levels
            writes = {row.kv_path[-1] for row in rows}
        predictions = []
        for path, depth in zip(paths, selected_levels):
            context = [self.cache[slot] for slot in path]
            token = (sum(t for t, _ in context) + len(context)) % 10
            if depth == self.target:
                self.test.assertTrue(all(d == self.target for _, d in context), context)
                self.exact_reads += 1
                self.same_forward_target_parents += bool(set(path[:-1]) & writes)
            elif len(path) % 3 == 0:
                token = (token + 1) % 10
                self.wrong_drafts += 1
            predictions.append(token)
        return torch.nn.functional.one_hot(torch.tensor(predictions), 10).float() * 12


class SharedCodaTests(TestCase):
    def test_prefill_requests_shared_target_coda_only_when_enabled(self):
        for shared in (False, True):
            c = ForestController(8, (2, 4), config=ForestConfig(4, prune_nodes=3,
                share_readout_cache=shared), loopfill=dict(suffix_budget=0))
            policy = c.make_policy(Request('a', (1, 2), 12))
            prefill = Prefill.for_policy(policy)
            self.assertEqual(prefill.share_readout_cache, shared)
            self.assertEqual(prefill.stored_readout_depths, (8,) if shared else (2, 4, 8))
        with self.assertRaises(ValueError): ForestConfig(share_readout_cache=1)

    def test_full_target_prefixes_survive_wrong_drafts_branches_eos_and_slot_reuse(self):
        requests = [Request('a', (2, 3, 1), 18), Request('b', (2, 3), 14, eos_ids=frozenset((5,))),
                    Request('c', (5, 6), 13, arrival_tick=6)]
        ref_bridge = DepthAwareCoda(self)
        reference = Runtime(huginn_tests.HuginnTimelineTests.executor(8, 512, (2, 4, 8), ref_bridge),
                            2, 2).run(requests, lambda r: GreedyPipeline(r, 8), continuous=True)
        same_forward = 0
        for shared, allocation, nodes, suffix in product((False, True), ('global', 'independent'), (3, 4), (0, 2)):
            bridge = DepthAwareCoda(self)
            executor = huginn_tests.HuginnTimelineTests.executor(8, 512, (2, 4, 8), bridge)
            control = ForestController(8, (2, 4), config=ForestConfig(nodes+1, prune_nodes=nodes,
                branching='single' if not suffix else 'all', allocation=allocation,
                share_readout_cache=shared), loopfill=dict(suffix_budget=suffix, indexed=True))
            actual = Runtime(executor, 2, 2*(nodes+1)).run(requests, control.make_policy,
                                                         batch_policy=control, continuous=True)
            self.assertEqual({k:r.tokens for k,r in actual.requests.items()},
                             {k:r.tokens for k,r in reference.requests.items()})
            self.assertGreater(bridge.exact_reads, 0)
            self.assertGreater(bridge.wrong_drafts, 0)
            same_forward += bridge.same_forward_target_parents
            for row in control.diagnostics()['work'].values():
                self.assertEqual(row['executed'], row['committed'] + row['discarded'])
                self.assertEqual(row['outstanding'], 0)
            self.assertFalse(executor.sequences or executor.request_coda_groups)
            self.assertEqual(sorted(executor.free), list(range(512)))
        self.assertGreater(same_forward, 0)

    def test_depth_oracle_rejects_a_target_reading_an_unfinished_parent(self):
        bridge = DepthAwareCoda(self)
        rows = [DecodeRow('a', 1, 0, (1,)), DecodeRow('a', 2, 1, (1, 2))]
        with self.assertRaises(AssertionError):
            bridge.coda(torch.tensor([[21], [82]]), rows=rows)

    def test_recycled_tail_and_new_arrivals_keep_all_target_coda_ancestors_exact(self):
        requests=[Request('a',(2,3),8),Request('b',(1,4),29),Request('c',(5,6),17,arrival_tick=12)]
        reference_bridge=DepthAwareCoda(self)
        reference=Runtime(huginn_tests.HuginnTimelineTests.executor(8,512,(2,4,8),reference_bridge),
                          2,2).run(requests,lambda r:GreedyPipeline(r,8),continuous=True)
        for allocation in ('global','independent'):
            bridge=DepthAwareCoda(self)
            executor=huginn_tests.HuginnTimelineTests.executor(8,512,(2,4,8),bridge)
            c=ForestController(8,(2,4),config=ForestConfig(4,prune_nodes=3,branching='single',
                allocation=allocation,budget_scope='capacity',share_readout_cache=True),
                batch_capacity=2,loopfill=dict(suffix_budget=0))
            actual=Runtime(executor,2,8).run(requests,c.make_policy,batch_policy=c,continuous=True)
            self.assertEqual({k:r.tokens for k,r in actual.requests.items()},
                             {k:r.tokens for k,r in reference.requests.items()})
            self.assertGreater(bridge.wrong_drafts,0)
            self.assertGreater(bridge.exact_reads,0)
            self.assertFalse(executor.sequences)
            self.assertEqual(sorted(executor.free),list(range(512)))
