from unittest import TestCase, skipUnless
from copy import deepcopy

from bench.recurrent.loopcache import LoopCacheDynamic
from bench.recurrent.policies import GreedyPipeline
from bench.recurrent.runtime import Readout, Request, Runtime
from bench.recurrent.shadowcache import ShadowCacheController
from scripts.probe_forest import probe_depths
from scripts.audit_forest_probe import audit_shadow_cache
from test_recurrent_runtime import OracleExecutor

try:
    import torch
except ImportError:
    torch = None


class FlipOracle(OracleExecutor):
    def advance(self, batch):
        super().advance(batch)
        result = {}
        for lane in batch:
            if lane.readout is None:
                continue
            prefix = self.nodes[lane.key][0]
            gold = self.default_prediction(prefix, "target").token
            winner = (gold + 1) % 67 if lane.loop == 1 else gold
            result[lane.key] = Readout(winner, advantage=0.3 if lane.compare_token is not None else None)
        return result


class ShadowCacheTests(TestCase):
    def test_zero_budget_exactly_preserves_baseline_lanes_commits_and_discards(self):
        for draft in (1, 2):
            for batch in (1, 3, 32):
                requests = [Request(str(i), (1, i + 3), 17-i%4) for i in range(batch)]
                baseline, actual = FlipOracle(), FlipOracle()
                expected = Runtime(baseline, batch, 5*batch).run(
                    requests, lambda r: LoopCacheDynamic(r, 4, draft))
                controller = ShadowCacheController(4, draft, cache_per_request=0)
                got = Runtime(actual, batch, 5*batch).run(
                    requests, controller.make_policy, batch_policy=controller)
                self.assertEqual(actual.batches, baseline.batches)
                self.assertEqual(actual.commits, baseline.commits)
                self.assertEqual(actual.discarded, baseline.discarded)
                self.assertEqual({k:r.tokens for k,r in got.requests.items()},
                                 {k:r.tokens for k,r in expected.requests.items()})
                self.assertTrue(all(not p.pool for p in controller.policies))
                self.assertFalse(actual.nodes or actual.prompts)

    def test_restores_same_key_and_saved_loops_without_executing_shadow_nodes(self):
        request = Request("flip", (2, 7), 24)
        oracle = FlipOracle()
        controller = ShadowCacheController(4, 1, cache_per_request=8)
        report = Runtime(oracle, 1, 16).run([request], controller.make_policy, batch_policy=controller)
        expected = Runtime(OracleExecutor(), 1, 1).run([request], lambda r: GreedyPipeline(r, 4))
        self.assertEqual(report.requests["flip"].tokens, expected.requests["flip"].tokens)
        stats = controller.diagnostics()
        audit_shadow_cache(stats, 4, 1)
        self.assertGreater(stats["restorations"], 0)
        self.assertGreater(stats["restored_loops"], 0)
        history = {}
        resumed = 0
        for tick, batch in enumerate(oracle.batches):
            for lane in batch:
                if lane.key in history:
                    old_tick, old_loop = history[lane.key]
                    self.assertEqual(lane.loop, old_loop + 1)
                    resumed += tick > old_tick + 1
                history[lane.key] = tick, lane.loop
        self.assertGreater(resumed, 0)
        self.assertFalse(oracle.nodes or oracle.prompts)
        self.assertTrue(all(not p.pool for p in controller.policies))

    def test_audit_rejects_invented_work_and_per_request_overflow(self):
        controller = ShadowCacheController(4, 1, cache_per_request=1)
        Runtime(FlipOracle(), 1, 8).run([Request("a", (2,), 12)],
            controller.make_policy, batch_policy=controller)
        state = controller.diagnostics()
        audit_shadow_cache(state, 4, 1)
        bad = deepcopy(state); bad['peak_cached_nodes'] = 2
        with self.assertRaisesRegex(ValueError, 'conservation'):
            audit_shadow_cache(bad, 4, 1)
        bad = deepcopy(state); bad['executes_cached_branches'] = True
        with self.assertRaisesRegex(ValueError, 'conservation'):
            audit_shadow_cache(bad, 4, 1)
        bad = deepcopy(state); bad['restored_loops'] = (bad['restorations']+1)*16
        with self.assertRaisesRegex(ValueError, 'conservation'):
            audit_shadow_cache(bad, 4, 1)

    def test_shared_benchmark_dispatch_exports_actual_cache_diagnostics(self):
        from bench.recurrent.benchmark import run_arm
        requests = [Request("a", (2, 3), 12), Request("b", (3, 5), 14)]
        for arm in ("shadowcache_zero", "shadowcache_global2", "shadowcache_local2"):
            oracle = FlipOracle()
            result, diagnostics = run_arm(Runtime(oracle, 2, 16), requests, arm, 1)
            audit_shadow_cache(diagnostics['shadow_cache'], 4, 2)
            self.assertTrue(result.requests)
            self.assertTrue(all(lane.topk == 0 for batch in oracle.batches for lane in batch))
            self.assertFalse(oracle.nodes or oracle.prompts)

    def test_global_budget_transfers_to_request_with_branches_and_is_ancestor_closed(self):
        controller = ShadowCacheController(4, 1, cache_per_request=1)
        a = controller.make_policy(Request("a", (1,), 12))
        b = controller.make_policy(Request("b", (2,), 12))
        a.start(3); b.start(4)
        root = a.frontier[0]
        root.completed = 4
        first = a._birth(5, root); first.completed = 3
        a.gaps[first.key] = 9
        second = a._birth(6, first); second.completed = 2
        third = a._birth(7, second); third.completed = 1
        delta = controller.prepare((a, b))
        # Descendants have higher utility, but cannot survive without parent.
        self.assertEqual(delta.discarded, (third.key,))
        self.assertIn(first.key, a.pool)
        self.assertIn(second.key, a.pool)
        self.assertEqual(controller.trace[-1]["per_request"], {"a": 2, "b": 0})
        self.assertEqual(controller.peak_cached, 2)
        # Shrinking active batch also shrinks its global cache budget.
        controller.dirty = True
        delta = controller.prepare((a,))
        self.assertEqual(delta.discarded, (second.key,))
        self.assertIn(first.key, a.pool)

    def test_continuous_arrivals_eos_and_bounded_residency_remain_exact(self):
        requests = [Request("a", (1, 2), 17), Request("b", (8, 3), 12, frozenset({29})),
                    Request("later", (6, 7), 19, arrival_tick=5), Request("empty", (8,), 0)]
        for allocation in ("global", "independent"):
            controller = ShadowCacheController(4, 1, cache_per_request=1, allocation=allocation)
            oracle = FlipOracle()
            report = Runtime(oracle, 2, 12).run(requests, controller.make_policy,
                batch_policy=controller, continuous=True)
            for request in requests:
                expected = Runtime(OracleExecutor(), 1, 1).run(
                    [Request(request.request_id, request.prompt, request.max_new_tokens, request.eos_ids)],
                    lambda r: GreedyPipeline(r, 4))
                self.assertEqual(report.requests[request.request_id].tokens,
                                 expected.requests[request.request_id].tokens)
            self.assertFalse(oracle.nodes or oracle.prompts)
            self.assertTrue(all(not p.pool for p in controller.policies))
            for event in controller.trace:
                self.assertLessEqual(event["cached"], event["budget"])
                if allocation == "independent":
                    self.assertTrue(all(n <= 1 for n in event["per_request"].values()))

    def test_rejects_unqualified_huginn_readout_cache(self):
        with self.assertRaisesRegex(ValueError, "only Ouro"):
            probe_depths("huginn-3.5b", ["ar", "shadowcache_global2"])
        with self.assertRaisesRegex(ValueError, "only Ouro"):
            ShadowCacheController(32, 8).make_policy(Request("a", (1,), 5))

    @skipUnless(torch is not None, "Requires actual CPU tensor/KV executor")
    def test_restored_hidden_and_kv_match_real_dense_target_after_branch_flips(self):
        from bench.recurrent.ouro import OuroExecutor
        from test_recurrent_ouro import tiny_ouro, dense_recurrent

        class FlippingTensorExecutor(OuroExecutor):
            def advance(self, batch):
                results = super().advance(batch)
                for lane in batch:
                    if lane.readout == "draft":
                        # Force repeated draft flips; target logits and every
                        # stored hidden/KV tensor remain actual model results.
                        token = (lane.position + (lane.loop == 1)) % 23
                        results[lane.key] = Readout(token, advantage=.3 if lane.compare_token is not None else None)
                return results

        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        model = tiny_ouro()
        requests = [Request("a", (1, 3, 5), 13), Request("b", (2, 4), 9)]
        executor = FlippingTensorExecutor(model, 4, 180)
        controller = ShadowCacheController(4, 1, cache_per_request=3)
        result = Runtime(executor, 2, 16).run(requests, controller.make_policy, batch_policy=controller)
        for request in requests:
            prefix = request.prompt
            for _ in range(request.max_new_tokens):
                with torch.inference_mode():
                    states, _ = dense_recurrent(model, prefix, 4)
                    token = model.lm_head(states[-1][-1]).argmax().item()
                prefix += (token,)
            self.assertEqual(result.requests[request.request_id].tokens, prefix[len(request.prompt):])
        self.assertGreater(controller.diagnostics()["restorations"], 0)
        self.assertGreater(controller.diagnostics()["restored_loops"], 0)
        self.assertFalse(executor.sequences)
        self.assertEqual(sorted(executor.free), list(range(executor.capacity)))
