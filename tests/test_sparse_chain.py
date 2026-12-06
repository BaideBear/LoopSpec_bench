from unittest import TestCase

from bench.recurrent.policies import GreedyPipeline
from bench.recurrent.runtime import Readout, Request, Runtime
from bench.recurrent.sparse_chain import SparseFeedbackChain
from test_recurrent_runtime import OracleExecutor


def predict(prefix, role):
    target = (sum(prefix) * 3 + len(prefix)) % 11
    return Readout((target + (role == "draft" and sum(prefix) % 3 != 0)) % 11)


class SparseChainTests(TestCase):
    def test_mixed_rollbacks_and_eos_preserve_full_target_outputs(self):
        requests = [Request("a", (2, 3), 25), Request("b", (7,), 17),
                    Request("eos", (1, 2), 20, frozenset({6}))]
        target = Runtime(OracleExecutor(predict), 3, 24).run(
            requests, lambda r: GreedyPipeline(r, 32))
        for guard in (False, True):
            policies = {}
            def make(request):
                policy = SparseFeedbackChain(request, progress_guard=guard)
                policies[request.request_id] = policy
                return policy
            executor = OracleExecutor(predict)
            result = Runtime(executor, 3, 24).run(requests, make)
            self.assertTrue(sum(p.dynamic_replacements + p.target_replacements
                                for p in policies.values()))
            for request in requests:
                self.assertEqual(result.requests[request.request_id].tokens,
                                 target.requests[request.request_id].tokens)
            suppressed = sum(p.suppressed_readouts for p in policies.values())
            self.assertGreater(suppressed, 0) if guard else self.assertEqual(suppressed, 0)
            self.assertFalse(executor.nodes or executor.prompts)

    def test_guard_suppresses_only_shallow_feedback_on_invested_child(self):
        policy = SparseFeedbackChain(Request("a", (1,), 20), progress_guard=True)
        policy.start(3)
        parent = policy.frontier[0]
        child = policy._birth(4, parent)
        policy.frontier.append(child)
        parent.completed, child.completed = 23, 16
        self.assertIsNone(policy.plan()[0].readout)
        parent.completed = 31
        self.assertEqual(policy.plan()[0].readout, "target")
        policy.progress_guard = False
        parent.completed = 23
        self.assertEqual(policy.plan()[0].readout, "draft")

    def test_quiet_execution_cannot_cross_feedback_or_target_checkpoint(self):
        policy = SparseFeedbackChain(Request("a", (1,), 20))
        policy.start(3)
        lanes = policy.plan()
        self.assertEqual(policy.quiet_horizon(lanes, 32), 7)
        policy.step_quiet(lanes, 7)
        self.assertEqual(policy.plan()[0].readout, "draft")
        with self.assertRaises(ValueError):
            policy.step_quiet(policy.plan(), 2)

    def test_baseline_coda_and_checkpoint_contract_remain_explicit(self):
        from bench.recurrent.loopcache import LoopCacheDynamic
        baseline = LoopCacheDynamic(Request("b", (1,), 20), 32, 8, margin=None)
        candidate = SparseFeedbackChain(Request("a", (1,), 20))
        self.assertTrue(baseline.share_readout_cache)
        self.assertFalse(candidate.share_readout_cache)
        self.assertEqual(baseline.draft_depths, tuple(range(8, 32)))
        self.assertEqual(candidate.draft_depths, (8, 16, 24))

    def test_shared_coda_is_an_explicit_separate_factor(self):
        from bench.recurrent.sparse_chain import SharedCodaFeedbackChain, diagnostics
        separate = SparseFeedbackChain(Request("a", (1,), 20), progress_guard=True)
        shared = SharedCodaFeedbackChain(Request("b", (1,), 20), progress_guard=True)
        self.assertEqual(shared.draft_depths, separate.draft_depths)
        self.assertEqual(shared.width, separate.width)
        self.assertFalse(diagnostics([separate])["shared_coda"])
        self.assertTrue(diagnostics([shared])["shared_coda"])
        self.assertFalse(diagnostics([shared])["tree"])

    def test_shared_coda_huginn_routing_preserves_full_target_oracle(self):
        from bench.recurrent.benchmark import run_arm
        from test_recurrent_sglang_huginn import HuginnTimelineTests, _RecordingBridge
        bridge = _RecordingBridge(self)
        executor = HuginnTimelineTests.executor(32, 512, (8, 16, 24, 32), bridge)
        requests = [Request("a", (1, 2), 12), Request("b", (5,), 9)]
        result, observed = run_arm(Runtime(executor, 2, 16), requests,
                                  "huginn_shared_progress_chain", 8, target_depth=32)
        self.assertTrue(observed["sparse_chain"]["shared_coda"])
        self.assertTrue(bridge.coda_decode)
        # Hidden depth remains shallow. It is the physical KV timeline,
        # not the state depth recorded by the bridge, that maps to target.
        target_group = executor.coda_group[32]
        self.assertTrue(all((slot - 1) // executor.capacity == target_group
                            for call in bridge.coda_decode for row, _ in call
                            for slot in row.kv_path))
        self.assertTrue({8, 16, 24, 32}.issubset(
            {depth for call in bridge.coda_decode for _, depth in call}))
        for request in requests:
            first = (request.prompt[-1] + 1) % 10
            self.assertEqual(result.requests[request.request_id].tokens,
                tuple((first + i) % 10 for i in range(request.max_new_tokens)))

    def test_real_huginn_routing_keeps_skipped_checkpoint_kv_writes(self):
        from bench.recurrent.benchmark import run_arm
        from test_recurrent_sglang_huginn import HuginnTimelineTests, _RecordingBridge
        bridge = _RecordingBridge(self)
        executor = HuginnTimelineTests.executor(32, 512, (8, 16, 24, 32), bridge)
        executor.readout_work = dict(coda_rows=0, vocabulary_rows=0, requested_rows=0)
        requests = [Request("a", (1, 2), 12), Request("b", (5,), 9)]
        result, observed = run_arm(Runtime(executor, 2, 16), requests,
                                   "huginn_progress_chain", 8, target_depth=32)
        self.assertGreater(observed["sparse_chain"]["suppressed_readouts"], 0)
        self.assertTrue(any(depth == 24 for call in bridge.coda_decode for _, depth in call))
        # This first variant skips decisions, not attention-bearing coda KV
        # writes or the unselected vocabulary head. Account for that honestly.
        work = executor.readout_work
        self.assertEqual(work["coda_rows"], work["vocabulary_rows"])
        self.assertGreater(work["coda_rows"], work["requested_rows"])
        for request in requests:
            first = (request.prompt[-1] + 1) % 10
            self.assertEqual(result.requests[request.request_id].tokens,
                tuple((first + i) % 10 for i in range(request.max_new_tokens)))
