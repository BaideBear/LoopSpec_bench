from unittest import TestCase

from bench.recurrent.birth_chain import BirthCorrectionChain
from bench.recurrent.policies import GreedyPipeline
from bench.recurrent.runtime import Request, Runtime
from test_recurrent_runtime import OracleExecutor
from test_sparse_chain import predict


class BirthChainTests(TestCase):
    def test_early_birth_and_guarded_correction_preserve_target_with_rollbacks(self):
        requests = [Request("a", (2, 3), 25), Request("b", (7,), 17),
                    Request("eos", (1, 2), 20, frozenset({6}))]
        target = Runtime(OracleExecutor(predict), 3, 24).run(
            requests, lambda r: GreedyPipeline(r, 32))
        policies = []
        def make(request):
            policy = BirthCorrectionChain(request)
            policies.append(policy)
            return policy
        executor = OracleExecutor(predict)
        result = Runtime(executor, 3, 24).run(requests, make)
        for request in requests:
            self.assertEqual(result.requests[request.request_id].tokens,
                             target.requests[request.request_id].tokens)
        self.assertGreater(sum(p.dynamic_replacements + p.target_replacements for p in policies), 0)
        self.assertTrue(all(p.width <= 5 and not p.share_readout_cache for p in policies))
        self.assertFalse(executor.nodes or executor.prompts)

    def test_birth_checkpoint_changes_quiet_boundary_and_never_replaces_child(self):
        policy = BirthCorrectionChain(Request("a", (1,), 20))
        policy.start(3)
        self.assertEqual(policy.quiet_horizon(policy.plan(), 32), 3)
        policy.step_quiet(policy.plan(), 3)
        self.assertEqual(policy.plan()[0].readout, "draft")
        parent = policy.frontier[0]
        policy.frontier.append(policy._birth(4, parent))
        self.assertIsNone(policy.plan()[0].readout)
        parent.completed = 31
        self.assertEqual(policy.plan()[0].readout, "target")

    def test_huginn_executor_uses_separate_d4_d16_d24_banks_and_reports_real_depths(self):
        from bench.recurrent.benchmark import run_arm
        from test_recurrent_sglang_huginn import HuginnTimelineTests, _RecordingBridge
        bridge = _RecordingBridge(self)
        executor = HuginnTimelineTests.executor(32, 512, (4, 16, 24, 32), bridge)
        executor.readout_work = dict(coda_rows=0, vocabulary_rows=0, requested_rows=0)
        requests = [Request("a", (1, 2), 12), Request("b", (5,), 9)]
        result, observed = run_arm(Runtime(executor, 2, 16), requests,
                                  "huginn_birth_chain", 8, target_depth=32)
        self.assertEqual(observed["sparse_chain"]["draft_depths"], [4, 16, 24])
        self.assertTrue(any(depth == 4 for call in bridge.coda_decode for _, depth in call))
        for request in requests:
            first = (request.prompt[-1] + 1) % 10
            self.assertEqual(result.requests[request.request_id].tokens,
                tuple((first + i) % 10 for i in range(request.max_new_tokens)))
