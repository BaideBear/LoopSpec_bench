from math import log
from unittest import TestCase

from bench.recurrent.credit_chain import SparseCreditChain, credit_log_odds, expected_next_delay
from bench.recurrent.policies import GreedyPipeline
from bench.recurrent.runtime import Readout, Request, Runtime
from test_recurrent_runtime import OracleExecutor


class CreditChainTests(TestCase):
    def test_hard_guard_has_a_strong_new_candidate_counterexample(self):
        result = expected_next_delay(.02, .95, 16, 8)
        self.assertGreater(result["keep"], result["replace"])
        self.assertGreater(log(.95/.02), credit_log_odds(16, 8))
        self.assertEqual(expected_next_delay(.4, .55, 16, 8),
                         dict(keep=22.4, replace=27.6))

    def test_threshold_agrees_with_exact_local_surrogate(self):
        for invested in (0, 4, 8, 16):
            for remaining in (4, 8, 16):
                if invested+remaining > 32:
                    continue
                for old, new in ((.4, .55), (.02, .95), (.2, .7), (.6, .3)):
                    cost = expected_next_delay(old, new, invested, remaining)
                    self.assertEqual(cost["replace"] < cost["keep"],
                                     log(new/old) > credit_log_odds(invested, remaining))
        with self.assertRaises(ValueError):
            credit_log_odds(24, 16)
        with self.assertRaises(ValueError):
            expected_next_delay(.7, .6, 8, 16)

    def policy_at(self, parent_depth, child_depth):
        policy = SparseCreditChain(Request("a", (1,), 20))
        policy.start(3)
        parent = policy.frontier[0]
        child = policy._birth(4, parent)
        parent.completed, child.completed = parent_depth, child_depth
        policy.frontier.append(child)
        return policy, parent, child

    def test_weak_feedback_keeps_credit_strong_feedback_overrides(self):
        for gap, replaces in ((.1, False), (4., True)):
            policy, parent, child = self.policy_at(23, 15)
            lanes = policy.plan()
            self.assertEqual(lanes[0].compare_token, child.token)
            policy.step(lanes, {parent.key:Readout(5, advantage=gap),
                **{lane.key:Readout(6) for lane in lanes[1:] if lane.readout is not None}})
            self.assertEqual(policy.frontier[1].token, 5 if replaces else 4)
            self.assertEqual(policy.credit_replaced, int(replaces))

    def test_target_rejection_overrides_any_sunk_progress(self):
        policy, parent, child = self.policy_at(31, 23)
        lanes = policy.plan()
        decisions = {lane.key:Readout(7) for lane in lanes if lane.readout is not None}
        retained = policy.step(lanes, decisions)
        self.assertEqual(policy.output[-1], 7)
        self.assertEqual(policy.frontier[0].token, 7)
        self.assertIn(child.key, retained.discarded)

    def test_mixed_batch_outputs_remain_full_target_exact(self):
        def predict(prefix, role):
            token = (sum(prefix)*3+len(prefix)) % 11
            return Readout((token+(role == "draft" and sum(prefix)%3 != 0)) % 11,
                           advantage=.75)
        requests = [Request("a", (1, 3), 20), Request("b", (7,), 13)]
        reference = Runtime(OracleExecutor(predict), 2, 16).run(
            requests, lambda r:GreedyPipeline(r, 32))
        result = Runtime(OracleExecutor(predict), 2, 16).run(requests, SparseCreditChain)
        for request in requests:
            self.assertEqual(result.requests[request.request_id].tokens,
                             reference.requests[request.request_id].tokens)
