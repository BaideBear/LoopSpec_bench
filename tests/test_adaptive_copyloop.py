from unittest import TestCase

from bench.recurrent.benchmark import policy_for
from bench.recurrent.copyloop import (
    AdaptiveCopyLoop, CopyLoop, CopyPriceAllocator, OnlineAdaptiveCopyLoop, match_width,
)
from bench.recurrent.policies import GreedyPipeline
from bench.recurrent.runtime import Request, Runtime
from test_recurrent_runtime import OracleExecutor


class AdaptiveCopyLoopTests(TestCase):
    def test_match_width_prefers_the_longest_repeated_suffix(self):
        context = (0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4)
        self.assertEqual(match_width(context), 4)
        self.assertEqual(match_width((7, 8, 9, 7, 8)), 2)
        self.assertEqual(match_width((1, 2, 3)), 0)

    def birth_rows(self, policy, token):
        chain = policy._birth((), token)
        return len(chain.rows), tuple(row.token for row in chain.rows)

    def test_copy_length_changes_with_match_width_and_price(self):
        request = Request("a", tuple(range(12)) + (0, 1, 2, 3), 40)
        adaptive = AdaptiveCopyLoop(request, 32, 8, price=0.25)
        wide = self.birth_rows(adaptive, 4)
        self.assertEqual(wide[0], 9)
        narrow = self.birth_rows(adaptive, 99)
        self.assertEqual(narrow[0], 1)

        expensive = AdaptiveCopyLoop(request, 32, 8, price=0.5)
        self.assertEqual(self.birth_rows(expensive, 4)[0], 6)

        fixed = CopyLoop(request, 32, 8, chain_k=6)
        self.assertEqual(self.birth_rows(fixed, 4)[0], 7)

    def test_length_function_can_disable_copy(self):
        request = Request("a", tuple(range(12)) + (0, 1, 2, 3), 40)
        policy = CopyLoop(request, 32, 8, chain_k=8, length_fn=lambda context: 0)
        self.assertEqual(self.birth_rows(policy, 4)[0], 1)

    def test_mixed_batch_outputs_match_full_depth_reference(self):
        requests = [
            Request("a", (0, 1, 2, 3, 4, 5, 0, 1, 2, 3), 12),
            Request("b", (9, 4, 9, 4, 9, 4, 1), 9),
        ]
        reference = Runtime(OracleExecutor(), 2, 40).run(
            requests, lambda r: GreedyPipeline(r, 8))
        result = Runtime(OracleExecutor(), 2, 40).run(
            requests, lambda r: AdaptiveCopyLoop(r, 8, 4, price=0.25))
        for request in requests:
            self.assertEqual(result.requests[request.request_id].tokens,
                             reference.requests[request.request_id].tokens)
        self.assertGreater(result.forwards, 0)

    def test_high_row_price_reduces_actual_rows_without_changing_tokens(self):
        requests = [Request("a", tuple(range(12)) + (0, 1, 2, 3), 24)]
        cheap = Runtime(OracleExecutor(), 1, 40).run(
            requests, lambda r: AdaptiveCopyLoop(r, 8, 4, price=0.25))
        costly = Runtime(OracleExecutor(), 1, 40).run(
            requests, lambda r: AdaptiveCopyLoop(r, 8, 4, price=0.5))
        self.assertEqual(cheap.requests["a"].tokens, costly.requests["a"].tokens)
        self.assertLess(costly.requests["a"].loop_rows, cheap.requests["a"].loop_rows)

    def test_copy_price_can_change_between_births(self):
        request = Request("a", tuple(range(12)) + (0, 1, 2, 3), 40)
        policy = AdaptiveCopyLoop(request, 32, 8, price=0.25)
        self.assertEqual(self.birth_rows(policy, 4)[0], 9)
        policy.copy_price = 0.5
        self.assertEqual(self.birth_rows(policy, 4)[0], 6)

    def test_policy_for_load_uses_the_declared_price(self):
        request = Request("a", (1, 2), 8)
        self.assertEqual(policy_for("copyloop_adaptive_load", 8, depth=8, copy_price=0.5)(request).copy_price,
                         0.5)
        self.assertEqual(policy_for("copyloop_adaptive_load", 8, depth=8)(request).copy_price, 0.25)

    def test_online_survival_records_screening_outcomes(self):
        request = Request("a", tuple(range(12)) + (0, 1, 2, 3), 40)
        policy = OnlineAdaptiveCopyLoop(request, 32, 8, price=0.25)
        chain = policy._birth((), 4)
        self.assertEqual(chain.rows[1].copy_width, 4)
        self.assertEqual(chain.rows[1].copy_index, 1)
        policy._observe_copy(chain, 2)
        self.assertEqual(policy.copy_counts[(4, 1)], (1, 1))
        self.assertEqual(policy.copy_counts[(4, 2)], (0, 1))

    def test_online_survival_shortens_after_repeated_failure(self):
        request = Request("a", tuple(range(12)) + (0, 1, 2, 3), 40)
        policy = OnlineAdaptiveCopyLoop(request, 32, 8, price=0.25, prior_strength=2)
        context = request.prompt + (4,)
        self.assertEqual(policy.length_fn(context), 8)
        chain = policy._birth((), 4)
        for _ in range(20):
            policy._observe_copy(chain, 1)
        self.assertLess(policy.length_fn(context), 8)

    def test_online_policy_matches_full_depth_reference(self):
        requests = [Request("a", tuple(range(12)) + (0, 1, 2, 3), 12)]
        reference = Runtime(OracleExecutor(), 1, 40).run(
            requests, lambda r: GreedyPipeline(r, 8))
        result = Runtime(OracleExecutor(), 1, 40).run(
            requests, lambda r: OnlineAdaptiveCopyLoop(r, 8, 4, price=0.25))
        self.assertEqual(result.requests["a"].tokens, reference.requests["a"].tokens)

    def test_request_allocator_uses_copy_evidence(self):
        allocator = CopyPriceAllocator(8, 4)
        strong = Request("strong", tuple(range(12)) + (0, 1, 2, 3), 8)
        medium = Request("medium", (1, 2, 3, 4, 5, 1, 2, 3), 8)
        weak = Request("weak", (1, 2, 3, 4, 5, 6, 7, 8), 8)
        self.assertEqual(allocator.price(strong), 0.10)
        self.assertEqual(allocator.price(medium), 0.25)
        self.assertEqual(allocator.price(weak), 0.50)
        requests = [strong, medium, weak]
        reference = Runtime(OracleExecutor(), 3, 120).run(
            requests, lambda r: GreedyPipeline(r, 8))
        result = Runtime(OracleExecutor(), 3, 120).run(
            requests, allocator.make_policy)
        self.assertEqual(allocator.assigned,
                         {"strong": 0.10, "medium": 0.25, "weak": 0.50})
        for request in requests:
            self.assertEqual(result.requests[request.request_id].tokens,
                             reference.requests[request.request_id].tokens)
