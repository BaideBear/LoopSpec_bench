from unittest import TestCase

from scripts.diagnose_huginn_batch_tail import aggregate, completion_proxies


def arm(seconds, latencies):
    return dict(batch_seconds=seconds,
                requests=[dict(request_seconds=value, loop_steps=int(2*value)) for value in latencies])


class BatchTailTests(TestCase):
    def test_synchronous_and_heterogeneous_completions_use_nearest_rank(self):
        self.assertEqual(completion_proxies(arm(8, [8, 8, 8, 8]))["residual_after_p75_seconds"], 0)
        values = completion_proxies(arm(8, [2, 2, 2, 8]))
        self.assertEqual(values["reported_latency_p75"], 2)
        self.assertEqual(values["residual_after_p75_seconds"], 6)
        self.assertEqual(aggregate([values])["reported_mean_latency_over_batch"], 14/32)

    def test_weighted_residual_is_not_mean_of_case_ratios_and_invalid_units_reject(self):
        a = completion_proxies(arm(8, [2, 2, 2, 8]))
        b = completion_proxies(arm(2, [2, 2, 2, 2]))
        self.assertEqual(aggregate([a, b])["residual_after_p75_share"], .6)
        with self.assertRaises(ValueError):
            completion_proxies(arm(1, [2]))
