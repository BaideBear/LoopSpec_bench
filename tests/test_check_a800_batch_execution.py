from copy import deepcopy
from itertools import product
from unittest import TestCase

from scripts.check_a800_batch_execution import arm_counts, summarize


def counts(sequence, batch, *, candidate_width=1):
    requests = []
    for row in range(batch):
        steps = sum(n > row for n in sequence)
        requests.append(dict(loop_steps=steps, loop_rows=steps * candidate_width))
    return dict(
        recurrent_forwards=len(sequence), mixed_forwards=sum(n > 1 for n in sequence),
        max_forward_requests=max(sequence), max_width=max(sequence) * candidate_width, requests=requests,
        loop_steps=sum(sequence), loop_rows=sum(sequence) * candidate_width,
    )


class BatchExecutionTests(TestCase):
    def test_bounds_are_exact_extremes_for_all_small_histograms(self):
        for batch in range(1, 5):
            groups = {}
            for seq in product(range(1, batch + 1), repeat=5):
                if max(seq) == batch:
                    groups.setdefault((sum(seq), sum(n > 1 for n in seq)), []).append(seq)
            for choices in groups.values():
                arm = counts(choices[0], batch)
                result = arm_counts(arm, batch, tokens=3)
                full = [seq.count(batch) for seq in choices]
                self.assertEqual((result["full_forwards_lo"], result["full_forwards_hi"]), (min(full), max(full)))

    def test_count_mutations_and_ar_execution(self):
        good = counts([4] * 6, 4)
        self.assertEqual(arm_counts(good, 4, ar_depth=3, tokens=3)["full_forwards_lo"], 6)
        for field, replacement in (("loop_steps", 25), ("mixed_forwards", 7), ("max_width", 3),
                                   ("recurrent_forwards", True), ("mixed_forwards", 2)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                arm_counts(dict(good, **{field: replacement}), 4, tokens=3)
        bad = deepcopy(good)
        bad["requests"][0]["loop_rows"] = 5
        with self.assertRaises(ValueError):
            arm_counts(bad, 4, tokens=3)
        with self.assertRaisesRegex(ValueError, "Shared AR"):
            arm_counts(counts([4, 2, 1], 4), 4, ar_depth=3, tokens=2)
        with self.assertRaisesRegex(ValueError, "Shared AR"):
            arm_counts(counts([4] * 6, 4, candidate_width=2), 4, ar_depth=3, tokens=3)

    def test_distinguishes_mean_request_batch_from_candidate_width(self):
        method = "packloop"
        ar = counts([4] * 6, 4)
        a = counts([4, 2, 2, 1], 4, candidate_width=4)
        b = counts([4, 4, 4], 4, candidate_width=3)
        timing = dict(setup=dict(batch=4, target_depth=3, tokens=3), pairs=[
            dict(method=method, samples=["math500:0"] * 4, arms={"ar": ar, method: spec})
            for spec in (a, b)
        ])
        shared, spec = summarize(timing)
        self.assertEqual((shared["mean_requests_per_forward"], shared["full_forward_fraction_bounds"]), (4, [1, 1]))
        self.assertEqual(spec["mean_requests_per_forward"], 3)
        self.assertEqual(spec["mean_candidate_rows_per_forward"], 72 / 7)
        self.assertEqual(spec["full_forward_fraction_bounds"], [4 / 7, 4 / 7])
