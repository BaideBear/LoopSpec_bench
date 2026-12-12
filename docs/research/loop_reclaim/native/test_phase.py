"""Exact hand calculations for the small causal replay. Cluster CPU only."""
import unittest

from phase import replay


def make(n=3, correct=True):
    return [dict(target_token=7, depths={str(d): dict(argmax=7 if correct else 8)
                                         for d in range(4, 32, 4)}) for _ in range(n)]


class TestSchedule(unittest.TestCase):
    def test_ar_shared_reads(self):
        r = replay([make(), make()], [0, 0], "ar")
        self.assertEqual((r["busy"], r["groups"], r["rows"]), (24, 24, 48))
        self.assertEqual(r["attempts"], 0)

    def test_promotion_and_no_early_read(self):
        # First child progresses seven quanta. The next is read at depth 28.
        # No speculative child may use the readout at a skipped earlier depth.
        trace = make()
        trace[1]["depths"] = {"28": {"argmax": 7}}
        trace[2]["depths"] = {}
        r = replay([trace], [0], "fixed", 1)
        self.assertEqual((r["busy"], r["rows"], r["hits"]), (16, 24, 2))
        self.assertEqual(r["reused_quanta"], 8)

    def test_miss_preserves_root_progress(self):
        r = replay([make(correct=False)], [3], "group", 4, 0)
        self.assertEqual(r["mean_response"], 24)
        self.assertEqual(r["hits"], 0)
        self.assertGreater(r["rows"], 24)
        self.assertEqual(r["groups"], r["rows"])

    def test_single_token(self):
        r = replay([make(1)], [3], "group", 4, 0)
        self.assertEqual((r["groups"], r["attempts"], r["mean_response"]), (8, 0, 8))
        self.assertEqual(replay([make(1)], [3], "wait", 4, 0)["mean_response"], 9)

    def test_barrier_free_alignment(self):
        r = replay([make(2), make(2)], [0, 1], "group", 4, 0)
        # Both children start at time 4 and end at 12. Two roots of 8
        # quanta plus one coalesced child stream of 8 quanta.
        self.assertEqual((r["groups"], r["makespan"], r["rows"]), (24, 12, 32))
        self.assertEqual(r["mean_response"], 11.5)
        self.assertEqual(replay([make(2), make(2)], [0, 1], "fixed", 4)["groups"], 32)


if __name__ == "__main__":
    unittest.main()
