"""The prefix table has a one-token anchor. No EOS or two-block inference."""

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1] / "docs/research/loop_reclaim"
sys.path.insert(0, str(ROOT / "gpu"))
from audit_table import check_table, check_topk


class TableTests(unittest.TestCase):
    def test_tail_and_tied_scores(self):
        states = [(2, list(range(1, 16))), (1, list(range(1, 16)))]
        self.assertEqual(check_topk(states, [3, 3], [1, 2]), 1)
        self.assertEqual(check_topk(states, [3, 1], [2, 1]), 0)
        with self.assertRaises(AssertionError):
            check_topk(states, [3, 1], [1, 2])

    def test_ledger_and_scoring(self):
        table = dict(
            version=1,
            input_sha="a",
            output_sha="b",
            future_pages_checked=3,
            transitions=[
                [[2, list(range(1, 16))], [2, list(range(1, 16))], [1, list(range(1, 16))]]
            ],
        )
        events = [
            dict(kind=k, requests=[0], commits=[c])
            for k, c in [("prefill", 1), ("one", 2), ("one", 1)]
        ]
        data = dict(
            config=dict(requests=1, batch=32, tokens=4, prefix_table=True),
            results=dict(one=dict(sha="b", events=events)),
            input_sha="a",
            target_disagreements={"b": []},
            prefix_table=table,
        )
        self.assertEqual(check_table(data)["one"]["verified_single"], 2)
        table["transitions"][0][0][0] = 3
        with self.assertRaises(AssertionError):
            check_table(data)


if __name__ == "__main__":
    unittest.main()
