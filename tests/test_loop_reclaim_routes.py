from pathlib import Path
import json
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1] / "docs/research/loop_reclaim"
sys.path.insert(0, str(ROOT / "gpu"))
from prefix_routes import routes, summary


class RouteTests(unittest.TestCase):
    def test_reanchor(self):
        examples = {0: [(16, 3)], 2: [(16, 4)], 3: [(16, 1)], 4: [(16, 2)]}
        self.assertEqual(routes(examples, 0, 6), ([3, 1, 2], [2, 4]))
        del examples[2]
        self.assertEqual(routes(examples, 0, 6), ([3, 1, 2], [3, 1, 2]))
        examples[0].append((2, 1))
        with self.assertRaises(AssertionError):
            routes(examples, 0, 6)

    def test_censored_native(self):
        with self.assertRaises(AssertionError):
            routes({0: [(2, 2)], 2: [(16, 2)]}, 0, 4)

    def test_archives(self):
        specs = [
            ["budget01"],
            ["budget03"],
            ["chain01"],
            ["chain03", "chain04"],
            ["refill01", "refill02"],
        ]
        for spec in specs:
            records = [json.loads((ROOT / "evidence" / (p + ".json")).read_text()) for p in spec]
            with self.subTest(spec=spec):
                report = summary(records)
                self.assertLessEqual(report["total"][1], report["total"][0])
                self.assertGreater(report["possible"], report["observed"])
