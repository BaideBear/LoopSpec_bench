"""Check the two-block replay invariants on the cluster."""

import copy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1] / "docs/research/loop_reclaim"
sys.path.insert(0, str(ROOT / "gpu"))
from audit_chain import audit


class ChainTest(unittest.TestCase):
    def test_all(self):
        paths = sorted((ROOT / "evidence").glob("chain*.json"))
        self.assertTrue(paths)
        for path in paths:
            with self.subTest(path=path.name):
                audit(json.loads(path.read_text()))

    def test_corruption(self):
        src = json.loads((ROOT / "evidence/chain01.json").read_text())
        for field in ("widths", "cut", "selected", "commits"):
            data = copy.deepcopy(src)
            event = next(
                x for x in data["results"]["splice-4-256"]["emissions"] if x["kind"] == "splice"
            )
            event[field][0] = -1
            with self.subTest(field=field), self.assertRaises(AssertionError):
                audit(data)


if __name__ == "__main__":
    unittest.main()
