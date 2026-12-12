"""Regressions for prefill/first-block co-verification, without CUDA."""

from pathlib import Path
import copy
import json
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1] / "docs/research/loop_reclaim"
sys.path.insert(0, str(ROOT / "gpu"))
from audit_boundary import audit


class BoundaryTest(unittest.TestCase):
    def test_groups(self):
        for path in sorted((ROOT / "evidence").glob("boundary*.json")):
            with self.subTest(name=path.name):
                audit(json.loads(path.read_text()))

    def test_reject_corruption(self):
        src = json.loads((ROOT / "evidence/boundary02.json").read_text())
        for key, val in [("counts", [[1] * 4]), ("ms", [[1]]), ("sha", "changed")]:
            data = copy.deepcopy(src)
            data["panels"][0]["results"]["seed"][key] = val
            with self.subTest(key=key), self.assertRaises(AssertionError):
                audit(data)


if __name__ == "__main__":
    unittest.main()
