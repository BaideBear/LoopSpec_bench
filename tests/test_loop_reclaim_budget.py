"""The H800 run is not needed to check per-lane commit/compaction invariants."""

import copy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1] / "docs/research/loop_reclaim"
sys.path.insert(0, str(ROOT / "gpu"))
from audit_budget import audit
from packet_progress import compare


class BudgetTest(unittest.TestCase):
    def test_results(self):
        paths = sorted((ROOT / "evidence").glob("budget*.json"))
        self.assertTrue(paths)
        for path in paths:
            with self.subTest(file=path.name):
                audit(json.loads(path.read_text()))

    def test_packet_progress(self):
        data = json.loads((ROOT / "evidence/budget01.json").read_text())
        report = compare(data)
        self.assertEqual(report["native"]["tokens_at_end"], 1298)
        self.assertEqual(report["late-320-256"]["lag_area"], 0)
        self.assertEqual(report["draft-256-256"]["lag_area"], 4)
        self.assertEqual(report["draft-256-256"]["final_lag"], 0)

    def test_reject_bad_row_assignment(self):
        src = json.loads((ROOT / "evidence/budget01.json").read_text())
        for k in ("tail", "widths", "counts", "ms"):
            data = copy.deepcopy(src)
            v = data["results"]["dual-256-192"]
            if k == "tail":
                v[k][0] = 0
            elif k == "widths":
                v[k][0][1][0] += 1
            else:
                v[k][0][0] = 0
            with self.subTest(field=k), self.assertRaises(AssertionError):
                audit(data)


if __name__ == "__main__":
    unittest.main()
