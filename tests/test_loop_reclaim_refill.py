"""Reject corrupt queue histories and same-prefix counterfactuals on cluster CPU."""

import copy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1] / "docs/research/loop_reclaim"
sys.path.insert(0, str(ROOT / "gpu"))
import audit_refill
import audit_probe


def load(name):
    return json.loads((ROOT / "evidence" / name).read_text())


class RefillTests(unittest.TestCase):
    def test_archives(self):
        for prefix, module in [("probe", audit_probe), ("refill", audit_refill)]:
            paths = list((ROOT / "evidence").glob(prefix + "*.json"))
            self.assertTrue(paths)
            for path in paths:
                with self.subTest(path=path.name):
                    module.audit(load(path.name))

    def test_counterfactual(self):
        data = load("probe01.json")
        data["records"][0][0][6] += 1
        with self.assertRaises(AssertionError):
            audit_probe.audit(data)

    def test_fifo(self):
        original = load("refill01.json")
        for field in ("slots", "requests", "commits"):
            data = copy.deepcopy(original)
            events = data["results"]["one"]["events"]
            recycled = next(
                e for e in events if e["kind"] == "prefill" and min(e["requests"]) >= 16
            )
            recycled[field][0] = -1
            with self.subTest(field=field), self.assertRaises(AssertionError):
                audit_refill.audit(data)

    def test_ranking_and_clock(self):
        original = load("refill01.json")
        bad = copy.deepcopy(original)
        event = next(
            e
            for e in bad["results"]["conf-6-256"]["events"]
            if e["kind"] == "splice" and sum(s >= 0 for s in e["scores"]) > 6
        )
        event["scores"][event["selected"][0]] = 0
        with self.assertRaises(AssertionError):
            audit_refill.audit(bad)
        original["results"]["one"]["ms"][0][1] = 0
        with self.assertRaises(AssertionError):
            audit_refill.audit(original)


if __name__ == "__main__":
    unittest.main()
