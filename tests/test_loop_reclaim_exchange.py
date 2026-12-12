"""Cluster-only checks for same-slot handoff traces."""

import copy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1] / "docs/research/loop_reclaim"
sys.path.insert(0, str(ROOT / "gpu"))
from audit_exchange import audit


class ExchangeTests(unittest.TestCase):
    def archives(self):
        files = sorted((ROOT / "evidence").glob("exchange*.json"))
        if not files:
            self.skipTest("No complete handoff JSON archived yet")
        return files

    def test_evidence(self):
        for path in self.archives():
            with self.subTest(path=path.name):
                audit(json.loads(path.read_text()))

    def test_fences(self):
        for path in self.archives():
            base = json.loads(path.read_text())
            for field in ("received", "snapshot", "warm", "outgoing", "capacity"):
                data = copy.deepcopy(base)
                case = data["cases"][0]
                run = next(iter(case["results"].values()))[0]
                if field == "received":
                    run["phases"]["received"][0] = 0
                if field == "snapshot":
                    case["snapshot_equal"] = False
                if field == "warm":
                    run["warm"] = len(run["ms"])
                if field == "outgoing":
                    run["outgoing_sha"] = "bad"
                if field == "capacity":
                    data["arena"] -= 1
                with self.subTest(path=path.name, field=field), self.assertRaises(AssertionError):
                    audit(data)


if __name__ == "__main__":
    unittest.main()
