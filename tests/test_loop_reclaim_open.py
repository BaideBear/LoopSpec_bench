"""Validate all open-arrival replays without CUDA."""

import copy
import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parents[1] / "docs/research/loop_reclaim"
sys.path.insert(0, str(HERE / "gpu"))
import audit_open
import open_policy


class TestOpenLoop(unittest.TestCase):
    def test_all(self):
        for path in sorted((HERE / "evidence").glob("open*.json")):
            with self.subTest(name=path.name):
                summary = audit_open.audit(json.loads(path.read_text()))
                self.assertEqual(set(summary), set(open_policy.POLICIES))

    def test_mutations(self):
        src = json.loads((HERE / "evidence/open01.json").read_text())
        for key, val in [
            ("poll_ms", 0),
            ("visitor", 0),
            ("width", 100),
            ("done", 0),
            ("cap", 789),
            ("a_counts", [1] * 17),
        ]:
            data = copy.deepcopy(src)
            data["runs"][0]["steps"][1][key] = val
            with self.subTest(key=key), self.assertRaises(AssertionError):
                audit_open.audit(data)
        for key, val in [("slot", 1), ("arrival_ms", 0), ("emits", [[200, 1]])]:
            data = copy.deepcopy(src)
            data["runs"][0]["requests"][0][key] = val
            with self.subTest(key=key), self.assertRaises(AssertionError):
                audit_open.audit(data)


if __name__ == "__main__":
    unittest.main()
