"""Cross-check real DMA schedules, delivered packets, and deliberate corruption."""

import copy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1] / "docs/research/loop_reclaim"
sys.path.insert(0, str(ROOT / "gpu"))
import audit_resume
import audit_reload


class RestoreTests(unittest.TestCase):
    def test_evidence(self):
        for name, module in [("restore", audit_resume), ("reload", audit_reload)]:
            paths = list((ROOT / "evidence").glob(name + "*.json"))
            self.assertTrue(paths)
            for path in paths:
                with self.subTest(path=path.name):
                    module.audit(json.loads(path.read_text()))

    def test_transfer(self):
        src = json.loads((ROOT / "evidence" / "restore01.json").read_text())
        data = copy.deepcopy(src)
        data["groups"][8][-1] = 31
        with self.assertRaises(AssertionError):
            audit_resume.audit(data)
        src["cases"][0]["results"]["stream1"][0]["phases"][2] = 1e6
        with self.assertRaises(AssertionError):
            audit_resume.audit(src)

    def test_decision(self):
        src = json.loads((ROOT / "evidence" / "reload01.json").read_text())
        for field in ["spare", "counts", "sha"]:
            data = copy.deepcopy(src)
            r = data["cases"][0]["results"]["slack4"][0]
            if field == "counts":
                r[field][0][0] = 0
            else:
                r[field] = -1
            with self.subTest(field=field), self.assertRaises(AssertionError):
                audit_reload.audit(data)


if __name__ == "__main__":
    unittest.main()
