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
import reload_envelope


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

    def test_partial(self):
        src = json.loads((ROOT / "evidence" / "reload03.json").read_text())
        for field in ["cold", "prior_sha", "action"]:
            data = copy.deepcopy(src)
            case = data["cases"][1]
            if field == "action":
                case["results"]["ladder2"][0]["action"] = "bad"
            else:
                case[field] = -1
            with self.subTest(field=field), self.assertRaises(AssertionError):
                audit_reload.audit(data)

    def test_envelope(self):
        cases = json.loads((ROOT / "evidence" / "reload03.json").read_text())["cases"]
        keys = ["stream1", "native2", "stream2"]

        def score(mode, candidates=keys):
            return reload_envelope.policies(cases, candidates, 5, mode)

        self.assertAlmostEqual(score("global"), 396.807, places=3)
        self.assertLess(score("global"), score("each"))
        self.assertLess(score("global", keys + ["thin-4-128"]), score("global"))
        self.assertEqual(reload_envelope.lower([(1, 7), (2, 6), (3, 1)], 2), 4)
        self.assertEqual(reload_envelope.lower([(1, 7), (2, 2), (3, 1)], 2), 2)


if __name__ == "__main__":
    unittest.main()
