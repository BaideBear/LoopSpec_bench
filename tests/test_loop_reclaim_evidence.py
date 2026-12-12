"""Regression tests against archived GPU measurements. No model or GPU required."""
import contextlib
import copy
import io
import importlib.util
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1] / "docs/research/loop_reclaim"
EVIDENCE = ROOT / "evidence"
SPEC = importlib.util.spec_from_file_location("reclaim_audit", ROOT / "gpu/audit_long.py")
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)


class ReclaimEvidenceTest(unittest.TestCase):
    def test_long_cases(self):
        cases = sorted(EVIDENCE.glob("long*.json"))
        self.assertTrue(cases)
        for path in cases:
            with self.subTest(path=path.name), contextlib.redirect_stdout(io.StringIO()):
                AUDIT.audit(path)

    def test_detect_invalid_frontiers(self):
        from tempfile import TemporaryDirectory

        source = json.loads((EVIDENCE / "long01.json").read_text())
        with TemporaryDirectory() as folder:
            bad = Path(folder) / "bad.json"
            for column in ("done", "verify", "prefill", "ready"):
                data = copy.deepcopy(source)
                data["results"]["cap_only"]["diagnostics"]["decisions"][1][column] = 0
                bad.write_text(json.dumps(data))
                with self.subTest(column=column), self.assertRaises(AssertionError), contextlib.redirect_stdout(io.StringIO()):
                    AUDIT.audit(bad)

    def test_matched_progress_and_negative_control(self):
        for name, expect_match in (("equal01", False), ("equal02", True)):
            data = json.loads((EVIDENCE / (name + ".json")).read_text())
            results = list(data["results"].values())
            hashes = {r["diagnostics"]["output_sha256"] for r in results}
            self.assertEqual(len(hashes) == 1, expect_match)
            self.assertEqual(all(not r["target_disagreements"] for r in results), expect_match)
            self.assertTrue(all(r["diagnostics"]["all_prompts_match"] for r in results))


if __name__ == "__main__":
    unittest.main()
