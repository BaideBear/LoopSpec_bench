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


def import_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "gpu" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ReclaimEvidenceTest(unittest.TestCase):
    def test_bound_and_oracles(self):
        capacity = import_script("capacity")
        oracle = import_script("oracle")
        self.assertEqual(capacity.self_test(), 7380)
        self.assertIsNone(oracle.oracle_chunks([6, 7], 8, 4, 10, "front"))
        self.assertIsNone(oracle.oracle_chunks([6, 7], 9, 4, 10, "deep"))
        for path in sorted(EVIDENCE.glob("long*.json")):
            data = json.loads(path.read_text())
            cfg = data["config"]
            if not cfg.get("oracle"):
                continue
            cap = cfg["cap"]
            room = 512 - cfg["active"] * 16
            p = cfg["rounds"] * cfg["tile"]
            results = data["results"]
            verify = [r["verify"] for r in results["physical"]["diagnostics"]["decisions"]]
            for side in ("front", "deep"):
                name = "physical_oracle_" + side
                x = oracle.oracle_chunks(verify, p, room, cap, side)
                if x is None:
                    self.assertNotIn(name, results)
                    continue
                got = [r["prefill"] for r in results[name]["diagnostics"]["decisions"]]
                self.assertEqual(x, got)
                f = max(x) if side == "front" else room
                d = max(a + b for a, b in zip(x, verify)) if side == "deep" else cap
                self.assertGreaterEqual(sum(min(f, d - v) for v in verify), p)
                f -= int(side == "front")
                d -= int(side == "deep")
                self.assertLess(sum(min(f, d - v) for v in verify), p)
            if cfg.get("max_ready"):
                deep = [cap - v for v in verify]
                possible = capacity.capacity([room] * len(deep), deep)[2] >= p
                steps = results["physical_spread"]["diagnostics"]["decisions"]
                self.assertEqual(all(s["cap"] <= cap for s in steps), possible)
            if cfg.get("buffer"):
                steps = results["physical_buffer"]["diagnostics"]["decisions"]
                early = [room + 32] + [room] * (len(verify) - 1)
                possible = capacity.capacity(early, [cap - v for v in verify])[2] >= p
                self.assertEqual(all(s["cap"] <= cap for s in steps), possible)
                self.assertEqual(steps[0]["ready"], room + 32)
                self.assertEqual(steps[-1]["done"], p)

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
                with self.subTest(column=column), self.assertRaises(
                    AssertionError
                ), contextlib.redirect_stdout(io.StringIO()):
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
