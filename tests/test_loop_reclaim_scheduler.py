"""Check chronology, full-budget exposure and empty-queue invariants on n33."""

import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1] / "docs/research/loop_reclaim"
sys.path.insert(0, str(ROOT / "gpu"))
from audit_schedule import audit, validate


class ScheduleTests(unittest.TestCase):
    def test_queue_row(self):
        cfg = dict(batch=2, wave=1, interval_ms=50, tokens=6)
        row = dict(
            scheduled=[0, 50],
            ingress=[0.5, 52],
            free=100,
            packets=[[10, [[0, 1]]], [60, [[1, 1]]], [150, [[0, 5], [1, 5]]]],
            batches=[["extend", 1, 10.1], ["extend", 1, 60.1], ["decode", 2, 150.1]],
            graphs_before=[2, 2, 2],
            graphs_after=[2, 2, 2],
            counts={"pure_one": 1},
            actions=[[2, False, "one"]],
        )
        result = validate(row, cfg, "switch")
        self.assertEqual(result["ttft"], 10)
        self.assertEqual(result["finish"], 125)
        for key, val in [
            ("ingress", [0.5, 49]),
            ("graphs_after", [3, 2, 2]),
            ("actions", [[5, False, "two"]]),
            ("free", 0),
            ("packets", row["packets"][1:]),
        ]:
            with self.subTest(key=key), self.assertRaises(AssertionError):
                validate({**row, key: val}, cfg, "switch")

    def test_recorded_runs(self):
        paths = sorted((ROOT / "evidence").glob("schedule*.json"))
        if not paths:
            self.skipTest("No completed native scheduler measurement yet")
        for path in paths:
            with self.subTest(path=path.name):
                data = json.loads(path.read_text())
                audit(data)
                key = next(iter(data["results"]))
                data["results"][key][0]["free"] += 1
                with self.assertRaises(AssertionError):
                    audit(data)
