"""Cluster CPU checks for closed-queue replay and gap in the timing evidence."""

from pathlib import Path
import json
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1] / "docs/research/loop_reclaim"
sys.path.insert(0, str(ROOT / "gpu"))
from replay_fifo import path, sweep, verify
from prefix_routes import summary


class FIFOReplayTests(unittest.TestCase):
    def setUp(self):
        self.data = json.loads((ROOT / "evidence/refill03.json").read_text())

    def test_reproduced(self):
        self.assertEqual(verify(self.data), sorted(self.data["results"]))
        routes = summary([self.data])
        self.assertTrue(routes["complete"])
        self.assertEqual(routes["total"], [1323, 1307])

    def test_budget(self):
        for budget in (96, 128, 160, 192, 224, 256, 320, 384):
            for mode in ("flat", "draft"):
                sent = [0] * 48
                for e in path(self.data, mode, budget):
                    if e["kind"] == mode:
                        self.assertEqual(len(e["widths"]), 32)
                        self.assertEqual(sum(e["widths"]), budget)
                    for i, c in zip(e["requests"], e["commits"], strict=True):
                        sent[i] += c
                self.assertEqual(sent, [96] * 48)

    def test_missing_timing_blocks_point_forecast(self):
        report = sweep(self.data, [128, 256])
        self.assertTrue(any(r["missing"] for r in report["candidates"]))
        for c in report["candidates"]:
            self.assertEqual(c["break_even_ms"] is None, bool(c["missing"]))
        self.assertEqual(report["full_256_ms"], report["candidates"][-1]["break_even_ms"])

    def test_mutated_table(self):
        self.data["prefix_table"]["transitions"][0][0][0] = 1
        with self.assertRaises(AssertionError):
            verify(self.data)
