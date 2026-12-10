import copy
import csv
import unittest

from bench.a800_comparison import comparison_rows, render_comparison
from bench.common import ROOT, read_json


class A800ComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.latency = read_json(ROOT / "docs/benchmarks/latency_ouro_20261125/summary.json")["results"]
        with (ROOT / "docs/benchmarks/a800_20261125/comparison.csv").open() as stream:
            cls.historical = list(csv.DictReader(stream))
        for row in cls.historical:
            row["draft_depth"] = int(row["draft_depth"])
            row["batch_size"] = int(row["batch_size"])
            row["eligible_for_ranking"] = row["eligible_for_ranking"] == "True"
            value = row["request_tokens_per_second"]
            row["request_tokens_per_second"] = float(value) if value else None

    def test_batch_one_metrics_and_validity_all_come_from_the_same_run(self):
        rows = comparison_rows(self.latency, self.historical)
        index = {(r["model"], r["draft_depth"], r["dataset"], r["method"]): r
                 for r in self.latency}
        for row in rows:
            if row["batch_size"] != 1:
                continue
            original = index[row["model"], row["draft_depth"], row["dataset"], row["method"]]
            for field in ("ttft_milliseconds", "tpot_milliseconds", "request_tokens_per_second", "eligible_for_ranking"):
                self.assertEqual(row[field], original[field])
            self.assertEqual(row["source"], "latency_ouro_20261125")

    def test_historical_wfd_cannot_leak_into_graph_columns(self):
        history = copy.deepcopy(self.historical)
        for row in history:
            if row["method"] == "wfd":
                row["request_tokens_per_second"] = 999999
        rows = comparison_rows(self.latency, history)
        self.assertEqual(len(rows), 96)
        for row in rows:
            if row["batch_size"] > 1:
                self.assertIsNone(row["ttft_milliseconds"])
                self.assertIsNone(row["tpot_milliseconds"])
                if row["method"] == "loopcache":
                    self.assertGreater(row["request_tokens_per_second"], 0)
                    self.assertEqual(row["status"], "latency_not_measured")
                else:
                    self.assertIsNone(row["request_tokens_per_second"])
                    self.assertEqual(row["status"], "unsupported")
        table = render_comparison(rows)
        self.assertNotIn("999999", table)
        table_lines = [line for line in table.splitlines() if line.startswith("|")]
        self.assertEqual(len(table_lines), 72)  # 12 tables: header + alignment + four methods
        self.assertTrue(all(len(line.split("|")) == 11 for line in table_lines))

    def test_historical_speedups_are_explicit_and_never_recomputed_for_graph(self):
        rows = comparison_rows(self.latency, self.historical)
        current = next(r for r in rows if (r['model'], r['draft_depth'], r['batch_size'], r['dataset'], r['method'])
                       == ('ouro-1.4b', 1, 1, 'gsm8k', 'wfd'))
        historical = next(r for r in self.historical if (r['model'], r['draft_depth'], r['batch_size'], r['dataset'], r['method'])
                          == ('ouro-1.4b', 1, 1, 'gsm8k', 'wfd'))
        self.assertIsNone(current['paired_request_speedup'])
        self.assertEqual(current['historical_own_ar_speedup'], float(historical['own_ar_speedup']))
        self.assertEqual(current['execution'], 'cuda_graph_R')
        self.assertEqual(current['historical_ar_execution'], 'eager_R')
        table = render_comparison(rows)
        self.assertIn('GSM8K AR 加速比', table)
        self.assertIn('历史 2.13×（eager）', table)
        self.assertIn('历史 2.39×', table)

    def test_huginn_and_humaneval_use_their_own_depths_and_measured_batches(self):
        measured = copy.deepcopy(self.latency)
        for original in self.latency:
            if original["dataset"] == "gsm8k":
                row = dict(original, dataset="humaneval", source="expanded")
                measured.append(row)
        for original in list(measured):
            if original["model"] == "ouro-1.4b":
                row = dict(original, model="huginn-3.5b", draft_depth=original["draft_depth"] * 8,
                           source="expanded")
                measured.append(row)
                if row["method"] == "loopcache":
                    measured.append(dict(row, batch_size=4, ttft_milliseconds=123.0,
                                         request_tokens_per_second=456.0))
        rows = comparison_rows(measured, self.historical)
        self.assertEqual(len(rows), 54 * 4)
        huginn = [r for r in rows if r["model"] == "huginn-3.5b"]
        self.assertEqual({r["draft_depth"] for r in huginn}, {8, 16})
        self.assertTrue(all(r["total_depth"] == 32 and r["dtype"] == "bfloat16" for r in huginn))
        for row in huginn:
            if row["method"] == "loopcache" and row["batch_size"] == 4:
                self.assertEqual(row["ttft_milliseconds"], 123.0)
                self.assertEqual(row["request_tokens_per_second"], 456.0)
                self.assertEqual(row["source"], "expanded")
