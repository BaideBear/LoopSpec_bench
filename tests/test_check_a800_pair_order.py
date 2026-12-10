from hashlib import sha256
from math import exp, expm1
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import json

from scripts.check_a800_pair_order import check, contrasts, summarize


class PairOrderTests(TestCase):
    method = "loopfill"

    def pairs(self, ar_effect, method_effect, *, sample="gsm8k:0"):
        return [
            dict(method=self.method, samples=[sample], repeat=i,
                 order=["ar", self.method] if i % 2 == 0 else [self.method, "ar"],
                 arms={
                     "ar": dict(batch_seconds=exp(3 + i * .2 + ar_effect * (i % 2 == 0)),
                                decode_seconds=exp(2 + i * .3)),
                     self.method: dict(batch_seconds=exp(1 + i * .1 + method_effect * (i % 2 == 0)),
                                       decode_seconds=exp(.5 + i * .1)),
                 })
            for i in range(5)
        ]

    def test_detects_order_contrast_without_confusing_linear_drift(self):
        pairs = self.pairs(.2, -.1)
        batch = contrasts(pairs, self.method, "batch_seconds")
        for field, expected in (("ar_seconds", .2), ("method_seconds", -.1), ("paired_time_ratio", .3)):
            self.assertAlmostEqual(batch[field]["raw"], expected)
            self.assertAlmostEqual(batch[field]["detrended"], expected)
        for value in contrasts(pairs, self.method, "decode_seconds").values():
            self.assertAlmostEqual(value["detrended"], 0)

    def test_reports_effects_per_method_dataset_and_scope(self):
        report = summarize(dict(pairs=self.pairs(.1, 0) + self.pairs(.3, 0, sample="gsm8k:1")
                                + self.pairs(-.1, 0, sample="humaneval:0")))
        gsm8k = [row for row in report if row["dataset"] == "gsm8k" and row["scope"] == "batch_seconds"][0]
        self.assertEqual(gsm8k["cases"], 2)
        ratio = gsm8k["effects"]["paired_time_ratio"]
        self.assertAlmostEqual(ratio["median_detrended_percent"], 100 * expm1(.2))
        self.assertEqual(ratio["extreme_case_first_sample"], "gsm8k:1")

    def test_rejects_missing_repeats_and_non_alternating_order(self):
        pairs = self.pairs(.1, 0)
        with self.assertRaisesRegex(ValueError, "five complete alternating"):
            contrasts(pairs[:-1], self.method, "batch_seconds")
        pairs[1]["order"].reverse()
        with self.assertRaisesRegex(ValueError, "five complete alternating"):
            contrasts(pairs, self.method, "batch_seconds")

    def test_requires_complete_audited_inputs_with_matching_digest(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "timing.json"
            path.write_text(json.dumps(dict(pairs=self.pairs(.1, 0))))
            cell = dict(status="ok", model="ouro-2.6b", workload="historical", draft=1, batch=2,
                        gpu_uuid="uuid", strict_pairs=5,
                        timing=dict(path=str(path), sha256=sha256(path.read_bytes()).hexdigest()))
            coverage = dict(cells=[cell], execution_source_by_model={cell["model"]: "fingerprint"})
            with patch("scripts.check_a800_pair_order.audit", return_value=coverage):
                args = dict(bundles=[], pipelines=[Path(root)], references={}, profile="native-packloop")
                report = check({}, Path(root), **args)
                self.assertTrue(report["diagnostic_only"])
                self.assertEqual(report["cells"][0]["pairs"], 5)
                cell["status"] = "incomplete"
                with self.assertRaisesRegex(ValueError, "strictly accepted"):
                    check({}, Path(root), **args)
                cell["status"] = "ok"
                path.write_text("{}")
                with self.assertRaisesRegex(ValueError, "changed after"):
                    check({}, Path(root), **args)
