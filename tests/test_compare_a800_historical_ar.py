from copy import deepcopy
from unittest import TestCase

from scripts.compare_a800_historical_ar import compare_audited


class HistoricalARBatchComparisonTests(TestCase):
    def timing(self, batch, *outcomes):
        setup = dict(model="huginn-3.5b", workload="historical", draft=8, gpu_uuid="same",
                     batch=batch, cases_sha256=f"cases-{batch}",
                     arena=dict(layout="huginn_role_compact", shared_prompt_kv=True,
                                mapping_rows=batch * 2, logical_kv_slots=batch * 10, sglang_memory_fraction=None),
                     packloop_adaptive=dict(calibration_sha256=f"calibration-{batch}", width_sweep_sha256="width"))
        pairs = []
        for i, options in enumerate(outcomes):
            for repeat, output in enumerate(options):
                row = dict(input_sha256=f"prompt-{i}", output_sha256=output)
                diff = None if output == "exact" else {"index": 2, "actual": 4, "expected": 6}
                pairs.append(dict(samples=[f"gsm8k:{i}"] * batch, method="packloop", repeat=repeat,
                                  arms={"ar": {"requests": [dict(row) for _ in range(batch)]}},
                                  drift_evidence={"hf": {"ar": [diff] * batch}}, shared_ar_match=True))
        return dict(setup=setup, pairs=pairs)

    def test_sealed_overlap_and_method_disagreement_are_distinct(self):
        a, b, c = (self.timing(1, ["drift"], ["exact"], ["exact"]),
                   self.timing(2, ["drift"], ["exact"]), self.timing(8, ["drift"]))
        c["pairs"][0]["shared_ar_match"] = False
        report = compare_audited([c, a, b])
        self.assertEqual(report["counts"], {"same_hf_drift": 1, "same_hf_match": 1, "uncompared": 1})
        first, second, third = report["samples"]
        self.assertTrue(first["present_in_all_batches"])
        self.assertEqual([r["output_row_counts"] for r in first["observations"]], [{"drift": n} for n in (1, 2, 8)])
        self.assertEqual(first["observations"][-1]["method_disagreements"], 1)
        self.assertFalse(second["present_in_all_batches"] or third["present_in_all_batches"])

    def test_separates_repeat_or_row_instability_from_cross_batch_agreement(self):
        a, b = self.timing(1, ["drift", "later"]), self.timing(8, ["drift"])
        data = compare_audited([a, b])["samples"][0]
        self.assertEqual(data["state"], "multiple_ar_outputs")
        first = data["observations"][0]
        self.assertEqual(first["output_row_counts"], {"drift": 1, "later": 1})
        self.assertEqual((first["distinct_ar_batch_outputs"], first["pairs_with_nonuniform_ar_rows"]), (2, 0))
        mutated = deepcopy(b)
        mutated["pairs"][0]["arms"]["ar"]["requests"][2]["output_sha256"] = "later"
        second = compare_audited([a, mutated])["samples"][0]["observations"][1]
        self.assertEqual(second["output_row_counts"], {"drift": 7, "later": 1})
        self.assertEqual((second["distinct_ar_batch_outputs"], second["pairs_with_nonuniform_ar_rows"]), (1, 1))

    def test_rejects_different_device_runtime_reference_or_kv_layout(self):
        a, b = self.timing(1, ["drift"]), self.timing(8, ["drift"])
        for key, value in (("gpu_uuid", "other"), ("host", "other"), ("reference_sha256", "other"),
                           ("arena", {"layout": "rectangular"})):
            other = deepcopy(b)
            other["setup"][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "same historical"):
                compare_audited([a, other])
        with self.assertRaisesRegex(ValueError, "distinct batch"):
            compare_audited([a, a])

    def test_rejects_contradictory_witnesses_across_archives(self):
        a, b = self.timing(1, ["drift"]), self.timing(8, ["drift"])
        b["pairs"][0]["drift_evidence"]["hf"]["ar"][-1] = None
        with self.assertRaisesRegex(ValueError, "conflicting HF evidence"):
            compare_audited([a, b])
