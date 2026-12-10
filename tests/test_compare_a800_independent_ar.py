from unittest import TestCase

from scripts.compare_a800_independent_ar import compare


class IndependentARBatchComparisonTests(TestCase):
    samples = ("gsm8k:0", "gsm8k:1", "math500:0", "math500:1")

    def preflight(self, batch, differences, *, change_source=False):
        rows = {
            key: dict(output_tokens=128, input_sha256=f"in:{key}", output_sha256=f"out:{key}:{differences.get(key)}",
                      first_hf_ar_difference=differences.get(key))
            for key in self.samples
        }
        cases = [
            dict(samples=samples, arms={"ar": dict(full_batch=True, max_forward_requests=batch,
                                                   requests=[rows[key] for key in samples])})
            for start in range(0, len(self.samples), batch)
            for samples in [self.samples[start:start + batch]]
        ]
        return dict(setup=dict(model="ouro-1.4b", host="gpu-node", gpu_uuid=str(batch), arena={"batch": batch},
                               tokens=128, batch=batch, reference_sha256="ref",
                               code_sha256={"benchmark.py": "a" * 64,
                                            "sglang_compat.py": ("c" if change_source else "b") * 64}), cases=cases)

    def test_realigns_identical_sample_references_regardless_of_batch_partition(self):
        stable = dict(index=2, actual=17, expected=19)
        a = self.preflight(1, {"gsm8k:0": stable, "math500:0": dict(stable, index=0)})
        b = self.preflight(2, {"gsm8k:0": stable, "gsm8k:1": dict(stable, index=5)}, change_source=True)
        result = compare(a, b)
        self.assertEqual(result["counts"], dict(both_exact=1, both_differ=1, left_only_differs=1,
                                                right_only_differs=1, same_output=2, same_first_difference=1))
        self.assertEqual(result["changed_source_files"], ["sglang_compat.py"])
        self.assertFalse(result["same_execution_source"])
        matches = result["differences"]
        self.assertEqual([row["sample"] for row in matches], ["gsm8k:0", "math500:0", "gsm8k:1"])
        self.assertEqual(matches[0]["right"]["group"], self.samples[:2])

    def test_requires_matching_baseline_protocol_inputs_and_full_batch_evidence(self):
        a = self.preflight(1, {})
        for mutation, message in (("reference", "same independent AR protocol"),
                                  ("prompt", "Input differs"), ("split", "full external batch"),
                                  ("short", "token budget")):
            b = self.preflight(2, {})
            arm = b["cases"][0]["arms"]["ar"]
            if mutation == "reference":
                b["setup"]["reference_sha256"] = "other"
            elif mutation == "prompt":
                arm["requests"][0]["input_sha256"] = "other"
            elif mutation == "split":
                arm["max_forward_requests"] = 1
            else:
                arm["requests"][0]["output_tokens"] = 64
            with self.subTest(mutation=mutation), self.assertRaisesRegex(ValueError, message):
                compare(a, b)
