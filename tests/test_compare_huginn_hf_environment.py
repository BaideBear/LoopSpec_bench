from copy import deepcopy
from unittest import TestCase

from bench.common import digest
from scripts.compare_huginn_hf_environment import compare


class HuginnEnvironmentTests(TestCase):
    def setUp(self):
        self.records = {
            "gsm8k:0": ((10,), (30, 40, 50)),
            "gsm8k:1": ((11,), (31, 41, 51)),
        }
        self.setup = dict(model="huginn-3.5b", dtype="bfloat16", seed=0, initial_state="position-bank",
                          tokens=3, host="a800", gpu_uuid="uuid", model_manifest_sha256="checkpoint",
                          target_depth=32, context=2048, runtime={"torch": "new", "transformers": "new"})
        identity = dict(self.setup)
        identity.pop("runtime")
        identity.update(total_depth=identity.pop("target_depth"), max_context_tokens=identity.pop("context"),
                        input_sha256=digest({k: v[0] for k, v in self.records.items()}),
                        frozen_sha256=digest({k: v[1] for k, v in self.records.items()}))
        self.original = dict(kind="huginn-historical-hf-environment-control-v1", status="ok",
                             diagnostic_only=True, setup=identity, runtime={"torch": "old", "transformers": "old"},
                             records={k: dict(input_sha256=digest(p), tokens=list(t)) for k, (p, t) in self.records.items()})
        self.current = deepcopy(self.original)
        self.current["runtime"] = self.setup["runtime"]
        self.current["records"]["gsm8k:0"]["tokens"] = [30, 42, 53]
        self.current["records"]["gsm8k:1"]["tokens"] = [32, 43, 51]
        first = dict(comparison="shared_ar_vs_hf", case_index=0, request_row=0, witness_id="first",
                     samples=["gsm8k:0", "gsm8k:1"], pairs=[{}], difference=dict(index=1, actual=42, expected=40),
                     ar_output_sha256=[digest((30, 42, 53)), digest((31, 43, 51))])
        second = dict(first, request_row=1, witness_id="second", difference=dict(index=1, actual=43, expected=41))
        self.checked = dict(cell=dict(batch=2), timing_status="running", observed_pairs=1, expected_pairs=2,
                            execution_source_sha256="source",
                            attribution_worklist=dict(pending=[first, second, dict(first, comparison="method_vs_shared_ar")]))

    def run_compare(self):
        return compare(self.checked, self.setup, self.records, self.original, self.current)

    def test_preserves_request_row_and_refuses_comparison_after_earlier_divergence(self):
        result = self.run_compare()
        first, second = result["rows"]
        self.assertEqual((first["request_row"], first["outcome"], first["current_hf_token_at_same_prefix"]),
                         (0, "current_hf_matches_shared_token", 42))
        self.assertTrue(first["full_current_hf_matches_row"])
        self.assertEqual((second["request_row"], second["outcome"], second["current_hf_token_at_same_prefix"]),
                         (1, "current_hf_already_diverged", None))
        self.assertEqual(second["current_hf_vs_frozen"], dict(index=0, actual=32, expected=31))
        self.assertFalse(result["causally_attributed"])
        self.assertEqual(result["hf_control_scope"], "single_request_outputs")

    def test_single_request_control_is_not_a_full_batch_reference(self):
        first = self.checked["attribution_worklist"]["pending"][0]
        self.checked["attribution_worklist"]["pending"] = [
            dict(first, samples=["gsm8k:0"] * 2, request_row=r, witness_id=f"row{r}") for r in range(2)
        ]
        result = self.run_compare()
        self.assertEqual(result["witness_counts"], {"current_hf_matches_shared_token": 2})
        self.assertEqual([row["request_row"] for row in result["rows"]], [0, 1])
        self.assertEqual(result["observed_pairs"], 1)
        self.assertFalse(result["causally_attributed"])

    def test_rejects_wrong_gpu_and_perturbed_frozen_hf(self):
        self.current["setup"]["gpu_uuid"] = "different"
        with self.assertRaisesRegex(ValueError, "physical GPU"):
            self.run_compare()
        self.current["setup"]["gpu_uuid"] = self.setup["gpu_uuid"]
        self.original["records"]["gsm8k:0"]["tokens"][-1] += 1
        with self.assertRaisesRegex(ValueError, "frozen HF reproduction"):
            self.run_compare()
