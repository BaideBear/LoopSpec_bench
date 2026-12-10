from copy import deepcopy
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from bench.common import digest
from bench.latency import latency_fields
from bench.recurrent.runtime import Request
from scripts.audit_shared_a800 import A800
from scripts.audit_specbench_single_pass import OPTIONS, audit
from scripts.run_specbench_hf import PAPER_THROUGHPUT, stop_reason
from scripts.run_specbench_shared import AR_LAYOUT_FIELDS, PREFILL_TOKENS, SINGLE_PASS_KIND, compare_shared, specbench_arena


class SpecBenchSinglePassAuditTests(TestCase):
    uuid = "GPU-f7fcacba-741b-a1ea-b370-4780cd948f6d"
    root = Request("specbench:0/0", (7, 8), 4, frozenset((9,)))
    child_id = "specbench:0/1"

    def fixture(self, *, mismatch=False):
        def followup(request, output):
            if request.request_id == self.root.request_id:
                return Request(self.child_id, (*request.prompt, *output.tokens, 10), 4, request.eos_ids)
            return None

        turns = SimpleNamespace(next_turn={self.root.request_id: (None, self.child_id)}, followup=followup)
        inputs = dict(profile=PAPER_THROUGHPUT, model="ouro-1.4b", dtype="bfloat16", context=4096, max_new_tokens=4,
                      target_depth=4, cohort_sha256="frozen")
        setup = dict(inputs, batch=1, repeats=1, gpu=A800, gpu_uuid=self.uuid[4:], deterministic=True, history="online",
                     prefill_chunk_tokens=PREFILL_TOKENS, loopfill=OPTIONS, prefix_cache=False, cuda_graph=False,
                     admission="closed_loop_followups_first")
        arms, sequences = {}, {}
        for method, walltime in (("ar", 4.), ("loopfill", 2.)):
            tokens = [3, 9] if method == "ar" or not mismatch else [4, 9]
            child = followup(self.root, SimpleNamespace(tokens=tokens))
            rows, sequences[method] = {}, {}
            for request, output in ((self.root, tokens), (child, [9])):
                steps = 4 * (len(output) - 1)
                rows[request.request_id] = dict(prompt_sha256=digest(request.prompt), prompt_tokens=len(request.prompt),
                                                output_sha256=digest(output), output_tokens=len(output),
                                                stop=stop_reason(request, output), loop_rows=steps, loop_steps=steps,
                                                **latency_fields(1., .25, len(output), "continuous_shared_engine"))
                sequences[method][request.request_id] = output
            history = None if method == "ar" else dict(sequences=2, sha256=digest([digest(tokens), digest([9])]))
            arms[method] = dict(dict.fromkeys(AR_LAYOUT_FIELDS, 1), seconds=walltime, tokens=3,
                                output_tokens_per_second=3 / walltime, turns=rows, final_history=history)
        ratio = None if mismatch else 2.
        evidence = dict(output_token_ids=sequences) if mismatch else dict(shared_output_token_ids=sequences["ar"])
        pair = dict(repeat=0, order=["ar", "loopfill"], arms=arms, hf_differences=None, independent_hf_match=None,
                    shared_ar_match=not mismatch, differences=compare_shared(arms, sequences), complete_corpus=True,
                    full_concurrency_observed=True, shared_ar_throughput_ratio=ratio, **evidence)
        report = dict(kind=SINGLE_PASS_KIND, schema_version=1, setup=setup, status="mismatch" if mismatch else "ok",
                      measurement_scope="shared_sglang", independent_reference_verified=False,
                      independent_reference_sha256=None, pairs=[pair], shared_ar_throughput_ratio=ratio)
        return report, inputs, turns

    def checked(self, report, inputs, turns):
        with patch("scripts.audit_specbench_single_pass.FULL_COUNTS", (1, 2)):
            return audit(report, inputs, turns, [self.root], batch=1, gpu_uuid=self.uuid)

    def test_rebuilds_sampled_followup_and_rejects_modified_throughput(self):
        report, inputs, turns = self.fixture()
        result = self.checked(report, inputs, turns)
        self.assertEqual(result["shared_ar_throughput_ratio"], 2.)
        self.assertEqual(result["evidence"], "reconstructed_conversation_tokens")
        old = deepcopy(report)
        old["pairs"][0].pop("shared_output_token_ids")
        self.assertEqual(self.checked(old, inputs, turns)["evidence"], "paired_turn_fingerprints")
        bad = deepcopy(report)
        bad["pairs"][0]["arms"]["loopfill"]["output_tokens_per_second"] = 0
        with self.assertRaisesRegex(ValueError, "throughput"):
            self.checked(bad, inputs, turns)

    def test_mismatch_classifies_followup_input_changes_without_a_speedup(self):
        report, inputs, turns = self.fixture(mismatch=True)
        result = self.checked(report, inputs, turns)
        self.assertIsNone(result["shared_ar_throughput_ratio"])
        self.assertEqual([row["request_id"] for row in result["witnesses"]], [self.root.request_id])
        self.assertEqual([row["request_id"] for row in result["changed_inputs"]], [self.child_id])

    def test_only_keeps_explicit_cuda_memory_evidence(self):
        report, inputs, turns = self.fixture()
        report.update(status="failed", shared_ar_throughput_ratio=None, pairs=[], failure={
            "kind": "cuda_oom", "signal": "torch.OutOfMemoryError: CUDA out of memory.", "stage": "setup",
        })
        self.assertEqual(self.checked(report, inputs, turns)["failure"]["kind"], "cuda_oom")
        report["failure"]["signal"] = "Killed"
        with self.assertRaisesRegex(ValueError, "explicit memory evidence"):
            self.checked(report, inputs, turns)

    def test_audits_shared_kv_cap_without_treating_runtime_exhaustion_as_oom(self):
        report, inputs, turns = self.fixture()
        arena = specbench_arena(8, inputs["context"], 16, 18000)
        report["setup"].update(batch=8, **arena)
        report.update(status="failed", shared_ar_throughput_ratio=None, pairs=[], failure=dict(
            kind="kv_capacity_rejected", signal="ValueError: Ouro KV arena exhausted: need 1 slots, have 0",
            stage="timing",
        ))
        proof = audit(report, inputs, turns, [self.root], batch=8, gpu_uuid=self.uuid)
        self.assertEqual(proof["arena"], arena)
        self.assertEqual(proof["failure"]["kind"], "kv_capacity_rejected")
        self.assertIsNone(proof["shared_ar_throughput_ratio"])
        report["setup"]["mapping_rows"] -= 1
        with self.assertRaisesRegex(ValueError, "KV geometry"):
            audit(report, inputs, turns, [self.root], batch=8, gpu_uuid=self.uuid)
