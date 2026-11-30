from copy import deepcopy
from types import SimpleNamespace
from unittest import TestCase

from bench.common import digest
from bench.recurrent.matrix import OURO_DEPTH
from bench.recurrent.policies import GreedyPipeline
from bench.recurrent.runtime import Prefill, Request, Runtime
from scripts.freeze_packloop_gsm8k import OUTPUT_TOKENS
from scripts.preflight_packloop_gsm8k import KIND, QueueAudit, preflight, verify_preflight
from tests.test_recurrent_runtime import OracleExecutor


class PackLoopContinuousPreflightTests(TestCase):
    def setUp(self):
        self.requests = [Request(str(i), (i + 1,), budget)
                         for i, budget in enumerate((2, 4, 3, 4, 2))]
        self.expected = {
            r.request_id: Runtime(OracleExecutor(), 1, 1).run(
                [r], lambda req: GreedyPipeline(req, 2),
            ).requests[r.request_id].tokens for r in self.requests
        }

    def test_fifo_refill_and_real_mixed_decode(self):
        result = preflight(OracleExecutor(), self.requests, self.expected, 2, depth=2)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["hf_exact_requests"], len(self.requests))
        self.assertEqual(result["queue"]["prefill_admissions"][:2], [
            {"request_ids": ("0", "1"), "already_live": 0},
            {"request_ids": ("2",), "already_live": 1},
        ])
        self.assertGreater(result["queue"]["backlogged_decode_forwards_by_requests"][2], 0)
        self.assertEqual(result["queue"]["max_decode_requests"], 2)

    def test_reference_mismatch_is_not_a_pass(self):
        expected = dict(self.expected)
        first, *tail = expected["1"]
        expected["1"] = (first + 1, *tail)
        result = preflight(OracleExecutor(), self.requests, expected, 2, depth=2)
        self.assertEqual(result["status"], "mismatch")
        self.assertEqual(result["hf_exact_requests"], len(self.requests) - 1)
        self.assertEqual(result["requests"][1]["first_hf_difference"],
                         {"index": 0, "actual": first, "expected": first + 1})

    def test_rejects_capacity_claim_without_real_full_batch(self):
        audit = QueueAudit(OracleExecutor(), self.requests, 2)
        with self.assertRaisesRegex(ValueError, "available slot"):
            audit.prefill((Prefill(self.requests[0], 2, ()),))
        audit.admitted = len(self.requests)
        audit.decoded.update(r.request_id for r in self.requests)
        audit.forwards[1] = 5
        with self.assertRaisesRegex(ValueError, "claimed concurrency"):
            audit.finish(SimpleNamespace(requests=self.expected, max_forward_requests=1,
                                         forwards=5, mixed_forwards=0))

    def test_no_queue_room_or_incomplete_reference_rejected(self):
        with self.assertRaisesRegex(ValueError, "complete HF"):
            preflight(OracleExecutor(), self.requests, {}, 2, depth=2)
        with self.assertRaisesRegex(ValueError, "resident FIFO"):
            preflight(OracleExecutor(), self.requests, self.expected, len(self.requests) + 1, depth=2)


class PackLoopArchivedPreflightTests(TestCase):
    setup = dict(model="ouro-1.4b", model_manifest_sha256="model", context=256)
    requests = [Request(str(i), (i,), OUTPUT_TOKENS) for i in range(3)]
    expected = {r.request_id: (int(r.request_id),) * OUTPUT_TOKENS for r in requests}

    def report(self, mismatch):
        grouped = OURO_DEPTH * (OUTPUT_TOKENS - 1)
        rows = [dict(request_id=r.request_id, input_sha256=digest(r.prompt), output_tokens=OUTPUT_TOKENS,
                     hf_output_sha256=digest(self.expected[r.request_id]),
                     output_sha256=digest(self.expected[r.request_id]), first_hf_difference=None)
                for r in self.requests]
        if mismatch:
            rows[1].update(output_sha256=digest((2,) * OUTPUT_TOKENS),
                           first_hf_difference={"index": 0, "actual": 2, "expected": 1})
        return dict(
            schema_version=1, kind=KIND, diagnostic_only=True, setup=self.setup, full_reference=False,
            concurrency=2, reference_sha256="reference", request_count=3, requests=rows,
            status="mismatch" if mismatch else "ok", hf_exact_requests=2 if mismatch else 3,
            loopspec_commit="upstream", arena=dict(mapping_rows=64, logical_kv_slots=2 * (256 + OUTPUT_TOKENS)),
            identity=dict(model=self.setup["model"], model_manifest_sha256="model", dtype="torch.bfloat16",
                          attention_backend="triton", page_size=1, deterministic=True,
                          loopspec_commit="upstream", native_packloop_sha256="kernel"),
            queue=dict(prefill_admissions=[dict(request_ids=["0", "1"], already_live=0),
                                           dict(request_ids=["2"], already_live=0)],
                       max_decode_requests=2, decode_forwards_by_requests={"1": grouped, "2": grouped},
                       backlogged_decode_forwards_by_requests={"2": grouped}),
        )

    def verify(self, report):
        return verify_preflight(report, self.setup, self.requests, self.expected, 2, "reference")

    def test_validated_negative_verdict_is_not_a_pass(self):
        self.assertTrue(self.verify(self.report(False)))
        self.assertFalse(self.verify(self.report(True)))
        with self.assertRaisesRegex(ValueError, "verdict"):
            self.verify(dict(self.report(True), status="ok"))

    def test_does_not_accept_imported_reference_fabricated_token_or_wrong_queue_geometry(self):
        report = self.report(True)
        for field, replacement, message in (
            ("reference_sha256", "other", "identity"),
            ("arena", {"mapping_rows": 64, "logical_kv_slots": 1}, "arena"),
            ("request_count", 2, "identity"),
        ):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, message):
                self.verify(dict(report, **{field: replacement}))
        changed = deepcopy(report)
        changed["requests"][1]["first_hf_difference"]["expected"] = 3
        with self.assertRaisesRegex(ValueError, "first token difference"):
            self.verify(changed)
        changed = deepcopy(report)
        changed["queue"]["backlogged_decode_forwards_by_requests"]["2"] -= 1
        with self.assertRaisesRegex(ValueError, "forward counts"):
            self.verify(changed)
