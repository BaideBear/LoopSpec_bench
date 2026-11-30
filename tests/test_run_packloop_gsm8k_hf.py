from copy import deepcopy
from unittest import TestCase

from bench.common import digest
from bench.recurrent.runtime import Request
from scripts.freeze_packloop_gsm8k import SET_SIZE
from scripts.run_packloop_gsm8k_hf import KIND, reference_case, verify_reference


class FakeHF:
    def generate(self, prompt, *, budget):
        return {"token_ids": [[prompt[-1]] * budget]}


class PackLoopHFReferenceTests(TestCase):
    setup = {"model": "ouro-1.4b", "dtype": "bfloat16", "sample_set": 0}

    def report(self, count=SET_SIZE):
        requests = [Request(f"gsm8k:{i}", (0, i), 3) for i in range(count)]
        cases = [reference_case(FakeHF(), request) for request in requests]
        return dict(schema_version=1, kind=KIND, status="ok", setup=self.setup,
                    execution=dict(batch=1, attention="hf_checkpoint_eager"), diagnostic_only=count < SET_SIZE,
                    cases=cases, rows_sha256=digest(cases)), requests

    def test_full_queue_proof_checks_order_input_and_tokens(self):
        report, requests = self.report()
        outputs = verify_reference(report, self.setup, requests)
        self.assertEqual(list(outputs), [request.request_id for request in requests])
        self.assertEqual(outputs[requests[-1].request_id], (SET_SIZE - 1,) * 3)
        mutations = (
            {"samples": ["gsm8k:1"]},
            {"input_sha256": "different"},
            {"output_ids": [0, 0, 1]},
        )
        for mutation in mutations:
            changed = deepcopy(report)
            changed["cases"][0].update(mutation)
            changed["rows_sha256"] = digest(changed["cases"])
            with self.subTest(mutation=mutation), self.assertRaisesRegex(ValueError, "HF reference differs"):
                verify_reference(changed, self.setup, requests)

    def test_short_smoke_and_nonterminal_proof_cannot_qualify(self):
        report, requests = self.report(2)
        with self.assertRaisesRegex(ValueError, "complete independent"):
            verify_reference(report, self.setup, requests)
        self.assertEqual(len(verify_reference(report, self.setup, requests, allow_diagnostic=True)), 2)
        with self.assertRaisesRegex(ValueError, "complete independent"):
            verify_reference(dict(report, status="running"), self.setup, requests, allow_diagnostic=True)
