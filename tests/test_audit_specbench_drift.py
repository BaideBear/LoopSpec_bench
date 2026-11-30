from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from bench.common import digest
from bench.recurrent.runtime import Readout, Request, Runtime
from bench.recurrent.sampling import PositionSampling
from scripts.audit_specbench_drift import audit, audit_pair
from scripts.replay_specbench_hf_sampling import replay_cases
from scripts.replay_specbench_shared_sampling import select_examples
from scripts.run_specbench_hf import PAPER_THROUGHPUT
from scripts.run_specbench_shared import DRIFT_KIND, measure_arm, run_pair
from test_run_specbench_shared import ChunkOracle, Turns


class ReplayOracle(ChunkOracle):
    supports_position_sampling = True

    def __init__(self, bias):
        self.bias = bias
        super().__init__()

    def predict_token(self, prefix, kind):
        token = (sum(prefix) + len(prefix) + self.bias) % 256
        return Readout(token, ((token, 0.9),) if kind == "draft" else ())


class SpecBenchDriftAuditTests(TestCase):
    def setUp(self):
        self.requests = [Request("specbench:1/0", (2, 3), 5, sampling=PositionSampling(1, 42, "specbench:1/0")),
                         Request("specbench:2/0", (20, 11), 8, sampling=PositionSampling(1, 42, "specbench:2/0"))]
        self.turns = Turns()
        self.common = dict(depth=4, loopfill=dict(nodes=3, indexed=True), history_mode="online",
                           synchronize=lambda: None)
        packet, outputs = measure_arm(Runtime(ReplayOracle(2), 2, 8), self.turns, self.requests, "ar", **self.common)
        self.hf = {rid: dict(row, token_ids=outputs[rid]) for rid, row in packet["turns"].items()}
        self.setup = dict(profile=PAPER_THROUGHPUT)

    def capture(self, spec_bias=0):
        runtime = Runtime(ReplayOracle(0), 2, 8)

        def measure(runtime, turns, requests, arm, **kwargs):
            if arm == "loopfill" and spec_bias:
                runtime = Runtime(ReplayOracle(spec_bias), 2, 8)
            return measure_arm(runtime, turns, requests, arm, **kwargs)

        with patch("scripts.run_specbench_shared.FULL_COUNTS", (2, 3)), \
                patch("scripts.run_specbench_shared.measure_arm", side_effect=measure):
            return run_pair(runtime, self.turns, self.requests, 0, hf_turns=self.hf, archive_outputs=True, **self.common)

    def report(self, pair, status="collected"):
        return dict(kind=DRIFT_KIND, schema_version=1, diagnostic_only=True, independent_reference_verified=False,
                    independent_reference_sha256="reference", status=status,
                    setup=dict(self.setup, batch=2, repeats=1), pairs=[pair])

    def test_detects_global_and_method_drift_without_counting_followup_as_same_prefix(self):
        pair = self.capture(spec_bias=1)
        with patch("scripts.audit_specbench_drift.FULL_COUNTS", (2, 3)):
            result = audit(self.report(pair, status="method_disagreement"), self.setup,
                           self.turns, self.requests, self.hf, "reference")
        [result] = result["pairs"]
        self.assertEqual(result["shared_turn_differences"], 3)
        self.assertEqual(result["hf_changed_inputs"], {"ar": 1, "loopfill": 1})
        self.assertEqual([(w["comparison"], w["request_id"]) for w in result["witnesses"]], [
            ("loopfill_vs_shared_ar", "specbench:1/0"), ("loopfill_vs_shared_ar", "specbench:2/0"),
            ("shared_ar_vs_hf", "specbench:1/0"), ("shared_ar_vs_hf", "specbench:2/0"),
        ])
        self.assertEqual(result["witnesses"][0]["prefix_sha256"], digest(self.requests[0].prompt))
        self.assertEqual(result["witnesses"][0]["actual"], pair["output_token_ids"]["loopfill"]["specbench:1/0"][0])
        self.assertEqual(result["witnesses"][0]["expected"], pair["output_token_ids"]["ar"]["specbench:1/0"][0])

    def test_shared_and_hf_replay_select_audited_archive_and_reject_tampered_outputs(self):
        pair = self.capture()
        raw = self.report(pair)
        reference = dict(setup=self.setup, turns=self.hf)
        expected = self.requests[0]
        with patch("scripts.audit_specbench_drift.FULL_COUNTS", (2, 3)):
            first, second = replay_cases(raw, reference, "reference", self.turns, self.requests, 0)
            self.assertEqual({first[0].request_id, second[0].request_id}, {"specbench:1/0", "specbench:2/0"})
            witness, = select_examples(raw, reference, "reference", self.turns, self.requests, [expected.request_id])
            self.assertEqual(witness[0], expected)
            self.assertEqual(witness[3], digest(expected.prompt))
            for field, replacement in (("prompt_sha256", "wrong"), ("output_sha256", "wrong"), ("stop", "eos")):
                corrupt = deepcopy(pair)
                corrupt["arms"]["loopfill"]["turns"]["specbench:1/1"][field] = replacement
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, "Archived inputs"):
                    audit_pair(corrupt, 0, self.turns, self.requests, self.hf, 2)
            corrupt = dict(pair, shared_ar_match=False)
            with self.assertRaisesRegex(ValueError, "Pair flags"):
                replay_cases(self.report(corrupt), reference, "reference", self.turns, self.requests, 0)
