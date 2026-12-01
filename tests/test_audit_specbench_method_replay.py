from unittest import TestCase

from bench.common import digest
from scripts.audit_specbench_method_replay import audit_receipt


class MethodReplayReceiptTests(TestCase):
    def fixture(self):
        self.source = dict(setup=dict(batch=2))
        self.identity = dict(source_sha="1" * 64, reference_sha="2" * 64, driver_sha="3" * 64)
        self.witnesses = {"a": dict(index=1, actual=2, expected=1, sample_draw=dict(temperature=1., uniform=.25))}
        self.pair = dict(order=["ar", "loopfill"], arms={}, output_token_ids={})
        self.replay = dict(kind="specbench_method_sampling_replay", schema_version=1, diagnostic_only=True,
                           status="ok", shared_report_sha256=self.identity["source_sha"],
                           independent_reference_sha256=self.identity["reference_sha"],
                           driver_sha256=self.identity["driver_sha"], setup=dict(batch=2), completion_prefix={},
                           traces={"a": dict(witness=dict(self.witnesses["a"]))})
        for arm, order, emitted in (("ar", ["b", "a", "c"], 1), ("loopfill", ["a", "b", "c"], 2)):
            self.pair["arms"][arm] = dict(turns=dict.fromkeys(order))
            self.pair["output_token_ids"][arm] = {"a": [0, emitted]}
            stop = order.index("a") + 1
            self.replay["completion_prefix"][arm] = dict(
                verified_turns=stop, last_completed="a", max_readout_requests=2,
                completion_order_sha256=digest(order[:stop]),
            )
            self.replay["traces"]["a"][arm] = dict(
                emitted=emitted, emitted_with_expected_draw=True, target_readouts=[
                    dict(sample=dict(temperature=1., uniform=.25, token=emitted, lower_mass=0., upper_mass=.5,
                                     target_mass=.25, total_mass=1.), readout_requests=["a", "c"],
                         logits_sha256=str(emitted) * 64, independent_sampler_token=emitted,
                         token_logits={"1": 1., "2": 2.}),
                ],
            )

    def audit(self):
        return audit_receipt(self.replay, self.source, self.pair, self.witnesses, **self.identity)

    def test_distinct_readouts_do_not_prove_precision_or_algorithm_equivalence(self):
        self.fixture()
        result = self.audit()
        self.assertTrue(result["diagnostic_only"])
        self.assertFalse(result["kernel_attributed"])
        self.assertFalse(result["algorithm_equivalence_established"])
        self.assertEqual(result["results"][0]["result"], "different_recorded_logits")

    def test_readout_batch_counts_distinct_requests_not_tree_lanes(self):
        self.fixture()
        row = self.replay["traces"]["a"]["loopfill"]["target_readouts"][0]
        row["readout_requests"] = ["a", "a", "c", "c"]
        self.assertEqual(self.audit()["results"][0]["result"], "different_recorded_logits")
        for layout in (["a", "a", "b", "c"], ["b", "b", "c"], ["a", "a", "outside-cohort"]):
            with self.subTest(layout=layout):
                row["readout_requests"] = layout
                with self.assertRaisesRegex(ValueError, "target readout"):
                    self.audit()

    def test_preserves_unexplained_emission_and_flags_identical_hash_conflict(self):
        self.fixture()
        trace = self.replay["traces"]["a"]["loopfill"]
        row = trace["target_readouts"][0]
        row["logits_sha256"] = "1" * 64
        self.assertEqual(self.audit()["results"][0]["result"], "conflicting_readout_hashes")
        row["independent_sampler_token"] = 1
        trace["emitted_with_expected_draw"] = False
        self.assertEqual(self.audit()["results"][0]["result"], "emission_not_explained_by_captured_readouts")
        trace["emitted_with_expected_draw"] = True
        with self.assertRaisesRegex(ValueError, "sample flag"):
            self.audit()

    def test_rejects_forged_provenance_completion_and_draw(self):
        for fault, expected in (("driver", "pinned diagnostic"), ("order", "completion prefix"),
                                ("batch", "completion prefix"), ("peer", "target readout"),
                                ("scores", "target readout"), ("draw", "archived draw"),
                                ("witness", "changed the archived witness")):
            with self.subTest(fault=fault):
                self.fixture()
                row = self.replay["traces"]["a"]["ar"]["target_readouts"][0]
                completion = self.replay["completion_prefix"]["ar"]
                if fault == "driver":
                    self.replay["driver_sha256"] = "0" * 64
                elif fault == "order":
                    completion["completion_order_sha256"] = digest(["a", "b"])
                elif fault == "batch":
                    completion["max_readout_requests"] = 1
                elif fault == "peer":
                    row["readout_requests"][1] = "outside-cohort"
                elif fault == "scores":
                    row["token_logits"] = []
                elif fault == "draw":
                    row["sample"]["target_mass"] = .20
                else:
                    self.replay["traces"]["a"]["witness"]["index"] = 0
                with self.assertRaisesRegex(ValueError, expected):
                    self.audit()
