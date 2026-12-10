from copy import deepcopy
from unittest import TestCase

from bench.common import digest
from bench.recurrent.sampling import FIXED_CDF_PROTOCOL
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

    def test_single_pass_replay_receipt_does_not_require_an_hf_digest(self):
        self.fixture()
        self.identity["reference_sha"] = self.replay["independent_reference_sha256"] = None
        self.assertIsNone(self.audit()["independent_reference_sha256"])
        self.replay["independent_reference_sha256"] = "2" * 64
        with self.assertRaisesRegex(ValueError, "pinned diagnostic receipt"):
            self.audit()

    def test_fixed_cdf_requires_exact_integer_mass_and_archived_protocol(self):
        self.fixture()
        for packet in (self.source, self.replay):
            packet["setup"]["sampling_protocol"] = FIXED_CDF_PROTOCOL
        draw = self.witnesses["a"]["sample_draw"]
        draw["protocol"] = FIXED_CDF_PROTOCOL
        for arm in self.pair["order"]:
            sample = self.replay["traces"]["a"][arm]["target_readouts"][0]["sample"]
            sample.update(total_mass=10, target_mass=2, lower_mass=0, upper_mass=5)
        self.assertEqual(self.audit()["results"][0]["result"], "different_recorded_logits")
        for wrong in (2., 3):
            with self.subTest(wrong=wrong):
                sample["target_mass"] = wrong
                with self.assertRaisesRegex(ValueError, "archived draw"):
                    self.audit()
        sample["target_mass"] = 2
        self.source["setup"].pop("sampling_protocol")
        self.replay["setup"].pop("sampling_protocol")
        with self.assertRaisesRegex(ValueError, "changed the archived witness"):
            self.audit()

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

    def commit_fixture(self):
        self.fixture()
        self.replay["schema_version"] = 2
        self.source["setup"]["target_depth"] = self.replay["setup"]["target_depth"] = 4
        self.witnesses["a"]["prefix_tokens"] = self.replay["traces"]["a"]["witness"]["prefix_tokens"] = 2
        for arm in self.pair["order"]:
            trace = self.replay["traces"]["a"][arm]
            lane = dict(node=7, loop=3, logical_path_sha256=digest([0, 1]), physical_path_sha256=digest([13, 14]))
            trace["target_readouts"][0]["lane"] = lane
            trace["committed_readout"] = dict(
                lane, readout_index=0, logical_path=[0, 1], physical_path=[13, 14],
            )
        return self.replay["traces"]["a"]["loopfill"]

    def test_only_committed_readout_can_explain_emitted_token(self):
        trace = self.commit_fixture()
        branch = deepcopy(trace["target_readouts"][0])
        branch["lane"]["node"] = 8
        branch["logits_sha256"] = "8" * 64
        trace["target_readouts"].append(branch)
        result = self.audit()
        self.assertTrue(result["committed_readouts_audited"])
        self.assertFalse(result["kernel_attributed"])
        self.assertEqual(result["results"][0]["matching_readout_hashes"]["loopfill"], ["2" * 64])
        trace["target_readouts"][0]["independent_sampler_token"] = 1
        trace["emitted_with_expected_draw"] = False
        self.assertEqual(self.audit()["results"][0]["result"], "emission_not_explained_by_captured_readouts")

    def test_rejects_mismatched_node_and_kv_receipt(self):
        for key, wrong in (("readout_index", 1), ("loop", 2), ("physical_path", [13, 13]), ("node", 8)):
            with self.subTest(key=key):
                trace = self.commit_fixture()
                trace["committed_readout"][key] = wrong
                with self.assertRaisesRegex(ValueError, "(commit|Committed)"):
                    self.audit()

    def tensor_fixture(self):
        self.commit_fixture()
        self.replay["schema_version"] = 3
        rows = [self.replay["traces"]["a"][arm]["target_readouts"][0] for arm in self.pair["order"]]
        for row, width in zip(rows, (2, 6), strict=True):
            row["lane"]["boundary"] = dict(recurrent_rows=width, hidden_in="1" * 64, hidden_out="2" * 64,
                                           kv=[dict(layer=0, history=["3" * 64, "4" * 64],
                                                    current=["5" * 64, "6" * 64])])
        return rows[1]["lane"]["boundary"]

    def test_localizes_committed_tensor_differences_without_attributing_a_kernel(self):
        boundary = self.tensor_fixture()
        first = "same_recorded_hidden_different_readout_logits"
        for mutate, expected in (
            (lambda: None, first),
            (lambda: boundary["kv"][0]["current"].__setitem__(0, "7" * 64),
             "final_recurrent_output_or_current_kv_differs"),
            (lambda: boundary["kv"][0]["history"].__setitem__(1, "8" * 64),
             "final_recurrent_input_or_visible_history_differs"),
        ):
            mutate()
            report = self.audit()
            row = report["results"][0]["tensor_comparison"]
            self.assertEqual(row["first_observed_boundary"], expected)
            self.assertEqual(row["recurrent_rows"], {"ar": 2, "loopfill": 6})
            self.assertFalse(report["algorithm_equivalence_established"])
            self.assertFalse(report["kernel_attributed"])

    def test_rejects_invalid_or_unmatched_tensor_receipts(self):
        for failure in ("layers", "hash", "row_count", "missing"):
            with self.subTest(failure=failure):
                boundary = self.tensor_fixture()
                if failure == "layers":
                    boundary["kv"][0]["layer"] = 1
                elif failure == "hash":
                    boundary["kv"][0]["history"][0] = "invalid"
                elif failure == "row_count":
                    boundary["recurrent_rows"] = 1
                else:
                    self.replay["traces"]["a"]["loopfill"]["target_readouts"][0]["lane"].pop("boundary")
                with self.assertRaisesRegex(ValueError, "(recurrent|Recurrent)"):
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

    def test_identical_logits_and_single_row_choice_isolate_a_batched_sampler_difference(self):
        trace = self.commit_fixture()
        row = trace["target_readouts"][0]
        row.update(logits_sha256="1" * 64, independent_sampler_token=1)
        row["readout_requests"] = ["a", "a", "c"]
        row["sample"].update(total_mass=2., target_mass=.5, lower_mass=.4, upper_mass=.7)
        trace["emitted_with_expected_draw"] = False
        report = self.audit()
        finding = report["results"][0]
        self.assertEqual(finding["result"], "same_logits_different_sampler_cdf")
        self.assertEqual(finding["sampler_comparison"]["single_row_token"], 1)
        self.assertEqual(finding["sampler_comparison"]["sampler_rows"], {"ar": 2, "loopfill": 3})
        self.assertFalse(report["algorithm_equivalence_established"])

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
