from copy import deepcopy
import gzip
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from bench.common import digest
from bench.recurrent.cell_checkpoint import _payload_digest
from bench.recurrent.matrix import HUGINN_DEPTH, HUGINN_INITIAL_STATE
from scripts import audit_a800_drift_collection, replay_huginn_drift
from scripts.audit_a800_drift_collection import audit, classify_pair, verify_sealed_prefix
from scripts.audit_shared_a800 import A800
from scripts.replay_huginn_drift import plan_witness


class DriftCollectionTests(TestCase):
    prompt, target = (10, 20), (30, 40, 50)
    cases = [("gsm8k:0",)]
    records = {"gsm8k:0": (prompt, target)}
    setup = dict(mode="numeric_drift_collection", comparison="shared_ar", gpu=A800, methods=["wavefront"],
                 method_implementations={"wavefront": "wavefront"}, cases_sha256=digest(cases), case_count=1,
                 tokens=3, repeats=1, batch=1, draft=8, model="huginn-3.5b", workload="historical",
                 hf_reference_role="independent_token_reference", gpu_uuid="12345678-abcd-abcd-abcd-123456789abc",
                 code_sha256={"benchmark.py": "1" * 64, "sglang_compat.py": "2" * 64},
                 arena={"layout": "rectangular", "shared_prompt_kv": False})

    def difference(self, actual, expected):
        for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
            if a != b:
                prefix = self.prompt + actual[:i]
                self.assertEqual(prefix, self.prompt + expected[:i])
                return dict(index=i, actual=a, expected=b, prefix_tokens=len(prefix), prefix_sha256=digest(prefix))
        return None

    def pair(self, ar, spec):
        outputs = {"ar": ar, "wavefront": spec}
        hf = {name: [self.difference(tokens, self.target)] for name, tokens in outputs.items()}
        shared = self.difference(spec, ar)
        arms = dict()
        for name, tokens in outputs.items():
            diff = hf[name][0]
            request = dict(request_id="gsm8k:0/0", input_sha256=digest(self.prompt), output_sha256=digest(tokens),
                           latency_scope="shared_engine", ttft_seconds=1, tpot_seconds=1,
                           first_hf_ar_difference=None if diff is None else diff["index"])
            arms[name] = dict(requests=[request], batch_seconds=3, decode_seconds=2, peak_allocated_bytes=1024,
                              output_tokens=3, decoded_tokens=2, max_forward_requests=1, recurrent_forwards=2)
        both_hf = all(v == [None] for v in hf.values())
        return dict(method="wavefront", samples=self.cases[0], repeat=0, arms=arms, order=["ar", "wavefront"],
                    shared_ar_match=shared is None, both_arms_hf_match=both_hf,
                    strict_match=shared is None and both_hf,
                    strict_batch_speedup=None, strict_decode_speedup=None,
                    first_shared_ar_difference=[None if shared is None else shared["index"]],
                    drift_evidence=dict(hf=hf, shared=[shared]))

    def test_distinguishes_model_path_drift_from_method_vs_shared(self):
        common = (30, 41, 51)
        for ar, spec, label in (
            (self.target, self.target, "strict"),
            (common, common, "common_hf_drift"),
            (common, (30, 41, 52), "method_vs_shared_drift"),
            (common, self.target, "method_vs_shared_drift"),
        ):
            with self.subTest(label=label, spec=spec):
                self.assertEqual(classify_pair(self.pair(ar, spec), self.setup, self.records), label)

    def two_seals(self):
        second = ("gsm8k:1",)
        cases = [*self.cases, second]
        records = dict(self.records, **{second[0]: (self.prompt, self.target)})
        common = (30, 41, 51)
        first, last = self.pair(self.target, self.target), self.pair(common, common)
        last["samples"] = second
        for arm in last["arms"].values():
            arm["requests"][0]["request_id"] = f"{second[0]}/0"
        setup = dict(self.setup, cases_sha256=digest(cases), case_count=len(cases))
        final = dict(kind="shared_a800_numeric_drift_collection", schema_version=2,
                     setup=setup, status="ok", pairs=[first, last])
        early = deepcopy(dict(final, status="running", completed_cases=1, pairs=[first]))
        early["checkpoint_sha256"] = _payload_digest(early)
        return early, final, cases, records

    def test_sealed_prefix_cannot_be_rewritten_or_regressed(self):
        early, final, cases, records = self.two_seals()
        inputs = cases, records, self.setup["methods"], ["gsm8k"]
        self.assertEqual(verify_sealed_prefix(early, final, *inputs)["observed_pairs"], 1)
        self.assertEqual(verify_sealed_prefix(final, final, *inputs)["observed_pairs"], 2)
        with self.assertRaisesRegex(ValueError, "Corrupt timing checkpoint"):
            verify_sealed_prefix(dict(early, checkpoint_sha256="0" * 64), final, *inputs)
        rewritten = deepcopy(final)
        rewritten["pairs"][0]["arms"]["ar"]["batch_seconds"] += 1
        self.assertEqual(audit(rewritten, *inputs)["observed_pairs"], 2)
        with self.assertRaisesRegex(ValueError, "preserved sealed prefix"):
            verify_sealed_prefix(early, rewritten, *inputs)
        moved = dict(final, setup=dict(final["setup"], gpu_uuid="aaaaaaaa-abcd-abcd-abcd-123456789abc"))
        with self.assertRaisesRegex(ValueError, "preserved sealed prefix"):
            verify_sealed_prefix(early, moved, *inputs)
        with self.assertRaisesRegex(ValueError, "preserved sealed prefix"):
            verify_sealed_prefix(final, early, *inputs)

    def test_cli_records_exact_predecessor_hash_and_new_classifications(self):
        early, final, cases, records = self.two_seals()
        config = dict(speculative_methods=self.setup["methods"], datasets=["gsm8k"])
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            previous, current, result = [root / name for name in ("previous.json.gz", "current.json", "audit.json")]
            raw = gzip.compress(json.dumps(early).encode())
            previous.write_bytes(raw)
            current.write_text(json.dumps(final))
            args = ["audit_a800_drift_collection", "--assets", tmp, "--timing", str(current),
                    "--previous-timing", str(previous), "--output", str(result)]
            with (patch("sys.argv", args), patch("bench.common.ROOT", root),
                  patch.object(audit_a800_drift_collection, "read_json", return_value=config),
                  patch.object(audit_a800_drift_collection, "load_cell", return_value=(cases, records))):
                audit_a800_drift_collection.main()
            report = json.loads(result.read_text())
            self.assertFalse(report["certified"])
            self.assertEqual(report["sealed_prefix"], dict(
                timing_sha256=sha256(raw).hexdigest(), previous_cases=1, previous_pairs=1,
                appended_cases=1, appended_pairs=1,
                appended_classifications=dict(strict=0, common_hf_drift=1, method_vs_shared_drift=0),
            ))

    def test_checks_prefix_flags_and_actual_batch(self):
        pair = self.pair((30, 41, 51), self.target)
        bogus = deepcopy(pair)
        bogus["drift_evidence"]["shared"][0]["prefix_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "frozen causal prefix"):
            classify_pair(bogus, self.setup, self.records)
        bogus = deepcopy(pair)
        bogus["drift_evidence"]["shared"][0]["expected"] = 42
        with self.assertRaisesRegex(ValueError, "recorded AR token"):
            classify_pair(bogus, self.setup, self.records)
        bogus = deepcopy(pair)
        bogus["drift_evidence"]["shared"][0]["actual"] = 42
        with self.assertRaisesRegex(ValueError, "recorded method token"):
            classify_pair(bogus, self.setup, self.records)
        bogus = self.pair((30, 41, 51), (30, 41, 51))
        bogus["drift_evidence"]["hf"]["wavefront"][0]["actual"] = 42
        with self.assertRaisesRegex(ValueError, "Identical outputs"):
            classify_pair(bogus, self.setup, self.records)
        bogus = deepcopy(pair)
        bogus["arms"]["ar"]["max_forward_requests"] = 0
        with self.assertRaisesRegex(ValueError, "full-batch forward"):
            classify_pair(bogus, self.setup, self.records)
        bogus = dict(pair, repeat=False)
        with self.assertRaisesRegex(ValueError, "alternating"):
            classify_pair(bogus, self.setup, self.records)

    def test_rejects_shared_witness_later_than_divergent_hf_evidence(self):
        for ar, spec in (((30, 41, 51), (30, 42, 52)), ((31, 41, 51), (30, 42, 52)),
                         ((30, 41, 51), (31, 42, 52))):
            with self.subTest(ar=ar, spec=spec):
                pair = self.pair(ar, spec)
                self.assertEqual(classify_pair(pair, self.setup, self.records), "method_vs_shared_drift")
                pair["first_shared_ar_difference"] = [2]
                pair["drift_evidence"]["shared"] = [
                    dict(index=2, actual=spec[2], expected=ar[2], prefix_tokens=len(self.prompt) + 2,
                         prefix_sha256=digest(self.prompt + ar[:2]))
                ]
                with self.assertRaisesRegex(ValueError, "HF divergence positions"):
                    classify_pair(pair, self.setup, self.records)

    def test_ckpt_reports_evidence_but_never_certifies_ratios(self):
        report = dict(kind="shared_a800_numeric_drift_collection", schema_version=2, setup=self.setup,
                      pairs=[self.pair((30, 41, 51), (30, 41, 51))], completed_cases=1, status="running")
        report["checkpoint_sha256"] = _payload_digest(report)
        counted = audit(report, self.cases, self.records, ["wavefront"], ["gsm8k"])
        self.assertFalse(counted["certified"])
        self.assertEqual(counted["observed_pairs"], 1)
        self.assertEqual(counted["results"][0]["common_hf_drift"], 1)
        self.assertNotIn("speedup", counted["results"][0])
        broken = dict(report, completed_cases=0)
        broken["checkpoint_sha256"] = _payload_digest({k: v for k, v in broken.items() if k != "checkpoint_sha256"})
        with self.assertRaisesRegex(ValueError, "ordered prefix"):
            audit(broken, self.cases, self.records, ["wavefront"], ["gsm8k"])

    def test_witnesses_prioritize_shared_ar_and_deduplicate_identical_repeats(self):
        first = self.pair((30, 41, 51), (30, 41, 52))
        second = dict(first, repeat=1, order=["wavefront", "ar"])
        timing = dict(kind="shared_a800_numeric_drift_collection", schema_version=2, status="ok",
                      setup=dict(self.setup, repeats=2), pairs=[first, second])
        report = audit(timing, self.cases, self.records, ["wavefront"], ["gsm8k"])
        shared, ar_hf, spec_hf = report["first_difference_witnesses"]
        self.assertEqual(
            [(r["comparison"], r["arm"], r["index"], r["occurrences"]) for r in (shared, ar_hf, spec_hf)],
            [("shared_ar", "wavefront", 2, 2), ("hf", "ar", 1, 2), ("hf", "wavefront", 1, 2)],
        )
        self.assertEqual(shared["prefix_sha256"], digest(self.prompt + (30, 41)))
        self.assertEqual(shared["pair_methods"], ["wavefront"])
        self.assertEqual(report["results"][0]["method_vs_shared_drift"], 2)
        self.assertEqual(report["cell"]["draft"], 8)
        self.assertFalse(report["certified"])

    def test_worklist_binds_replays_to_full_output_and_deduplicates_by_scope(self):
        first = self.pair((30, 41, 51), (30, 41, 51))
        second = self.pair((30, 41, 51), (30, 41, 54))
        third = self.pair((30, 41, 52), (30, 41, 52))
        timing = dict(kind="shared_a800_numeric_drift_collection", schema_version=2, status="ok",
                      setup=dict(self.setup, repeats=3),
                      pairs=[first, dict(second, repeat=1, order=["wavefront", "ar"]), dict(third, repeat=2)])
        report = audit(timing, self.cases, self.records, ["wavefront"], ["gsm8k"])
        work = report["attribution_worklist"]
        mismatch, *ar = work["pending"]
        self.assertEqual(mismatch["comparison"], "method_vs_shared_ar")
        self.assertEqual(mismatch["method"], "wavefront")
        self.assertEqual(mismatch["method_output_sha256"], [digest((30, 41, 54))])
        self.assertEqual(mismatch["pairs"], [dict(method="wavefront", repeat=1)])
        self.assertEqual(len(ar), 2)
        self.assertEqual(ar[0]["difference"], ar[1]["difference"])
        self.assertNotEqual(ar[0]["witness_id"], ar[1]["witness_id"])
        by_output = {w["ar_output_sha256"][0]: w["pairs"] for w in ar}
        self.assertEqual(by_output[digest((30, 41, 51))], [
            dict(method="wavefront", repeat=0), dict(method="wavefront", repeat=1),
        ])
        self.assertEqual([(c["case_index"], sorted(o["pairs"] for o in c["outcomes"]))
                          for c in work["multiple_ar_outcomes"]], [(0, [1, 2])])
        other_setup = dict(timing["setup"], gpu_uuid="12345678-abcd-abcd-abcd-123456789abd")
        other_work = audit(dict(timing, setup=other_setup), self.cases, self.records,
                           ["wavefront"], ["gsm8k"])["attribution_worklist"]
        self.assertTrue({w["witness_id"] for w in work["pending"]}.isdisjoint(
            w["witness_id"] for w in other_work["pending"]
        ))

    def test_worklist_rejects_conflicting_hf_witnesses_for_one_ar_outcome(self):
        common = (30, 41, 51)
        first = self.pair(common, common)
        second = self.pair(common, common)
        for diffs in second["drift_evidence"]["hf"].values():
            diffs[0]["actual"] = 42
        timing = dict(kind="shared_a800_numeric_drift_collection", schema_version=2, status="ok",
                      setup=dict(self.setup, repeats=2),
                      pairs=[first, dict(second, repeat=1, order=["wavefront", "ar"])])
        with self.assertRaisesRegex(ValueError, "inconsistent HF witnesses across pairs"):
            audit(timing, self.cases, self.records, ["wavefront"], ["gsm8k"])

    def test_worklist_rejects_conflicting_hf_witnesses_for_one_method_output(self):
        first = self.pair(self.target, (30, 41, 52))
        second = deepcopy(first)
        second["drift_evidence"]["hf"]["wavefront"][0]["actual"] = 42
        second["drift_evidence"]["shared"][0]["actual"] = 42
        second.update(repeat=1, order=["wavefront", "ar"])
        setup = dict(self.setup, repeats=2)
        self.assertEqual(classify_pair(second, setup, self.records), "method_vs_shared_drift")
        timing = dict(kind="shared_a800_numeric_drift_collection", schema_version=2, status="ok",
                      setup=setup, pairs=[first, second])
        with self.assertRaisesRegex(ValueError, "inconsistent HF witnesses across pairs"):
            audit(timing, self.cases, self.records, ["wavefront"], ["gsm8k"])

    def test_worklist_rejects_conflicting_shared_witnesses_after_a_common_hf_drift(self):
        first = self.pair((30, 41, 51), (30, 41, 52))
        second = deepcopy(first)
        second["drift_evidence"]["shared"][0]["actual"] = 53
        second.update(repeat=1, order=["wavefront", "ar"])
        setup = dict(self.setup, repeats=2)
        self.assertEqual(classify_pair(second, setup, self.records), "method_vs_shared_drift")
        timing = dict(kind="shared_a800_numeric_drift_collection", schema_version=2, status="ok",
                      setup=setup, pairs=[first, second])
        with self.assertRaisesRegex(ValueError, "inconsistent shared-AR witnesses across pairs"):
            audit(timing, self.cases, self.records, ["wavefront"], ["gsm8k"])

    def test_native_replay_targets_only_sealed_and_consistent_shared_ar(self):
        common = (30, 41, 51)
        first = self.pair(common, common)
        timing = dict(kind="shared_a800_numeric_drift_collection", schema_version=2, status="ok",
                      setup=dict(self.setup, repeats=2, target_depth=HUGINN_DEPTH, initial_state=HUGINN_INITIAL_STATE),
                      pairs=[first, dict(first, repeat=1, order=["wavefront", "ar"])])
        config = dict(speculative_methods=["wavefront"], datasets=["gsm8k"])
        plan = plan_witness(timing, "raw", self.cases, self.records, config, 0, 0)
        self.assertEqual(plan["timing_sha256"], "raw")
        self.assertEqual(plan["difference"]["prefix_sha256"], digest((10, 20, 30)))
        self.assertEqual(plan["ar_output_sha256"], [digest(common)])
        self.assertEqual(plan["shared_ar_matching_pairs"], 2)
        self.assertEqual(plan, plan_witness(timing, "raw", self.cases, self.records, config,
                                            witness_id=plan["witness_id"]))
        self.assertNotIn("speedup", plan)
        with self.assertRaisesRegex(ValueError, "already sealed"):
            plan_witness(timing, "raw", self.cases, self.records, config, 1, 0)
        other = self.pair((30, 41, 52), (30, 41, 52))
        timing["pairs"][1] = dict(other, repeat=1, order=["wavefront", "ar"])
        with self.assertRaisesRegex(ValueError, "multiple outcomes"):
            plan_witness(timing, "raw", self.cases, self.records, config, 0, 0)
        selected = plan_witness(timing, "raw", self.cases, self.records, config, witness_id=plan["witness_id"])
        self.assertEqual(selected["ar_output_sha256"], [digest(common)])
        self.assertEqual(selected["archived_pairs"], 1)

    def test_native_ar_replay_refuses_a_method_witness(self):
        timing = dict(kind="shared_a800_numeric_drift_collection", schema_version=2, status="ok",
                      setup=dict(self.setup, target_depth=HUGINN_DEPTH, initial_state=HUGINN_INITIAL_STATE),
                      pairs=[self.pair(self.target, (30, 41, 52))])
        config = dict(speculative_methods=["wavefront"], datasets=["gsm8k"])
        work = audit(timing, self.cases, self.records, ["wavefront"], ["gsm8k"])["attribution_worklist"]
        witness = work["pending"][0]
        self.assertEqual(witness["comparison"], "method_vs_shared_ar")
        with self.assertRaisesRegex(ValueError, "Choose a shared-AR versus HF witness"):
            plan_witness(timing, "raw", self.cases, self.records, config, witness_id=witness["witness_id"])

    def test_batch_plans_keep_both_replica_witnesses_and_audit_the_snapshot_once(self):
        common = (30, 41, 51)
        case = ("gsm8k:0",) * 2
        pair = self.pair(common, common)
        pair.update(samples=case, first_shared_ar_difference=[None, None])
        pair["drift_evidence"]["shared"] *= 2
        for name, arm in pair["arms"].items():
            arm["requests"].append(dict(arm["requests"][0], request_id="gsm8k:0/1"))
            arm.update(output_tokens=6, decoded_tokens=4, max_forward_requests=2, mixed_forwards=2)
            pair["drift_evidence"]["hf"][name] *= 2
        cases = [case]
        config = dict(speculative_methods=["wavefront"], datasets=["gsm8k"])
        timing = dict(kind="shared_a800_numeric_drift_collection", schema_version=2, status="ok", pairs=[pair],
                      setup=dict(self.setup, target_depth=HUGINN_DEPTH, initial_state=HUGINN_INITIAL_STATE,
                                 batch=2, cases_sha256=digest(cases)))
        work = audit(timing, cases, self.records, ["wavefront"], ["gsm8k"])["attribution_worklist"]
        witnesses = [row["witness_id"] for row in work["pending"]]
        self.assertEqual(len(set(witnesses)), 2)
        with TemporaryDirectory() as tmp:
            timing_path = Path(tmp) / "timing.json"
            timing_path.write_text(json.dumps(timing))
            output = Path(tmp) / "plans"
            command = ["replay_huginn_drift", "--assets", tmp, "--timing", str(timing_path), "--verify-runtime",
                       "--plan-dir", str(output)]
            for witness in reversed(witnesses):
                command.extend(("--witness-id", witness))
            with (patch("sys.argv", command),
                  patch("bench.common.ROOT", Path(tmp).resolve()),
                  patch.object(replay_huginn_drift, "read_json", return_value=config),
                  patch.object(replay_huginn_drift, "load_cell", return_value=(cases, self.records)),
                  patch.object(replay_huginn_drift, "audit", wraps=audit) as audit_once,
                  patch.object(replay_huginn_drift, "validate_replay_inputs") as verify_once):
                replay_huginn_drift.main()
            audit_once.assert_called_once()
            verify_once.assert_called_once()
            plans = [json.loads((output / f"{witness}.json").read_text()) for witness in witnesses]
            self.assertEqual({row["request_row"] for row in plans}, {0, 1})
            for plan in plans:
                self.assertEqual(plan["ar_output_sha256"], [digest(common)] * 2)
                self.assertEqual(plan["samples"], list(case))
                self.assertEqual(plan["archived_pairs"], 1)
