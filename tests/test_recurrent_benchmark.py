import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from bench.common import digest, read_json
from bench.recurrent.benchmark import LoopFillHistory, fixed_batches, frozen_outputs, load_reference, run_pair
from bench.recurrent.matrix import CONFIG, independent_batches, planned_cells, sha256_file, verify_expanded_inputs
from bench.recurrent.runtime import Readout, Request, Runtime
from test_recurrent_runtime import OracleExecutor


class SharedBenchmarkTests(TestCase):
    def test_reference_requires_input_hash_and_checkpoint_manifest(self):
        record = dict(model="ouro-1.4b", model_manifest_sha256="manifest", method="reference",
                      mode="greedy", reference_only=True, batch_size=1, sample_id="gsm8k:0",
                      input_ids=[3, 2], input_sha256=digest([3, 2]), token_ids=[[2, 3, 4, 5]])
        with TemporaryDirectory() as temp:
            path = Path(temp) / "refs.jsonl"
            path.write_text(json.dumps(record) + "\n")
            self.assertEqual(load_reference(path, "ouro-1.4b", "manifest", 3),
                             {"gsm8k:0": ((3, 2), (2, 3, 4))})
            with self.assertRaisesRegex(ValueError, "metadata differs"):
                load_reference(path, "ouro-1.4b", "different", 3)
            for constraints in ({"job_id": "other-job"}, {"initial_state": "wrong-bank"}):
                with self.assertRaisesRegex(ValueError, "metadata differs"):
                    load_reference(path, "ouro-1.4b", "manifest", 3, **constraints)
            with self.assertRaisesRegex(ValueError, "input or output is invalid"):
                load_reference(path, "ouro-1.4b", "manifest", 5)
            path.write_text(json.dumps({**record, "input_ids": [2, 3]}) + "\n")
            with self.assertRaisesRegex(ValueError, "input or output is invalid"):
                load_reference(path, "ouro-1.4b", "manifest", 3)

    def test_heterogeneous_cases_and_fixed_replicas_are_distinct_workloads(self):
        records = {"a": ((1,), ()), "b": ((1, 2), ()), "c": ((3, 4, 5), ())}
        self.assertEqual(fixed_batches(records, 2, "historical"), [("a", "a"), ("b", "b"), ("c", "c")])
        self.assertEqual(fixed_batches(records, 2, "heterogeneous"), [("a", "b")])
        with self.assertRaisesRegex(ValueError, "more than one prompt length"):
            fixed_batches({"a": ((1,), ()), "b": ((2,), ())}, 2, "heterogeneous")

    def test_pair_excludes_differences_from_strict_speedup(self):
        requests = [Request("a", (3, 9), 6), Request("b", (2, 5, 8), 7)]
        targets = []
        for r in requests:
            tokens = ()
            for _ in range(r.max_new_tokens):
                tokens += (OracleExecutor.default_prediction(r.prompt + tokens, "target").token,)
            targets.append(tokens)
        time = iter(range(1000))
        executor = OracleExecutor()
        runtime = Runtime(executor, 2, 24, clock=lambda: next(time) / 1000)
        for repeat, expected in enumerate((targets, [(0,) + targets[0][1:], targets[1]])):
            record = run_pair(runtime, requests, expected, "wavefront", 2, repeat,
                              lambda: None, lambda: 12345, lambda: None)
            ar, wfd = record["arms"]["ar"], record["arms"]["wavefront"]
            self.assertEqual(ar["decoded_tokens"], 11)
            self.assertGreater(wfd["mixed_forwards"], 0)
            self.assertEqual(wfd["max_forward_requests"], 2)
            self.assertEqual(ar["peak_allocated_bytes"], 12345)
            self.assertEqual(record["first_shared_ar_difference"], [None, None])
            self.assertTrue(record["shared_ar_match"])
            self.assertEqual(record["both_arms_hf_match"], repeat == 0)
            self.assertEqual(record["strict_match"], repeat == 0)
            self.assertEqual(record["strict_batch_speedup"] is not None, repeat == 0)
            self.assertEqual(record["strict_decode_speedup"] is not None, repeat == 0)
            self.assertEqual(ar["gamma"], 1.0)
            self.assertEqual(ar["loop_rows_per_decoded_token"], 4.0)
            self.assertEqual(record["order"], ("ar", "wavefront") if not repeat else ("wavefront", "ar"))

    def test_independent_batch_ladder_has_identical_disjoint_cohorts(self):
        config = read_json(CONFIG)
        datasets = config["datasets"]
        count = config["independent_samples_per_dataset"]
        records = {f"{name}:{i}": ((j * count + i,), (1,))
                   for j, name in enumerate(datasets) for i in range(count)}
        historical = {f"{name}:0": records[f"{name}:0"] for name in datasets}
        for batch in config["batch_sizes"]:
            with self.subTest(batch=batch):
                cases = independent_batches(records, historical, datasets, count, batch)
                self.assertEqual(list(records), [key for case in cases for key in case])
                self.assertTrue(all(len(case) == batch and
                                    len({key.split(":")[0] for key in case}) == 1 for case in cases))
        with self.assertRaisesRegex(ValueError, "divide"):
            independent_batches(records, historical, datasets, count, 3)
        with self.assertRaisesRegex(ValueError, "Expanded input differs"):
            independent_batches(records, {"gsm8k:0": ((999,), ())}, datasets, count, 64)
        with self.assertRaisesRegex(ValueError, "needs 128"):
            independent_batches(historical, historical, datasets, count, 64)
        records["gsm8k:1"] = records["gsm8k:0"]
        with self.assertRaisesRegex(ValueError, "duplicate reference prompts"):
            independent_batches(records, historical, datasets, count, 64)

    def test_matrix_places_all_policies_at_every_batch_against_one_ar(self):
        config = read_json(CONFIG)
        cells = planned_cells(config)
        self.assertEqual(len(cells), 84)
        for cell in cells:
            self.assertEqual(cell["baseline"], "shared_ar")
            self.assertEqual(set(cell["methods"]), {
                "wavefront", "loopspec", "loopspec_dual", "copyloop", "loopcache1",
                "loopcache2", "loopcache3", "loopfill", "packloop",
            })
        self.assertEqual({cell["batch"] for cell in cells}, {1, 2, 4, 8, 16, 32, 64})

    def test_expanded_reference_must_use_frozen_token_ids(self):
        model = "ouro-1.4b"
        sample = dict(id="gsm8k:0", input_ids_by_model={model: [3, 4]},
                      input_sha256_by_model={model: digest([3, 4])})
        with TemporaryDirectory() as temp:
            path = Path(temp) / "cohort.json"
            path.write_text(json.dumps({"records": [sample]}))
            config = {"independent_cohort_sha256": sha256_file(path)}
            job = {"samples": str(path), "canonical_input_ids": True}
            verify_expanded_inputs(config, job, {"gsm8k:0": ((3, 4), ())}, model)
            with self.assertRaisesRegex(ValueError, "exactly the frozen cohort"):
                verify_expanded_inputs(config, job, {}, model)
            with self.assertRaisesRegex(ValueError, "Frozen expanded input differs"):
                verify_expanded_inputs(config, job, {"gsm8k:0": ((4, 3), ())}, model)
            with self.assertRaisesRegex(ValueError, "must use canonical"):
                verify_expanded_inputs(config, {**job, "canonical_input_ids": False}, {}, model)
            path.write_text(json.dumps({"records": []}))
            with self.assertRaisesRegex(ValueError, "asset hash differs"):
                verify_expanded_inputs(config, job, {}, model)

    def test_formal_pair_refuses_partially_split_batch(self):
        requests = [Request(str(i), (i,), 3) for i in range(3)]
        runtime = Runtime(OracleExecutor(), 3, 2)
        with self.assertRaisesRegex(RuntimeError, "never advanced all 3 requests"):
            run_pair(runtime, requests, [()] * 3, "wavefront", 1, 0,
                     lambda: None, lambda: 0, lambda: None, require_full_batch=True)

    def test_packloop_diagnostic_keeps_raw_timing_but_never_reports_speedup(self):
        req = Request("a", (3, 6), 12)
        runtime = Runtime(OracleExecutor(lambda p, _: Readout((p[-1] + 1) % 7)), 1, 32)
        for method in ("packloop_fixed_packed", "packloop_fixed_split"):
            result = run_pair(runtime, [req], [tuple(i % 7 for i in range(12))], method, 1, 0,
                              lambda: None, lambda: 0, lambda: None)
            self.assertTrue(result["strict_match"])
            self.assertGreater(result["arms"][method]["batch_seconds"], 0)
            self.assertIsNone(result["strict_batch_speedup"])
            self.assertIsNone(result["strict_decode_speedup"])

    def test_frozen_history_rejects_id_and_prompt_leaks(self):
        test = {"test": ((1, 2), (3,))}
        for train in ({"test": ((3,), (4,))}, {"other": ((1, 2), (7,))}):
            with self.assertRaisesRegex(ValueError, "overlaps"):
                frozen_outputs(test, train)
        self.assertEqual(frozen_outputs(test, {"other": ((2, 1), (4, 5))}), ((4, 5),))

    def test_only_online_loopfill_arm_publishes_and_warmup_has_own_history(self):
        def predict(prefix, kind):
            token = (prefix[-1] + 1) % 7
            return Readout(token, ((token, 0.9),) if kind == "draft" else ())

        req = Request("a", (3, 6), 12)
        runtime = Runtime(OracleExecutor(predict), 1, 17)
        targets = [tuple(i % 7 for i in range(12))]
        for mode in ("local-only", "frozen", "online"):
            measured = LoopFillHistory(mode, indexed=True)
            warmup = LoopFillHistory(mode, indexed=True)
            for repeat, history in enumerate((warmup, measured, measured)):
                rec = run_pair(runtime, [req], targets, "loopfill", 1, repeat,
                               lambda: None, lambda: 0, lambda: None,
                               loopfill={"indexed": True}, history=history)
                self.assertTrue(rec["strict_match"])
                self.assertEqual(rec["history_before"]["sequences"], 1 if mode == "online" and repeat == 2 else 0)
                self.assertEqual(rec["history_after"]["sequences"], (
                    2 if repeat == 2 else 1) if mode == "online" else 0)
