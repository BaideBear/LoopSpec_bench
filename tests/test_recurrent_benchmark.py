import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from bench.common import digest
from bench.recurrent.benchmark import LoopFillHistory, fixed_batches, frozen_outputs, load_reference, run_pair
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
