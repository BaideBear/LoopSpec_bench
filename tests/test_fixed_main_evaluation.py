from collections import Counter
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from bench.common import ROOT
from bench.recurrent.benchmark import measure_fixed_arm
from bench.recurrent.fixed_main_evaluation import execute, classify
from bench.recurrent.forest_evaluation import execute_cell as old_execute, seal, unseal
from bench.recurrent.runtime import Runtime
from test_recurrent_runtime import OracleExecutor


class FixedMainFailureTests(TestCase):
    def setUp(self):
        # Synthetic checkpoint tests use fake commits; real protocol/source
        # verification is exercised separately in test_fixed_main_protocol.py.
        stub = patch("bench.recurrent.fixed_main_evaluation.verify_measurement_protocol")
        self.protocol = stub.start()
        self.addCleanup(stub.stop)

    def options(self, root):
        return dict(directory=root, header=dict(code_commit="new", cell={"draft": 2},
            gpu_uuid="gpu0", tokens=4, context=2048, seed=41, input_sha256="input",
            original_frozen_sha256="frozen", memory_fraction_static=.94,
            sources={"bench/recurrent/benchmark.py": "same"}, runtime={"torch": "same"},
            packloop_costs={"same": True}, d2_cost_transfer={"approximation": True}),
            slots=[("a",)], records={"a": ((5, 6), None)}, tokens=4,
            methods=["wavefront", "copyloop", "loopspec"], share_prompt_kv=False)

    def measured(self, calls):
        runtime = Runtime(OracleExecutor(), 1, 16)
        def measure(reqs, arm):
            calls[arm] += 1
            if arm == "copyloop":
                raise RuntimeError("no room for mandatory CopyLoop draft row")
            return measure_fixed_arm(runtime, reqs, None, arm, 1, lambda: None, lambda: 0,
                lambda: None, require_full_batch=True, formal=True, shared_ar_only=True)
        return measure

    def test_classified_native_failure_does_not_abort_other_methods_or_create_zero_speedup(self):
        with TemporaryDirectory(dir=ROOT) as tmp:
            calls = Counter()
            result = execute(**self.options(Path(tmp) / "cell"), measure=self.measured(calls))
            self.assertEqual(result["status"], "complete_with_failures")
            self.assertEqual(calls, {"ar": 1, "wavefront": 1, "copyloop": 1, "loopspec": 1})
            self.assertEqual(result["summary"]["methods"]["copyloop"]["completed_cases"], 0)
            self.assertIsNone(result["summary"]["methods"]["copyloop"]["speedup"])
            self.assertEqual(result["summary"]["methods"]["loopspec"]["matched_cases"], 1)
            self.assertEqual(result["classified_failures"][0]["kind"], "native_frontier_capacity_rejected")

    def test_recovery_carries_same_card_successes_and_known_failure_without_retiming_them(self):
        with TemporaryDirectory(dir=ROOT) as tmp:
            before = Counter()
            old = self.options(Path(tmp) / "old")
            old["header"]["code_commit"] = "old-source"
            with self.assertRaisesRegex(RuntimeError, "mandatory CopyLoop"):
                old_execute(**old, measure=self.measured(before))
            raw = (old["directory"] / "slot-00/ar.json.gz").read_bytes()
            after = Counter()
            new = self.options(Path(tmp) / "new")
            result = execute(**new, carry=old["directory"], measure=self.measured(after))
            self.assertEqual(after, {"loopspec": 1})
            self.assertEqual(result["carried_successful_arms"], 2)
            self.assertEqual(raw, (new["directory"] / "slot-00/origin-ar.json.gz").read_bytes())
            self.assertEqual(result["carried_execution_source"], "old-source")
            self.assertEqual(result["cases"][0]["arm_failures"]["copyloop"]["newly_attempted"], False)
            self.assertFalse(unseal(new["directory"] / "slot-00/ar.json.gz")["measurement_origin"]["newly_timed"])
            self.protocol.assert_called_once()
            other = self.options(Path(tmp) / "other")
            other["header"]["gpu_uuid"] = "gpu2"
            with self.assertRaisesRegex(ValueError, "gpu_uuid"):
                execute(**other, carry=old["directory"], measure=self.measured(Counter()))
            changed = self.options(Path(tmp) / "changed")
            changed["header"]["sources"]["bench/recurrent/benchmark.py"] = "changed"
            with self.assertRaisesRegex(ValueError, "compute source"):
                execute(**changed, carry=old["directory"], measure=self.measured(Counter()))

    def failed_source(self, path):
        old = self.options(path)
        old["header"]["code_commit"] = "old-source"
        with self.assertRaisesRegex(RuntimeError, "mandatory CopyLoop"):
            old_execute(**old, measure=self.measured(Counter()))
        return old

    def test_missing_carry_binding_refuses_a_second_measurement(self):
        with TemporaryDirectory(dir=ROOT) as tmp:
            calls = Counter()
            with self.assertRaisesRegex(ValueError, "refusing to retime"):
                execute(**self.options(Path(tmp) / "new"), carry=Path(tmp) / "missing",
                        measure=self.measured(calls))
            self.assertFalse(calls)

    def test_last_unknown_failure_is_not_masked_by_an_earlier_classified_failure(self):
        with TemporaryDirectory(dir=ROOT) as tmp:
            old = self.failed_source(Path(tmp) / "old")
            root = old["directory"] / "slot-00"
            last = unseal(root / "copyloop.attempt-000.json")
            last["exception"] = "RuntimeError: unknown device fault"
            seal(root / "copyloop.attempt-001.json", last)
            calls = Counter()
            with self.assertRaisesRegex(ValueError, "Latest carried failure is unclassified"):
                execute(**self.options(Path(tmp) / "new"), carry=old["directory"],
                        measure=self.measured(calls))
            self.assertFalse(calls)

    def test_nonzero_attempt_filename_and_all_prior_attempts_are_preserved(self):
        with TemporaryDirectory(dir=ROOT) as tmp:
            old = self.failed_source(Path(tmp) / "old")
            root = old["directory"] / "slot-00"
            seal(root / "copyloop.attempt-001.json", unseal(root / "copyloop.attempt-000.json"))
            new = self.options(Path(tmp) / "new")
            result = execute(**new, carry=old["directory"], measure=self.measured(Counter()))
            failure = result["cases"][0]["arm_failures"]["copyloop"]
            self.assertEqual(failure["origin_attempt"], "copyloop.attempt-001.json")
            for i in (0, 1):
                name = f"copyloop.attempt-{i:03d}.json"
                self.assertEqual((root / name).read_bytes(),
                                 (new["directory"] / "slot-00" / ("origin-" + name)).read_bytes())

    def test_started_history_is_preserved_while_interrupted_arm_retries(self):
        with TemporaryDirectory(dir=ROOT) as tmp:
            old = self.failed_source(Path(tmp) / "old")
            attempt = old["directory"] / "slot-00/copyloop.attempt-000.json"
            interrupted = unseal(attempt)
            interrupted["status"] = "started"
            seal(attempt, interrupted)
            after = Counter()
            new = self.options(Path(tmp) / "new")
            result = execute(**new, carry=old["directory"], measure=self.measured(after))
            self.assertEqual(after, {"copyloop": 1, "loopspec": 1})
            self.assertTrue(any(r["status"] == "started" for r in result["carried_attempts"]))
            self.assertEqual(attempt.read_bytes(),
                             (new["directory"] / "slot-00/origin-copyloop.attempt-000.json").read_bytes())

    def test_interrupt_is_saved_then_propagated(self):
        with TemporaryDirectory(dir=ROOT) as tmp:
            directory = Path(tmp) / "cell"
            def interrupted(reqs, arm):
                raise KeyboardInterrupt("cancelled")
            with self.assertRaises(KeyboardInterrupt):
                execute(**self.options(directory), measure=interrupted)
            attempt = next(directory.glob("slot-*/*.attempt-*.json"))
            packet = unseal(attempt)
            self.assertEqual(packet["status"], "failed")
            self.assertEqual(packet["exception"], "KeyboardInterrupt: cancelled")

    def test_oom_is_distinct_from_native_capacity_and_unexpected_errors_still_abort(self):
        self.assertEqual(classify(RuntimeError("CUDA out of memory. test"))["kind"], "cuda_oom")
        self.assertIsNone(classify(AttributeError("wrong path type")))
        with TemporaryDirectory(dir=ROOT) as tmp:
            def broken(reqs, arm):
                raise AttributeError("wrong path type")
            with self.assertRaises(AttributeError):
                execute(**self.options(Path(tmp) / "cell"), measure=broken)
