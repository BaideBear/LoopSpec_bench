from collections import Counter
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from bench.common import ROOT
from bench.recurrent.benchmark import measure_fixed_arm
from bench.recurrent.fixed_main_evaluation import execute, classify
from bench.recurrent.forest_evaluation import execute_cell as old_execute, unseal
from bench.recurrent.runtime import Runtime
from test_recurrent_runtime import OracleExecutor


class FixedMainFailureTests(TestCase):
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
            other = self.options(Path(tmp) / "other")
            other["header"]["gpu_uuid"] = "gpu2"
            with self.assertRaisesRegex(ValueError, "gpu_uuid"):
                execute(**other, carry=old["directory"], measure=self.measured(Counter()))
            changed = self.options(Path(tmp) / "changed")
            changed["header"]["sources"]["bench/recurrent/benchmark.py"] = "changed"
            with self.assertRaisesRegex(ValueError, "compute source"):
                execute(**changed, carry=old["directory"], measure=self.measured(Counter()))

    def test_oom_is_distinct_from_native_capacity_and_unexpected_errors_still_abort(self):
        self.assertEqual(classify(RuntimeError("CUDA out of memory. test"))["kind"], "cuda_oom")
        self.assertIsNone(classify(AttributeError("wrong path type")))
        with TemporaryDirectory(dir=ROOT) as tmp:
            def broken(reqs, arm):
                raise AttributeError("wrong path type")
            with self.assertRaises(AttributeError):
                execute(**self.options(Path(tmp) / "cell"), measure=broken)
