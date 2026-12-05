"""Check serialized multi-slot evidence without another inference pass."""
from collections import Counter
import importlib.util
import json
from unittest import TestCase

from bench.common import ROOT, digest
from bench.recurrent import paired64
from bench.recurrent.benchmark import measure_fixed_arm, measure_shared_slot
from bench.recurrent.runtime import Runtime
from test_recurrent_runtime import OracleExecutor


class Protected64VerificationResumeTests(TestCase):
    def test_serialized_cases_recompute_without_repeating_measurements(self):
        path = ROOT / (
            "docs/research/global_speculation_forest/experiments/"
            "20261205-huginn-protected64-independent/driver.py")
        spec = importlib.util.spec_from_file_location("protected64_driver_test", path)
        driver = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(driver)
        records = {f"{dataset}:0": ((5, 6), None)
                   for dataset in ("gsm8k", "math500", "humaneval")}
        slots = tuple((key, key) for key in records)
        methods = {"wavefront": "wavefront", "loopspec": "loopspec"}
        calls = Counter()
        runtime = Runtime(OracleExecutor(), 2, 16)

        def measure(requests, arm):
            calls[arm] += 1
            return measure_fixed_arm(
                runtime, requests, None, arm, 1, lambda: None, lambda: 0,
                lambda: None, require_full_batch=True, formal=True,
                shared_ar_only=True)

        rows = [measure_shared_slot(case, slot, methods, records, 128, measure)
                for slot, case in enumerate(slots)]
        expected = paired64.summarize(
            rows, slots, records, 128, list(methods), share_prompt_kv=False,
            require_witnesses=True)
        packet = json.loads(json.dumps(dict(cell=dict(samples=slots), cases=rows)))
        before = dict(calls)
        with self.assertRaises(TypeError):
            paired64.summarize(
                packet["cases"], packet["cell"]["samples"], records, 128,
                list(methods), share_prompt_kv=False, require_witnesses=True)
        actual = driver.recompute_summary(packet, records, list(methods))
        self.assertEqual(digest(actual), digest(expected))
        self.assertEqual(actual["timed_cases"], 3)
        self.assertEqual(dict(calls), before)
