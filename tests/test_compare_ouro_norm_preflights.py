from copy import deepcopy
from unittest import TestCase

from scripts.compare_ouro_norm_preflights import NORM, compare_runs


class CompareOuroNormTests(TestCase):
    def setUp(self):
        diff = dict(index=2, actual=9, expected=5)
        keys = [f"gsm8k:{i}" for i in range(4)]

        def rows(differences):
            return [dict(request_id=f"{key}/{i}", output_sha256=str(event),
                         first_hf_ar_difference=event)
                    for i, (key, event) in enumerate(zip(keys, differences, strict=True))]

        def make(code, differences, commit):
            return dict(setup=dict(git_commit=commit, gpu_uuid="uuid", arena={"mapping_rows": 64},
                                   code_sha256=code),
                        passed_cases_by_arm={"ar": 0},
                        cases=[dict(samples=keys, arms={"ar": dict(requests=rows(differences))})])

        baseline = {"benchmark.py": "old", "sglang_ouro.py": "old", "runtime.py": "same"}
        overlay = {"benchmark.py": "new", "sglang_ouro.py": "new", "runtime.py": "same"}
        self.a = make(baseline, [None, diff, None, diff], "original")
        self.b = make(overlay, [None, diff, None, diff], "diagnostic")
        self.c = make(overlay, [None, None, diff, dict(diff, actual=7)], "diagnostic")
        self.c["setup"][NORM] = "5" * 64

    def test_same_total_can_hide_recovery_and_regression(self):
        result = compare_runs(self.a, self.b, self.c)
        self.assertEqual(result["requests"], dict(both_exact=1, recovered=1, introduced=1, both_differ=1))
        self.assertTrue(result["archived_control_reproduced"])
        self.assertFalse(result["disagreements"][-1]["same_first_difference"])

    def test_rejects_failure_to_reproduce_control_and_unrelated_changes(self):
        changed = deepcopy(self.a)
        changed["cases"][0]["arms"]["ar"]["requests"][0]["output_sha256"] = "not-reproduced"
        with self.assertRaisesRegex(ValueError, "did not reproduce"):
            compare_runs(changed, self.b, self.c)
        changed = deepcopy(self.a)
        changed["setup"]["code_sha256"]["runtime.py"] = "also-changed"
        with self.assertRaisesRegex(ValueError, "unexpected execution sources"):
            compare_runs(changed, self.b, self.c)
        changed = deepcopy(self.c)
        changed["setup"]["arena"]["mapping_rows"] += 1
        with self.assertRaisesRegex(ValueError, "same GPU, runtime, cohort and arena"):
            compare_runs(self.a, self.b, changed)
