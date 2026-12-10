from collections import Counter
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

from bench.common import ROOT, digest, read_json, write_json
from bench.recurrent import paired64
from bench.recurrent.benchmark import measure_fixed_arm, measure_shared_slot
from bench.recurrent.cell_checkpoint import CellCheckpoint
from bench.recurrent.runtime import Runtime
from scripts.run_shared_a800_cell import BENCHMARK, build_steps

from test_recurrent_runtime import OracleExecutor


class Paired64Tests(TestCase):
    datasets = ("gsm8k", "math500", "humaneval")

    def test_mixed_batch_budget_redistributes_exhausted_batch_tiers(self):
        batches = (1, 2, 4, 8, 16, 32, 64)
        capacities = {batch: (128 // batch) * 3 for batch in batches}
        self.assertEqual(list(paired64.batch_budget(batches, capacities).values()), [10, 10, 10, 10, 9, 9, 6])
        self.assertEqual(list(paired64.batch_budget(batches, dict.fromkeys(batches, 15)).values()),
                         [10, 9, 9, 9, 9, 9, 9])

    def test_slots_are_deterministic_balanced_and_do_not_repeat(self):
        cases = [(f"{dataset}:{i}", f"{dataset}:{i+1}")
                 for dataset in self.datasets for i in range(0, 64, 2)]
        slots = paired64.execution_slots(cases, self.datasets)
        self.assertEqual(slots, paired64.execution_slots(cases, self.datasets))
        self.assertEqual(len(slots), 64)
        self.assertEqual(Counter(c[0].partition(":")[0] for c in slots), dict(gsm8k=22, math500=21, humaneval=21))
        self.assertEqual(len(set(slots)), 64)
        small = [case for case in cases if int(case[0].partition(":")[2]) < 8]
        self.assertEqual(set(paired64.execution_slots(small, self.datasets)), set(small))
        with self.assertRaisesRegex(ValueError, "unique"):
            paired64.execution_slots([*small, small[0]], self.datasets)
        ids = {paired64.request_id(i, key, j) for i, case in enumerate(slots) for j, key in enumerate(case)}
        self.assertEqual(len(ids), 128)

    def test_uses_only_pinned_token_inputs_and_checks_expanded_overlap(self):
        with TemporaryDirectory(dir=ROOT) as tmp:
            root = Path(tmp)
            historic, cohort = root / "canonical.json", root / "cohort.json"
            model = "test"

            def rows(count):
                return [dict(id=f"{dataset}:{i}", dataset=dataset, index=i, input_ids_by_model={model: [i + 7]},
                             input_sha256_by_model={model: digest([i + 7])})
                        for dataset in self.datasets for i in range(count)]

            write_json(historic, dict(records=rows(1)))
            expanded_rows = rows(4)
            write_json(cohort, dict(records=expanded_rows))
            config = dict(canonical=dict(path=historic.name, sha256=paired64.sha256_file(historic)),
                          independent_cohort_sha256=paired64.sha256_file(cohort), datasets=self.datasets,
                          independent_samples_per_dataset=4)
            records, historical_cases = paired64.load_cases(config, root, None, model, "historical", 2)
            self.assertEqual(len(historical_cases), 3)
            self.assertEqual(records["gsm8k:0"], ((7,), None))
            records, expanded_cases = paired64.load_cases(config, root, cohort, model, "independent", 2)
            self.assertEqual(len(expanded_cases), 6)
            self.assertEqual(expanded_cases[1], ("gsm8k:2", "gsm8k:3"))
            self.assertEqual(records["gsm8k:2"], ((9,), None))
            expanded_rows[0]["input_ids_by_model"][model] = [42]
            expanded_rows[0]["input_sha256_by_model"][model] = digest([42])
            write_json(cohort, dict(records=expanded_rows))
            with self.assertRaisesRegex(ValueError, "file digest"):
                paired64.load_cases(config, root, cohort, model, "independent", 2)
            config["independent_cohort_sha256"] = paired64.sha256_file(cohort)
            with self.assertRaisesRegex(ValueError, "differs from historical"):
                paired64.load_cases(config, root, cohort, model, "independent", 2)

    def test_measures_and_validates_without_hf_then_censors_a_mismatched_method(self):
        records = {f"{dataset}:0": ((5, 6), None) for dataset in self.datasets}
        slots = paired64.execution_slots([(key,) * 2 for key in records], self.datasets)
        methods = {m: m for m in ("wavefront", "loopspec")}
        runtime = Runtime(OracleExecutor(), 2, 16)
        calls = Counter()

        def measure(requests, arm):
            calls[arm] += 1
            return measure_fixed_arm(runtime, requests, None, arm, 1, lambda: None, lambda: 0, lambda: None,
                                     require_full_batch=True, formal=True, shared_ar_only=True)

        rows = [measure_shared_slot(case, i, methods, records, 4, measure) for i, case in enumerate(slots)]
        self.assertEqual(calls, dict(ar=3, wavefront=3, loopspec=3))
        self.assertNotIn("first_hf_ar_difference", rows[0]["arms"]["ar"]["requests"][0])

        def summary(data):
            return paired64.summarize(data, slots, records, 4, list(methods), share_prompt_kv=False)

        report = summary(rows)
        self.assertEqual((report["timed_cases"], report["ar_executions"]), (3, 3))
        self.assertEqual(report["methods"]["wavefront"]["matched_cases"], 3)
        self.assertIsNotNone(report["methods"]["loopspec"]["speedup"])
        self.assertEqual(rows[0]["order"], list(reversed(rows[1]["order"])))
        self.assertEqual(rows[0]["mismatch_witnesses"], [])
        changed = deepcopy(rows)
        changed[0].pop("mismatch_witnesses")  # An older receipt only recorded hashes.
        changed[0]["arms"]["wavefront"]["requests"][0]["output_sha256"] = digest([0, 0, 0, 0])
        with self.assertRaisesRegex(ValueError, "comparison does not match"):
            summary(changed)
        changed[0]["first_shared_ar_difference"]["wavefront"] = [0, None]
        report = summary(changed)
        self.assertEqual(report["methods"]["wavefront"]["matched_cases"], 2)
        self.assertIsNone(report["methods"]["wavefront"]["speedup"])
        self.assertIsNotNone(report["methods"]["loopspec"]["speedup"])
        with self.assertRaisesRegex(ValueError, "complete"):
            summary(rows[:-1])
        with self.assertRaisesRegex(ValueError, "slot"):
            summary([rows[0], rows[0], rows[2]])
        changed = deepcopy(rows)
        changed[0]["arms"]["ar"]["max_forward_requests"] = 1
        with self.assertRaisesRegex(ValueError, "full batch"):
            summary(changed)

    def test_witness_keeps_only_divergent_arms_and_verifies_tokens_and_first_difference(self):
        case = ("gsm8k:0", "gsm8k:0")
        records = {case[0]: ((5, 6), None)}
        methods = {m: m for m in ("wavefront", "loopspec", "copyloop")}
        runtime = Runtime(OracleExecutor(), 2, 16)

        def measure(requests, arm):
            packet, sequences = measure_fixed_arm(
                runtime, requests, None, arm, 1, lambda: None, lambda: 0, lambda: None,
                require_full_batch=True, formal=True, shared_ar_only=True,
            )
            if arm in ("wavefront", "loopspec"):
                token_index = {"wavefront": 1, "loopspec": 2}[arm]
                a = list(sequences[0])
                a[token_index] += 1
                sequences[0] = a
                packet["requests"][0]["output_sha256"] = digest(a)
            return packet, sequences

        def verify(row):
            return paired64.verify_slot(row, case, records, 4, 0, list(methods),
                                        share_prompt_kv=False, require_witnesses=True)

        row = measure_shared_slot(case, 0, methods, records, 4, measure)
        self.assertEqual(verify(row), dict(wavefront=False, loopspec=False, copyloop=True))
        witness, = row["mismatch_witnesses"]
        self.assertEqual(witness["lane"], 0)
        self.assertEqual(witness["token_ids"].keys(), {"ar", "wavefront", "loopspec"})

        changed = deepcopy(row)
        changed["mismatch_witnesses"][0]["token_ids"]["wavefront"][1] += 1
        with self.assertRaisesRegex(ValueError, "output fingerprint"):
            verify(changed)
        changed = deepcopy(row)
        changed["first_shared_ar_difference"]["wavefront"][0] = 0
        with self.assertRaisesRegex(ValueError, "reported first token difference"):
            verify(changed)
        changed.pop("mismatch_witnesses")
        with self.assertRaisesRegex(ValueError, "lacks its mismatch witness"):
            verify(changed)

    def test_resume_never_restarts_a_saved_case(self):
        with TemporaryDirectory(dir=ROOT) as tmp:
            path = Path(tmp) / "timing.json.gz"
            header = dict(kind=paired64.PROTOCOL, setup=dict(methods=["wavefront", "loopspec"]))
            cases = [("gsm8k:0",) * 2, ("gsm8k:1",) * 2]

            def rows(i):
                return [dict(samples=cases[i], slot=i)]

            def checkpoint(resume):
                return CellCheckpoint(path, header, cases, timing=False, resume=resume).open()

            with checkpoint(False) as run:
                run.append(rows(0))
            with checkpoint(True) as run:
                self.assertEqual(run.completed_cases, 1)
                for invalid in (rows(0), []):
                    with self.assertRaisesRegex(ValueError, "out-of-order or partial"):
                        run.append(invalid)
                run.append(rows(1))
                run.finish("ok")
            self.assertEqual([row["slot"] for row in read_json(path)["cases"]], [0, 1])

    def test_driver_skips_preflight_and_correctness_rerun_in_paired64(self):
        config = dict(models={"ouro-1.4b": dict(draft_depths=[1, 2], deterministic=False)},
                      batch_sizes=[1, 2], executor="sglang_model_runner")
        args = SimpleNamespace(model="ouro-1.4b", batch=2, draft=1, workload="independent",
                               paired64=True, paired64_cohort=Path("cohort.json"), reference=None,
                               huginn_backend_root=None, huginn_compact_kv=False, huginn_share_prompt_kv=False,
                               sglang_memory_fraction=None, profile="native-packloop", assets=Path("assets"),
                               directory=Path("results"), preflight_only=False, calibration=Path("calibration"),
                               width_sweep=Path("width"))
        [(stage, module, command)] = build_steps(args, config)
        self.assertEqual((stage, module), ("single-pass", BENCHMARK))
        self.assertIn("--a800-paired64", command)
        self.assertEqual(command[command.index("--paired64-cohort") + 1], "cohort.json")
        self.assertFalse({"--reference", "--correctness-only", "--verified-correctness"} & set(command))
        args.reference = Path("legacy")
        with self.assertRaises(ValueError):
            build_steps(args, config)
