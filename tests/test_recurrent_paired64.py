from collections import Counter
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

from bench.common import ROOT, digest, read_json, write_json
from bench.recurrent import paired64
from bench.recurrent.benchmark import run_pair
from bench.recurrent.cell_checkpoint import CellCheckpoint
from bench.recurrent.runtime import Request, Runtime
from scripts.run_shared_a800_cell import BENCHMARK, build_steps

from test_recurrent_runtime import OracleExecutor


class Paired64Tests(TestCase):
    datasets = ("gsm8k", "math500", "humaneval")

    def test_slots_are_deterministic_balanced_and_visit_unique_batches_first(self):
        cases = [(f"{dataset}:{i}", f"{dataset}:{i+1}")
                 for dataset in self.datasets for i in range(0, 16, 2)]
        slots = paired64.execution_slots(cases, self.datasets)
        self.assertEqual(slots, paired64.execution_slots(cases, self.datasets))
        self.assertEqual(len(slots), 64)
        self.assertEqual(Counter(c[0].partition(":")[0] for c in slots), dict(gsm8k=22, math500=21, humaneval=21))
        for i in range(3):
            group = slots[i::3]
            self.assertEqual(len(set(group[:8])), 8)
            self.assertEqual(group[:8], group[8:16])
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
        methods = ["wavefront", "loopspec"]
        runtime = Runtime(OracleExecutor(), 2, 16)
        pairs = []
        for i, case in enumerate(slots):
            requests = [Request(paired64.request_id(i, key, j), records[key][0], 4) for j, key in enumerate(case)]
            for method in methods:
                pair = run_pair(runtime, requests, None, method, 1, i, lambda: None, lambda: 0, lambda: None,
                                require_full_batch=True, formal=True, shared_ar_only=True)
                self.assertIsNone(pair["both_arms_hf_match"])
                self.assertNotIn("first_hf_ar_difference", pair["arms"]["ar"]["requests"][0])
                pairs.append(dict(pair, slot=i, samples=case))

        def summary(rows):
            return paired64.summarize(rows, slots, records, 4, methods, share_prompt_kv=False)

        report = summary(pairs)
        self.assertEqual(report["timed_pairs_per_method"], 64)
        self.assertEqual(report["methods"]["wavefront"]["matched_pairs"], 64)
        self.assertIsNotNone(report["methods"]["loopspec"]["speedup"])
        self.assertEqual(sum(p["order"][0] == "ar" for p in pairs[::2]), 32)
        changed = deepcopy(pairs)
        changed[0]["arms"]["wavefront"]["requests"][0]["output_sha256"] = digest([0, 0, 0, 0])
        with self.assertRaisesRegex(ValueError, "comparison does not match"):
            summary(changed)
        changed[0].update(strict_match=False, shared_ar_match=False, first_shared_ar_difference=[0, None])
        report = summary(changed)
        self.assertEqual(report["methods"]["wavefront"]["matched_pairs"], 63)
        self.assertIsNone(report["methods"]["wavefront"]["speedup"])
        self.assertIsNotNone(report["methods"]["loopspec"]["speedup"])
        with self.assertRaisesRegex(ValueError, "64 complete"):
            summary(pairs[:-1])
        with self.assertRaisesRegex(ValueError, "slot"):
            summary([*pairs[:2], *pairs[:2], *pairs[4:]])
        changed = deepcopy(pairs)
        changed[0]["arms"]["ar"]["max_forward_requests"] = 1
        with self.assertRaisesRegex(ValueError, "full batch"):
            summary(changed)

    def test_resume_distinguishes_equal_inputs_from_different_slots(self):
        with TemporaryDirectory(dir=ROOT) as tmp:
            path = Path(tmp) / "timing.json.gz"
            header = dict(kind=paired64.PROTOCOL, setup=dict(methods=["wavefront", "loopspec"]))
            case = ("gsm8k:0",) * 2

            def rows(i):
                return [dict(samples=case, method=method, slot=i, repeat=i) for method in header["setup"]["methods"]]

            def checkpoint(resume):
                return CellCheckpoint(path, header, [case, case], timing=True, resume=resume, slot_timing=True).open()

            with checkpoint(False) as run:
                run.append(rows(0))
            with checkpoint(True) as run:
                self.assertEqual(run.completed_cases, 1)
                for invalid in (rows(0), rows(1)[:1]):
                    with self.assertRaisesRegex(ValueError, "out-of-order or partial"):
                        run.append(invalid)
                run.append(rows(1))
                run.finish("ok")
            self.assertEqual([row["slot"] for row in read_json(path)["pairs"]], [0, 0, 1, 1])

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
        self.assertEqual((stage, module), ("paired64", BENCHMARK))
        self.assertIn("--a800-paired64", command)
        self.assertEqual(command[command.index("--paired64-cohort") + 1], "cohort.json")
        self.assertFalse({"--reference", "--correctness-only", "--verified-correctness"} & set(command))
        args.reference = Path("legacy")
        with self.assertRaises(ValueError):
            build_steps(args, config)
