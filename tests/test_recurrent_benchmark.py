from contextlib import redirect_stderr
from copy import deepcopy
from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from bench.common import ROOT, digest, job_digest, read_json, write_json
from bench.recurrent import acceptance, benchmark
from bench.recurrent.benchmark import LoopFillHistory, fixed_batches, frozen_outputs, load_reference, run_pair
from bench.recurrent.matrix import (
    CONFIG, HUGINN_INITIAL_STATE, expanded_reference_jobs, independent_batches, planned_cells, sha256_file,
    verify_expanded_inputs, verify_reference_job,
)
from bench.recurrent.runtime import Readout, Request, Runtime
from test_recurrent_runtime import OracleExecutor


class SharedBenchmarkTests(TestCase):
    def test_a800_ar_preflight_validates_frozen_settings_without_packloop_calibration(self):
        config = read_json(CONFIG)
        with TemporaryDirectory(dir=ROOT) as temp:
            argv = [
                "benchmark", "--model", "huginn-3.5b", "--model-root", temp, "--a800-assets", temp,
                "--output", str(Path(temp) / "output.json"), "--workload", "historical", "--batch", "4",
                "--executor", "sglang_model_runner", "--loopfill-index", "indexed", "--deterministic",
                "--huginn-compact-kv", "--a800-ar-preflight",
            ]
            with (patch.object(sys, "argv", argv),
                  patch.object(benchmark, "read_json", side_effect=(config, RuntimeError("load manifest"))),
                  self.assertRaisesRegex(RuntimeError, "load manifest")):
                benchmark.main()
            for forbidden in (["--correctness-only"], ["--repeats", "5"],
                              ["--packloop-calibration", str(Path(temp) / "calibration.json")],
                              ["--verified-correctness", str(Path(temp) / "proof.json")]):
                with (patch.object(sys, "argv", [*argv, *forbidden]),
                      redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error):
                    benchmark.main()
                self.assertEqual(error.exception.code, 2)
        with self.assertRaisesRegex(ValueError, "completed, passing A800 correctness"):
            acceptance.require_passing_header(dict(schema_version=acceptance.SCHEMA_VERSION,
                                                   kind="shared_a800_ar_preflight", status="ok"))

    def test_standalone_sampled_loopfill_allows_logit_audit(self):
        with TemporaryDirectory(dir=ROOT) as temp:
            argv = [
                "benchmark", "--model", "ouro-1.4b", "--model-root", temp,
                "--reference", str(Path(temp) / "reference.jsonl"),
                "--output", str(Path(temp) / "output.json"), "--workload", "heterogeneous", "--batch", "4",
                "--executor", "sglang_model_runner", "--loopfill-index", "indexed", "--prefill-chunk-tokens", "64",
                "--loopfill-temperature", "0.7", "--loopfill-sampling-seed", "20261130", "--audit-target-logits",
            ]
            with (patch.object(sys, "argv", argv),
                  patch.object(benchmark, "read_json", side_effect=RuntimeError("validated CLI")),
                  self.assertRaisesRegex(RuntimeError, "validated CLI")):
                benchmark.main()

    def test_reference_planner_binds_outputs_to_frozen_cohort(self):
        config = read_json(CONFIG)
        validated = {name: dict(context=2048, seed=20261125, manifest_sha256=name)
                     for name in config["models"]}
        with TemporaryDirectory(dir=ROOT) as temp:
            root = Path(temp)
            cohort = root / "cohort.json"
            write_json(cohort, {"records": []})
            config["independent_cohort_sha256"] = sha256_file(cohort)
            jobs = expanded_reference_jobs(config, root / "assets", cohort, root / "outputs", validated)
            self.assertEqual(len(jobs), 3)
            for path, job in jobs.items():
                write_json(path, job)
                checked = verify_reference_job(Path(job["output"]), job["model"], job["dtype"], 128)
                self.assertEqual(checked, job)
                self.assertEqual(job["config_hash"], job_digest(job))
                self.assertTrue(job["canonical_input_ids"])
                self.assertEqual(job["expected_samples_sha256"], config["independent_cohort_sha256"])
                self.assertEqual(job["expected_model_manifest_sha256"], job["model"])
                self.assertEqual(job.get("initial_state"),
                                 HUGINN_INITIAL_STATE if job["model"] == "huginn-3.5b" else None)
            write_json(cohort, {"records": [], "modified": True})
            with self.assertRaisesRegex(ValueError, "asset hash differs"):
                expanded_reference_jobs(config, root, cohort, root / "outputs", validated)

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

    def test_packloop_rows_do_not_add_logical_kv_slots(self):
        records = {"a": ((1,) * 78, ()), "b": ((1,) * 42, ())}
        args = dict(batch=2, depth=32, draft=8, tokens=128, loopfill_nodes=16)
        geometry = benchmark.arena_geometry
        cases = [("a", "b")]
        linear = 78 + 42 + 2 * 128
        self.assertEqual(geometry(cases, records, methods=benchmark.PACKLOOP_DIAGNOSTICS, **args),
                         (2 * 127, linear))
        self.assertEqual(geometry(cases, records, methods=("loopcache3", "packloop_adaptive_packed"), **args),
                         (2 * 127, linear + 2 * 49))
        self.assertEqual(geometry(cases, records, methods=("loopfill",), **dict(args, loopfill_nodes=60)),
                         (2 * 61, linear + 2 * 61))
        self.assertEqual(geometry([("a", "a")], records, methods=("loopfill",),
                                  **dict(args, share_prompt_kv=True)),
                         (2 * 49, 78 + 2 * 128 + 2 * 49))
        self.assertEqual(geometry(cases, records, methods=("loopfill",), **dict(args, share_prompt_kv=True)),
                         (2 * 49, linear + 2 * 49))

    def test_frozen_arena_sizes_cover_all_models_drafts_and_batches(self):
        config = read_json(CONFIG)
        tokens = config["tokens"]
        methods = benchmark.correctness_methods(config["speculative_methods"])
        for name, model in config["models"].items():
            depth = benchmark.HUGINN_DEPTH if name == "huginn-3.5b" else benchmark.OURO_DEPTH
            for draft in model["draft_depths"]:
                for batch in config["batch_sizes"]:
                    with self.subTest(model=name, draft=draft, batch=batch):
                        rows, capacity = benchmark.arena_geometry(
                            [("a",) * batch], {"a": ((7,), ())}, batch=batch, depth=depth, draft=draft,
                            tokens=tokens, methods=methods, loopfill_nodes=16,
                        )
                        self.assertEqual(rows, batch * max(49, min(depth * 8, tokens - 1)))
                        # Huginn's (4, 8) dual draft needs 54 live KV slots per request.
                        reserve = 54 if name == "huginn-3.5b" and draft == 4 else 49
                        self.assertEqual(capacity, batch * (1 + tokens + reserve))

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

    def test_correctness_runs_shared_ar_once_and_keeps_both_token_differences(self):
        requests = [Request("a", (3, 6), 6), Request("b", (4, 1, 6), 6)]
        executor = OracleExecutor(lambda p, _: Readout((p[-1] + 1) % 7))
        runtime = Runtime(executor, 2, 64)
        targets = [(0, 1, 2, 3, 4, 5), (0, 1, 6, 3, 4, 5)]
        report = {"arms": {}}
        benchmark.run_correctness_case(
            runtime, requests, targets, ("wavefront", "loopspec", "copyloop"), 1, lambda: None, report,
        )
        self.assertEqual(executor.admissions, [("a", "b")] * 4)
        self.assertEqual(list(report["arms"]), ["ar", "wavefront", "loopspec", "copyloop"])
        self.assertNotIn("active_arm", report)
        for arm in report["arms"].values():
            self.assertTrue(arm["full_batch"])
            self.assertTrue(arm["shared_ar_match"])
            self.assertFalse(arm["hf_ar_match"])
            self.assertFalse(arm["strict_match"])
            self.assertIsNone(arm["requests"][0]["first_hf_ar_difference"])
            self.assertEqual(arm["requests"][1]["first_hf_ar_difference"], dict(index=2, actual=2, expected=6))
            self.assertIsNone(arm["requests"][1]["first_shared_ar_difference"])
        self.assertNotIn("speedup", json.dumps(report))

    def test_correctness_records_speculative_divergence_separately_from_ar(self):
        request = Request("a", (6,), 6)
        expected = (0, 1, 2, 3, 4, 5)
        executor = OracleExecutor(lambda p, _: Readout((p[-1] + 1) % 7))
        runtime = Runtime(executor, 1, 16)
        shared = runtime.run([request], benchmark.policy_for("ar", 1))
        incorrect = replace(shared, requests={"a": replace(shared.requests["a"], tokens=expected[:-1])})
        report = {"arms": {}}
        with patch.object(benchmark, "run_arm", side_effect=[(shared, {}), (incorrect, {})]):
            benchmark.run_correctness_case(runtime, [request], [expected], ("wavefront",), 1,
                                           lambda: None, report)
        self.assertTrue(report["arms"]["ar"]["strict_match"])
        spec = report["arms"]["wavefront"]
        self.assertFalse(spec["strict_match"])
        self.assertTrue(spec["full_batch"])
        difference = dict(index=5, actual=None, expected=5)
        self.assertEqual(spec["requests"][0]["first_hf_ar_difference"], difference)
        self.assertEqual(spec["requests"][0]["first_shared_ar_difference"], difference)

    def test_correctness_retains_token_exact_but_split_batches_as_failures(self):
        requests = [Request(str(i), (6,), 3) for i in range(3)]
        runtime = Runtime(OracleExecutor(lambda p, _: Readout((p[-1] + 1) % 7)), 3, 2)
        report = {"arms": {}}
        benchmark.run_correctness_case(runtime, requests, [(0, 1, 2)] * 3, (), 1, lambda: None, report)
        arm = report["arms"]["ar"]
        self.assertEqual(arm["max_forward_requests"], 2)
        self.assertTrue(arm["hf_ar_match"])
        self.assertFalse(arm["full_batch"])
        self.assertFalse(arm["strict_match"])

    def test_correctness_uses_full_matrix_methods_without_unlocking_timing(self):
        config = read_json(CONFIG)
        configured = config["speculative_methods"]
        self.assertEqual(benchmark.correctness_methods(configured), [
            *[method for method in configured if method != "packloop"], *benchmark.ADAPTIVE_PACKLOOP,
        ])
        with TemporaryDirectory(dir=ROOT) as temp:
            argv = [
                "benchmark", "--model", "ouro-1.4b", "--model-root", temp, "--a800-assets", temp,
                "--output", str(Path(temp) / "output.json"), "--workload", "historical", "--batch", "4",
                "--executor", "sglang_model_runner", "--loopfill-index", "indexed",
            ]
            for flags, error in (
                ([], "Formal --a800-assets timing requires --verified-correctness"),
                (["--correctness-only"], "Adaptive PackLoop requires calibration"),
                (["--correctness-only", "--cases", "1"], "A800 needs all historical cases"),
                (["--correctness-only", "--repeats", "5"], "requires a full frozen --a800-assets cell and one repeat"),
            ):
                with (patch.object(sys, "argv", [*argv, *flags]), redirect_stderr(StringIO()) as stderr,
                      self.assertRaises(SystemExit) as raised):
                    benchmark.main()
                self.assertEqual(raised.exception.code, 2)
                self.assertIn(error, stderr.getvalue())

    def test_formal_gate_checks_provenance_and_every_request_across_the_full_cell(self):
        records = {"a": ((6,), (0, 1, 2)), "b": ((3, 6), (0, 1, 2))}
        cases = [("a", "b"), ("b", "a")]
        setup = dict(methods=["wavefront"], batch=2, tokens=3, repeats=5, gpu_uuid="gpu-0",
                     packloop_adaptive=dict(calibration_sha256="abc", narrow_at=4),
                     code_sha256={"benchmark.py": "def"})
        runtime = Runtime(OracleExecutor(lambda p, _: Readout((p[-1] + 1) % 7)), 2, 64)
        report = dict(kind=acceptance.KIND, schema_version=acceptance.SCHEMA_VERSION, status="ok",
                      setup=acceptance.correctness_setup(setup), cases=[],
                      passed_cases_by_arm=dict(ar=2, wavefront=2))
        for case in cases:
            check = dict(samples=case, arms={})
            reqs = [Request(f"{key}/{i}", records[key][0], 3) for i, key in enumerate(case)]
            benchmark.run_correctness_case(runtime, reqs, [records[k][1] for k in case], setup["methods"],
                                           1, lambda: None, check)
            report["cases"].append(check)
        report = json.loads(json.dumps(report))
        acceptance.verify_correctness(report, setup, cases, records)

        for change, error in (
            (lambda r: r.update(status="mismatch"), "completed, passing"),
            (lambda r: r["setup"].update(gpu_uuid="other"), "gpu_uuid"),
            (lambda r: r["setup"]["packloop_adaptive"].update(narrow_at=8), "packloop_adaptive"),
            (lambda r: r["setup"]["code_sha256"].update({"benchmark.py": "other"}), "code_sha256"),
            (lambda r: r["cases"].pop(), "full frozen case list"),
            (lambda r: r["cases"].reverse(), "case order and membership"),
            (lambda r: r["cases"][0]["arms"].pop("wavefront"), "Incomplete arm coverage"),
            (lambda r: r["cases"][0]["arms"]["wavefront"].update(max_forward_requests=1), "full-batch/token"),
            (lambda r: r["cases"][0]["arms"]["wavefront"]["requests"][1].update(output_sha256="z"),
             "exact token evidence"),
        ):
            dirty = deepcopy(report)
            change(dirty)
            with self.assertRaisesRegex(ValueError, error):
                acceptance.verify_correctness(dirty, setup, cases, records)

    def test_formal_timing_retains_raw_pair_and_not_partial_speedup(self):
        req = Request("a", (6,), 4)
        runtime = Runtime(OracleExecutor(lambda p, _: Readout((p[-1] + 1) % 7)), 1, 64)
        record = run_pair(runtime, [req], [(0, 1, 2, 3)], "wavefront", 1, 1, lambda: None,
                          lambda: 12, lambda: None, require_full_batch=True, formal=True)
        self.assertTrue(record["strict_match"])
        self.assertEqual(record["order"], ("wavefront", "ar"))
        self.assertIsNone(record["strict_batch_speedup"])
        self.assertIsNone(record["strict_decode_speedup"])
        for arm in record["arms"].values():
            self.assertGreater(arm["batch_seconds"], 0)
            self.assertEqual(arm["requests"][0]["output_sha256"], digest((0, 1, 2, 3)))
            self.assertNotIn("token_ids", arm["requests"][0])
        self.assertEqual(benchmark.timing_implementations(["loopcache3", "packloop"]), {
            "loopcache3": "loopcache3", "packloop": "packloop_adaptive_packed",
        })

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

    def test_cyclic_uses_shared_pair_checks_and_does_not_publish_speedup(self):
        requests = [Request("a", (3, 6), 8), Request("b", (4, 1, 6), 8)]
        executor = OracleExecutor(lambda p, _: Readout((p[-1] + 1) % 7))
        runtime = Runtime(executor, 2, 16)
        targets = [tuple(i % 7 for i in range(8))] * 2
        options = benchmark.cyclic_options("loopcache3", "ouro-2.6b", 2, "matrix")
        from bench.recurrent.sglang_loopcache import run_cyclic_sglang

        def simulated(worker, requests, *, clock, max_rows, **cfg):
            self.assertIs(worker, executor)
            self.assertIs(clock, runtime.clock)
            self.assertEqual(max_rows, runtime.max_rows)
            self.assertEqual(cfg, options)
            return runtime.run(requests, benchmark.policy_for("ar", 2))

        with patch(f"{run_cyclic_sglang.__module__}.run_cyclic_sglang", side_effect=simulated):
            record = run_pair(runtime, requests, targets, "loopcache3", 2, 1, lambda: None,
                              lambda: 0, lambda: None, cyclic=options, require_full_batch=True)
        self.assertTrue(record["strict_match"])
        self.assertEqual(record["arms"]["loopcache3"]["max_forward_requests"], 2)
        self.assertIsNone(record["strict_batch_speedup"])
        self.assertIsNone(record["strict_decode_speedup"])
        self.assertNotIn("loopcache3", benchmark.MATRIX_READY_METHODS)

    def test_cyclic_profiles_keep_paper_study_separate_from_tuned_defaults(self):
        tuned = benchmark.cyclic_options("loopcache3", "huginn-3.5b", 16, "upstream-tuned")
        study = benchmark.cyclic_options("loopcache3", "huginn-3.5b", 16, "matrix")
        self.assertEqual((tuned["draft_depth"], tuned["policy"], tuned["draft_gates"]),
                         (4, "cost", ((1, 1),)))
        self.assertEqual((study["draft_depth"], study["policy"], study["draft_gates"]),
                         (16, "confidence", ((1, 1), (1, 1))))
        self.assertEqual(benchmark.cyclic_options("loopcache3", "ouro-2.6b", 2,
                                                "upstream-tuned")["draft_gates"], ((0, 1), (0, 2)))

    def test_adaptive_packloop_records_real_pass_samples_only_for_its_arm(self):
        requests = [Request("a", (3, 6), 12), Request("b", (4, 1, 6), 12)]
        executor = OracleExecutor(lambda p, _: Readout((p[-1] + 1) % 7))
        executor.pass_timer = None
        executor.device = "test"
        runtime = Runtime(executor, 2, 64)
        timer = SimpleNamespace(completed=lambda: (0.001,), dropped=0)
        costs = {
            "packed": lambda contexts, width: (0.001, 0.0001),
            "split": lambda contexts, width: (0.00001, 0.001),
        }
        with patch("bench.recurrent.packloop_timing.CudaPassTimer.for_device", return_value=timer):
            record = run_pair(runtime, requests, [tuple(i % 7 for i in range(12))] * 2,
                              "packloop_adaptive_packed", 1, 0, lambda: None, lambda: 0, lambda: None,
                              packloop=dict(costs=costs, narrow_at=2), require_full_batch=True)
            split = run_pair(runtime, requests, [tuple(i % 7 for i in range(12))] * 2,
                             "packloop_adaptive_split", 1, 0, lambda: None, lambda: 0, lambda: None,
                             packloop=dict(costs=costs, narrow_at=2), require_full_batch=True)
        self.assertTrue(record["strict_match"])
        self.assertIsNone(record["strict_batch_speedup"])
        self.assertIsNone(executor.pass_timer)
        self.assertNotIn("packloop_admission", record["arms"]["ar"])
        trace = record["arms"]["packloop_adaptive_packed"]["packloop_admission"]["decisions"]
        self.assertEqual((trace[0]["active_requests"], trace[0]["width"], trace[0]["mean_pass_seconds"]),
                         (2, 3, None))
        self.assertEqual(trace[1]["mean_pass_seconds"], 0.001)
        self.assertFalse(trace[1]["pipeline"])
        split_trace = split["arms"]["packloop_adaptive_split"]["packloop_admission"]["decisions"]
        self.assertTrue(split["strict_match"])
        self.assertTrue(split_trace[1]["pipeline"])

    def test_frozen_history_rejects_id_and_prompt_leaks(self):
        test = {"test": ((1, 2), (3,))}
        for train in ({"test": ((3,), (4,))}, {"other": ((1, 2), (7,))}):
            with self.assertRaisesRegex(ValueError, "overlaps"):
                frozen_outputs(test, train)
        self.assertEqual(frozen_outputs(test, {"other": ((2, 1), (4, 5))}), ((4, 5),))

    def test_frozen_history_cli_hashes_reference_before_loading_cuda(self):
        with TemporaryDirectory() as temp:
            holdout = Path(temp) / "frozen.jsonl"
            holdout.write_text("example\n")
            argv = [
                "benchmark", "--model", "ouro-1.4b", "--model-root", temp,
                "--reference", str(Path(temp) / "test.jsonl"), "--output", "results/frozen-cli-test.json",
                "--workload", "historical", "--batch", "1", "--methods", "loopfill",
                "--loopfill-history", "frozen", "--loopfill-frozen-reference", str(holdout),
            ]
            with (patch.object(sys, "argv", argv),
                  patch.dict(sys.modules, torch=SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: 0))),
                  patch.object(benchmark, "read_json", return_value={"weights_verified": True, "manifest_sha256": "test"}),
                  patch.object(benchmark, "load_reference", side_effect=[
                      {"test": ((1,), (2,))}, {"holdout": ((3,), (4,))},
                  ]),
                  patch.object(benchmark, "sha256_file", wraps=sha256_file) as hashed,
                  self.assertRaisesRegex(ValueError, "Pin a single GPU")):
                benchmark.main()
            hashed.assert_called_once_with(holdout)

    def test_recorded_draft_depths_distinguish_actual_vs_global_setting(self):
        methods = ("loopspec", "loopspec_dual", "loopfill", "packloop_fixed_packed", "loopcache1")
        for depth, primary, secondary, fill, pack in ((4, 1, 2, (1, 2), (1, 2, 3)),
                                                       (32, 8, 16, (4, 8), (8,))):
            for draft in (primary, secondary):
                prefs = benchmark.method_prefills(methods, draft, depth, 128)
                self.assertEqual({m: p.draft_depths for m, p in prefs.items()}, dict(
                    loopspec=(draft,), loopspec_dual=(primary, secondary), loopfill=fill,
                    packloop_fixed_packed=pack, loopcache1=tuple(range(draft, depth)),
                ))
                self.assertEqual(prefs["loopcache1"].stored_readout_depths, (depth,))
                self.assertEqual(prefs["loopfill"].stored_readout_depths, (*fill, depth))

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
