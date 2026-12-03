from copy import deepcopy
from csv import DictReader
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from bench.common import MODELS, ROOT, digest, read_json, write_json
from bench.recurrent import paired64
from bench.recurrent.benchmark import measure_fixed_arm, measure_shared_slot, timing_implementations
from bench.recurrent.matrix import CONFIG, OURO_DEPTH, sha256_file
from bench.recurrent.runtime import Runtime
from scripts.audit_shared_a800 import A800
from scripts.audit_single_pass_a800 import (
    STAGE, compact_huginn_calibration_prechecks, coverage, performance_csv, status_csv, verify_cell,
    verify_draft_cli_retry,
)
from scripts.run_shared_a800_cell import run_steps

from test_recurrent_runtime import OracleExecutor


class SinglePassAuditTests(TestCase):
    model = "ouro-1.4b"
    gpu = "abcd"

    def setUp(self):
        temp = TemporaryDirectory(dir=ROOT)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.cell = self.root / "sealed"
        self.timing_path = self.cell / "single-pass.json.gz"
        self.matrix_sha = digest("matrix")
        model_root = self.root / "models" / MODELS[self.model]
        model_manifest = digest("weights")
        write_json(model_root / "benchmark_manifest.json", dict(weights_verified=True, manifest_sha256=model_manifest))
        datasets = ["gsm8k", "math500", "humaneval"]
        inputs = self.root / "inputs.json"
        write_json(inputs, dict(records=[
            dict(id=f"{dataset}:0", dataset=dataset, index=0, input_ids_by_model={self.model: [i + 7]},
                 input_sha256_by_model={self.model: digest([i + 7])})
            for i, dataset in enumerate(datasets)
        ]))
        self.config = dict(
            comparison="shared_ar", datasets=datasets, batch_sizes=[1, 2], tokens=4,
            canonical=dict(path=inputs.name, sha256=sha256_file(inputs)), speculative_methods=["wavefront", "loopspec"],
            models={self.model: dict(draft_depths=[1], dtype="float16")},
        )
        self.records, cases = paired64.load_cases(self.config, self.root, None, self.model, "historical", 2)
        self.slots = paired64.execution_slots(cases, datasets)
        self.methods = timing_implementations(self.config["speculative_methods"])
        code = {k: digest(k) for k in ("benchmark.py", "sglang_compat.py")}
        engine = Runtime(OracleExecutor(), 2, 16)

        def measure(requests, arm, *, mismatch=False):
            packet, sequences = measure_fixed_arm(
                engine, requests, None, arm, 1, lambda: None, lambda: 0, lambda: None,
                require_full_batch=True, formal=True, shared_ar_only=True,
            )
            if mismatch and arm == "wavefront":
                sequences[1] = [sequences[1][0] + 1, *sequences[1][1:]]
                packet["requests"][1]["output_sha256"] = digest(sequences[1])
            return packet, sequences

        rows = [measure_shared_slot(case, i, self.methods, self.records, 4, measure)
                for i, case in enumerate(self.slots)]
        self.mismatched_slot = measure_shared_slot(
            self.slots[0], 0, self.methods, self.records, 4,
            lambda requests, arm: measure(requests, arm, mismatch=True),
        )
        cal_sha, width_sha = digest("calibration"), digest("width")
        self.setup = dict(
            model=self.model, draft=1, workload="historical", batch=2, mode="single_pass", methods=list(self.methods),
            method_implementations=self.methods, matrix_sha256=self.matrix_sha, comparison="shared_ar",
            canonical=self.config["canonical"], tokens=4, cases_sha256=digest(cases), case_count=len(cases),
            timing_slots_sha256=digest(self.slots), timed_cases=len(self.slots), max_timed_cases=paired64.MAX_CASES,
            seed=paired64.SEED, context=paired64.CONTEXT, target_depth=OURO_DEPTH, initial_state=None,
            backend="shared_eager_sglang_model_runner", reference_role="same_gpu_sglang_ar",
            correctness_scope="timed_slots", warmup_tokens_per_arm=4, audit_target_logits=False, gpu=A800,
            dtype="float16", model_manifest_sha256=model_manifest, code_sha256=code, git_commit=digest("commit")[:40],
            gpu_uuid=self.gpu, cuda_visible_devices=f"GPU-{self.gpu}", native_packloop_attention=True,
            arena=dict(layout="rectangular", shared_prompt_kv=False), runtime={"torch": "test"},
            packloop_adaptive=dict(calibration_sha256=cal_sha, width_sweep_sha256=width_sha),
        )
        cal, width = self.root / "calibration.json", self.root / "width.json"
        self.manifest = dict(
            gpu_uuid=f"GPU-{self.gpu}", code_sha256=code, matrix_sha256=self.matrix_sha,
            git_commit=self.setup["git_commit"],
            inputs={str(inputs): self.config["canonical"]["sha256"], str(cal): cal_sha, str(width): width_sha},
            steps=[[STAGE, "bench.recurrent.benchmark", [
                "--a800-paired64", "--a800-assets", str(self.root), "--model", self.model, "--draft", "1",
                "--workload", "historical", "--batch", "2",
                "--native-packloop-attention", "--packloop-calibration", str(cal), "--packloop-width-sweep", str(width),
            ]]],
        )
        self.timing = dict(kind=paired64.PROTOCOL, schema_version=2, status="ok", setup=self.setup, cases=rows,
                           summary=self.summarize(rows))

    def summarize(self, cases):
        return paired64.summarize(cases, self.slots, self.records, 4, list(self.methods), share_prompt_kv=False)

    def seal(self, timing=None, **overrides):
        timing = self.timing if timing is None else timing
        write_json(self.timing_path, timing)
        timing_sha = sha256_file(self.timing_path)
        if timing["status"] == "ok":
            status = dict(status="ok", stage=None, completed=[dict(name=STAGE, sha256=timing_sha)])
        else:
            status = dict(status="mismatch", stage=STAGE, completed=[], artifact_sha256=timing_sha)
        write_json(self.cell / "pipeline.json", dict(status, manifest=self.manifest) | overrides)

    def verify(self):
        return verify_cell(self.config, self.root, None, self.cell, matrix_sha=self.matrix_sha, profile="native-packloop")

    def coverage(self, *dirs):
        return coverage(self.config, self.root, None, dirs, matrix_sha=self.matrix_sha, profile="native-packloop")

    def test_capacity_precheck_only_marks_missing_cells_with_infeasible_calibration(self):
        model = "huginn-3.5b"
        shape = dict(n_layers_in_prelude=2, n_layers_in_recurrent_block=4, n_layers_in_coda=2,
                     num_key_value_heads=55, head_dim=96)
        write_json(self.root / "models" / MODELS[model] / "config.json", shape)
        cells = [
            dict(model=model, draft=8, workload="independent", batch=batch, status=status)
            for batch, status in [(16, "missing"), (64, "missing"), (64, "accepted"), (64, "cuda_oom")]
        ]
        with (patch("scripts.audit_single_pass_a800.query_gpu", return_value=("GPU-test", 0, 0)),
              patch("scripts.audit_single_pass_a800.query_gpu_capacity", return_value=80 * 2**30),
              patch.object(paired64, "load_cases", return_value=({"prompt": ([0] * 491, None)}, [])) as inputs):
            compact_huginn_calibration_prechecks(dict(tokens=128), self.root, self.root / "cohort.json", cells, 6)
        self.assertEqual(inputs.call_count, 1)
        self.assertEqual([row["status"] for row in cells],
                         ["missing", "kv_capacity_precheck", "accepted", "cuda_oom"])
        self.assertEqual(cells[1]["calibration_context"], 618)
        self.assertIs(cells[1]["inference_measured"], False)
        self.assertIn("104.02 GiB", cells[1]["signal"])
        self.assertEqual(len(performance_csv(dict(cells=[cells[1]])).splitlines()), 1)

    def test_recomputes_one_sealed_cell_and_separates_missing(self):
        self.seal()
        cell = self.verify()
        self.assertEqual((cell["status"], cell["summary"]["ar_executions"]), ("accepted", 3))
        report = self.coverage(self.cell)
        self.assertEqual((report["expected_cells"], report["sealed_cells"], report["accepted_method_cells"]), (4, 1, 2))
        self.assertEqual(len(performance_csv(report).splitlines()), 3)
        with self.assertRaisesRegex(ValueError, "exactly one"):
            self.coverage(self.cell, self.cell)

    def test_refuses_unsealed_mismatched_gpu_and_wrong_frozen_hash(self):
        self.seal(status="running")
        with self.assertRaisesRegex(ValueError, "does not seal"):
            self.verify()
        self.seal(manifest=dict(self.manifest, gpu_uuid="GPU-other"))
        with self.assertRaisesRegex(ValueError, "identity"):
            self.verify()
        manifest = deepcopy(self.manifest)
        manifest["inputs"][str(self.root / "inputs.json")] = digest("independent input swap")
        self.seal(manifest=manifest)
        with self.assertRaisesRegex(ValueError, "frozen input digest"):
            self.verify()
        self.seal()
        timing = read_json(self.timing_path)
        write_json(self.timing_path, dict(timing, status="mismatch"))
        with self.assertRaisesRegex(ValueError, "Receipt digest"):
            self.verify()

    def test_valid_receipt_does_not_authorize_forged_speedup_or_mismatched_method(self):
        wrong = deepcopy(self.timing)
        wrong["summary"]["methods"]["wavefront"]["speedup"]["tokens_per_second"] = 99.0
        self.seal(wrong)
        with self.assertRaisesRegex(ValueError, "Recomputed timings"):
            self.verify()
        method = wrong["cases"][0]["arms"]["wavefront"]
        method["requests"][0]["output_sha256"] = digest("different output")
        wrong["cases"][0]["first_shared_ar_difference"]["wavefront"][0] = 0
        wrong["cases"][0].pop("mismatch_witnesses")
        wrong.update(status="mismatch", summary=self.summarize(wrong["cases"]))
        self.seal(wrong)
        report = self.coverage(self.cell)
        self.assertEqual((report["accepted_cells"], report["sealed_cells"], report["accepted_method_cells"]), (0, 1, 1))
        self.assertNotIn("wavefront", performance_csv(report))
        self.assertIn("loopspec", performance_csv(report))

    def test_worklist_exports_verified_tokens_and_preserves_reading_old_receipts(self):
        self.timing["cases"][0] = self.mismatched_slot
        self.timing.update(status="mismatch", summary=self.summarize(self.timing["cases"]))
        self.timing["setup"]["mismatch_witness_schema"] = paired64.WITNESS_SCHEMA
        self.seal()

        def collect():
            worklist = []
            coverage(self.config, self.root, None, [self.cell], matrix_sha=self.matrix_sha,
                     profile="native-packloop", worklist=worklist)
            cell, = worklist
            self.assertEqual(cell["timing_sha256"], sha256_file(self.timing_path))
            slot, = cell["slots"]
            return slot

        self.assertEqual(collect()["input_sha256"], [
            digest(self.records[key][0]) for key in self.slots[0]
        ])
        self.assertEqual(collect()["witnesses"][0]["lane"], 1)
        self.timing["cases"][0].pop("mismatch_witnesses")
        self.seal()
        with self.assertRaisesRegex(ValueError, "lacks its mismatch witness"):
            collect()
        self.timing["setup"].pop("mismatch_witness_schema")
        self.seal()
        self.assertIsNone(collect()["witnesses"])

    def test_oom_receipt_is_explicit_and_never_exports_a_speedup(self):
        self.cell.mkdir()
        log = self.cell / f"{STAGE}.log"

        def fail(name, command):
            log.write_text("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2 GiB.\n")
            (self.cell / f"{STAGE}.json.gz").write_bytes(b"interrupted output")
            return 1

        self.assertEqual(run_steps(self.cell, self.manifest["steps"], self.manifest, fail), 1)

        def result():
            return coverage(self.config, self.root, None, [], matrix_sha=self.matrix_sha,
                            profile="native-packloop", failed_directories=[self.cell])

        report = result()
        self.assertEqual((report["accepted_cells"], report["sealed_cells"]), (0, 0))
        self.assertIn("cuda_oom,single-pass,cuda_oom,torch.OutOfMemoryError:", status_csv(report))
        self.assertEqual(len(performance_csv(report).splitlines()), 1)
        log.write_text("RuntimeError: unrelated\n")
        with self.assertRaisesRegex(ValueError, "Memory failure evidence changed"):
            result()

    def test_calibration_retry_preserves_original_failure_without_counting_it_twice(self):
        original = self.root / "original"
        old = deepcopy(self.manifest)
        current = self.manifest
        for directory, manifest, memory in ((original, old, []), (self.cell, current, [
            "--sglang-memory-fraction", "0.92",
        ])):
            _, _, timing_options = manifest["steps"][0]
            calibration = "--packloop-calibration"
            manifest["inputs"].pop(timing_options[timing_options.index(calibration) + 1])
            timing_options[timing_options.index(calibration) + 1] = str(directory / "calibration.json")
            timing_options.extend(memory)
            manifest["steps"].insert(0, ["calibration", "bench.recurrent.packloop_calibrate", [
                "--batches", "1", "2", "--contexts", "8", "64", *memory,
            ]])
        original.mkdir()

        def fail(name, command):
            self.assertEqual(name, "calibration")
            (original / "calibration.log").write_text(
                "[rank0]: ValueError: SGLang KV pool is too small: need 10 slots, have 9 available\n"
            )
            return 1

        self.assertEqual(run_steps(original, old["steps"], old, fail), 1)
        calibration = self.cell / "calibration.json"
        write_json(calibration, {"test": "calibration"})
        cal_sha = sha256_file(calibration)
        self.setup["packloop_adaptive"]["calibration_sha256"] = cal_sha
        self.setup["arena"]["sglang_memory_fraction"] = 0.92
        self.seal()
        receipt = self.cell / "pipeline.json"
        state = read_json(receipt)
        state["completed"].insert(0, dict(name="calibration", sha256=cal_sha))
        write_json(receipt, state)

        def result(**options):
            return coverage(self.config, self.root, None, [], matrix_sha=self.matrix_sha,
                            profile="native-packloop", calibration_retries=[(original, self.cell)], **options)

        report = result()
        row, = [row for row in report["cells"] if row["status"] == "accepted"]
        self.assertEqual(report["sealed_cells"], 1)
        self.assertEqual(len(performance_csv(report).splitlines()), 3)
        prior = row["original_calibration_failure"]
        self.assertEqual(prior["failure_kind"], "kv_capacity_rejected")
        self.assertEqual(prior["receipt_sha256"], sha256_file(original / "pipeline.json"))
        with self.assertRaisesRegex(ValueError, "exactly one outcome"):
            result(failed_directories=[original])

        legacy = read_json(original / "pipeline.json")
        explicit = legacy["failure"]
        legacy["failure"] = {"kind": "stage_error"}
        write_json(original / "pipeline.json", legacy)
        evidence = dict(path=str(original), receipt_sha256=sha256_file(original / "pipeline.json"),
                        stage="calibration", failure=explicit)
        archived = coverage(self.config, self.root, None, [], matrix_sha=self.matrix_sha, profile="native-packloop",
                            failed_directories=[original], legacy_signals=[evidence])
        failure_row, = [row for row in DictReader(status_csv(archived).splitlines())
                        if row["status"] == "kv_capacity_rejected"]
        self.assertEqual(failure_row["signal"], explicit["signal"])
        self.assertEqual(len(performance_csv(archived).splitlines()), 1)
        combined = result(legacy_signals=[evidence])
        row, = [row for row in combined["cells"] if row["status"] == "accepted"]
        self.assertEqual(row["original_calibration_failure"]["archived_calibration_failure"], explicit)
        with self.assertRaisesRegex(ValueError, "does not match the failed calibration"):
            result(legacy_signals=[dict(evidence, receipt_sha256=digest("different"))])
        with self.assertRaisesRegex(ValueError, "Memory failure evidence changed"):
            result(legacy_signals=[dict(evidence, failure=dict(explicit, log_sha256=digest("another log")))])

        state["manifest"]["gpu_uuid"] = "GPU-other"
        write_json(receipt, state)
        with self.assertRaisesRegex(ValueError, "changed the GPU"):
            result()
        state["manifest"]["gpu_uuid"] = current["gpu_uuid"]
        state["manifest"]["steps"][0][2][4] = "128"
        write_json(receipt, state)
        with self.assertRaisesRegex(ValueError, "changed calibration arguments"):
            result()
        (original / f"{STAGE}.log").touch()
        with self.assertRaisesRegex(ValueError, "no original timed stage"):
            result()

    def test_draft_cli_retry_requires_the_original_parser_error_and_identical_tuning(self):
        original = self.root / "original"
        original.mkdir()
        calibration = original / "calibration.json"
        write_json(calibration, {"status": "ok"})
        old = deepcopy(self.manifest)
        _, _, options = old["steps"][0]
        for flag, value in (("--model", "huginn-3.5b"), ("--draft", "4"),
                            ("--packloop-calibration", str(calibration))):
            options[options.index(flag) + 1] = value
        old["inputs"] = {str(CONFIG): sha256_file(CONFIG)}
        new = dict(deepcopy(old), git_commit="corrected")
        new["inputs"][str(calibration)] = sha256_file(calibration)
        old["steps"].insert(0, ["calibration", "bench.recurrent.packloop_calibrate", []])
        write_json(original / "pipeline.json", dict(manifest=old, status="failed", stage=STAGE, exit_code=2,
                   completed=[dict(name="calibration", sha256=sha256_file(calibration))]))
        write_json(self.cell / "pipeline.json", dict(manifest=new, status="ok", completed=[]))
        log = original / f"{STAGE}.log"
        log.write_text("benchmark.py: error: argument --draft: invalid choice: 4 (choose from 1, 2, 8, 16)\n")

        def verify():
            return verify_draft_cli_retry(read_json(CONFIG), original, self.cell, matrix_sha=self.matrix_sha,
                                          profile="native-packloop", plan=None)

        prior, status, receipt = verify()
        self.assertEqual((prior["failure_kind"], status), ("draft_cli_rejected", "ok"))
        self.assertEqual(prior["log_sha256"], sha256_file(log))
        self.assertEqual(receipt, sha256_file(self.cell / "pipeline.json"))
        bad = deepcopy(new)
        bad["inputs"][str(calibration)] = digest("different tuning")
        write_json(self.cell / "pipeline.json", dict(manifest=bad, status="ok", completed=[]))
        with self.assertRaisesRegex(ValueError, "frozen inputs or sealed tuning"):
            verify()
        write_json(self.cell / "pipeline.json", dict(manifest=new, status="ok", completed=[]))
        (original / f"{STAGE}.json.gz").touch()
        with self.assertRaisesRegex(ValueError, "without timings"):
            verify()

    def test_runtime_admission_retry_retains_the_cli_and_allocator_failures(self):
        parser_attempt, admission, replacement = (self.root / name for name in ("parser", "admission", "retry"))
        manifest = deepcopy(self.manifest)
        _, _, options = manifest["steps"][0]
        for flag, value in (("--model", "huginn-3.5b"), ("--draft", "4"),
                            ("--workload", "independent"), ("--batch", "64")):
            options[options.index(flag) + 1] = value
        options.append("--huginn-compact-kv")
        manifest["inputs"] = {str(CONFIG): sha256_file(CONFIG)}
        corrected = dict(deepcopy(manifest), git_commit=digest("fixed parser")[:40])
        final = deepcopy(corrected)
        final["steps"][0][2].extend(("--sglang-memory-fraction", "0.92"))

        def failed(directory, receipt, log_text, code):
            directory.mkdir()

            def worker(name, command):
                (directory / f"{STAGE}.log").write_text(log_text)
                return code

            self.assertEqual(run_steps(directory, receipt["steps"], receipt, worker), code)

        failed(parser_attempt, manifest,
               "benchmark.py: error: argument --draft: invalid choice: 4 (choose from 1, 2, 8, 16)\n", 2)
        failed(admission, corrected,
               '  File "huginn.py", line 1, in load_sglang_huginn\n'
               '  File "kv.py", line 1, in _resolve_memory_pool_config\n'
               '  File "kv.py", line 2, in check_kv_budget\n'
               "[rank0]: ValueError: Compact Huginn KV pool needs 61 bytes, have 47 profiled bytes\n", 1)
        failed(replacement, final, "torch.OutOfMemoryError: CUDA out of memory.\n", 1)

        def result(**kwargs):
            return coverage(read_json(CONFIG), self.root, None, [], matrix_sha=self.matrix_sha,
                            profile="native-packloop", draft_cli_retries=[(parser_attempt, admission)],
                            runtime_admission_retries=[(admission, replacement)], **kwargs)

        report = result()
        row, = [r for r in report["cells"] if r["status"] == "cuda_oom"]
        self.assertEqual(row["original_draft_cli_failure"]["failure_kind"], "draft_cli_rejected")
        self.assertEqual(row["original_runtime_admission_failure"]["failure_kind"], "kv_capacity_rejected")
        self.assertEqual(row["receipt_sha256"], sha256_file(replacement / "pipeline.json"))
        self.assertEqual(len(performance_csv(report).splitlines()), 1)
        with self.assertRaisesRegex(ValueError, "exactly one outcome"):
            result(failed_directories=[admission])

        replacement_receipt = replacement / "pipeline.json"
        payload = read_json(replacement_receipt)
        payload["manifest"]["steps"][0][2].extend(("--loopfill-nodes", "8"))
        write_json(replacement_receipt, payload)
        with self.assertRaisesRegex(ValueError, "must only raise"):
            result()
        payload["manifest"]["steps"][0][2][-2:] = []
        write_json(replacement_receipt, payload)
        (admission / f"{STAGE}.json.gz").touch()
        with self.assertRaisesRegex(ValueError, "without timings"):
            result()
