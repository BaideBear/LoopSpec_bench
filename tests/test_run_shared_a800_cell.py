from pathlib import Path
from copy import deepcopy
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from fcntl import LOCK_EX, LOCK_NB, flock
from io import StringIO
from itertools import product
import json
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from bench.common import MODELS, ROOT, digest, job_digest, read_json, write_json
from bench.recurrent import benchmark
from bench.recurrent.acceptance import KIND, SCHEMA_VERSION
from bench.recurrent.benchmark import correctness_methods, cyclic_options, method_prefills
from bench.recurrent.matrix import CONFIG, EXPANDED_REFERENCE_PROTOCOL, HUGINN_DEPTH, planned_cells, sha256_file
from bench.recurrent.packloop_calibration import LAYOUT_SCHEMA, calibration_rows
from scripts import run_shared_a800_cell as driver
from scripts.audit_shared_a800 import A800, PREFLIGHT
from scripts.run_shared_a800_cell import (
    BENCHMARK, CALIBRATE, SUMMARY, WIDTH, build_steps, lease_directory, run_steps,
    verify_ar_preflight, verify_execution_anchor, verify_independent_reference, verify_preflight_upstream,
)


class WorkerDraftTests(TestCase):
    def test_matrix_accepts_huginn_depth_four_and_applies_model_specific_limits(self):
        config = read_json(CONFIG)
        with TemporaryDirectory(dir=ROOT) as temp:
            args = ["benchmark", "--model-root", temp, "--a800-assets", temp, "--a800-paired64",
                    "--output", str(Path(temp) / "result.json.gz"), "--workload", "historical",
                    "--batch", "8", "--executor", "sglang_model_runner", "--loopfill-index", "indexed",
                    "--native-packloop-attention", "--deterministic", "--packloop-calibration", temp,
                    "--packloop-width-sweep", temp]
            with (patch.object(sys, "argv", [*args, "--model", "huginn-3.5b", "--draft", "4"]),
                  patch.object(benchmark, "read_json", side_effect=(config, RuntimeError("load manifest"))),
                  self.assertRaisesRegex(RuntimeError, "load manifest")):
                benchmark.main()
            for model, draft, message in (("ouro-1.4b", "4", "requires --draft from"),
                                          ("huginn-3.5b", "16", "requires the frozen full matrix")):
                with self.subTest(model=model, draft=draft):
                    errors = StringIO()
                    with (patch.object(sys, "argv", [*args, "--model", model, "--draft", draft]),
                          redirect_stderr(errors), self.assertRaises(SystemExit)):
                        benchmark.main()
                    self.assertIn(message, errors.getvalue())


class GPUAdmissionTests(TestCase):
    uuid = "GPU-test-card"

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.lock = Path(temp.name) / f".loopspec-cell-{self.uuid}.lock"
        self.enterContext(patch.object(driver, "GPU_LOCK_ROOT", self.lock.parent))
        self.now = 0
        self.sleeps = []
        self.probe = self.enterContext(patch.object(driver, "query_gpu", return_value=(self.uuid, 0, 0)))
        self.processes = self.enterContext(patch.object(driver.subprocess, "check_output", return_value=""))
        self.enterContext(patch.object(driver, "monotonic", side_effect=lambda: self.now))
        self.enterContext(patch.object(driver, "sleep", side_effect=self.sleep))

    def sleep(self, seconds):
        # A different open-file description must be able to claim the lock while this waiter sleeps.
        with self.lock.open("a") as stream:
            flock(stream, LOCK_EX | LOCK_NB)
        self.sleeps.append(seconds)
        self.now += seconds

    def test_retries_after_previous_gpu_work_drains_without_holding_a_lease(self):
        self.probe.side_effect = [(self.uuid, 10, 20), (self.uuid, 0, 0), (self.uuid, 0, 0)]
        with driver.lease_idle_gpu(6, wait_seconds=5) as (uuid, _):
            self.assertEqual(uuid, self.uuid)
            with self.lock.open("a") as stream, self.assertRaises(BlockingIOError):
                flock(stream, LOCK_EX | LOCK_NB)
        self.assertEqual(self.sleeps, [2])
        self.processes.assert_called_once_with(
            ["nvidia-smi", "-i", self.uuid, "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True,
        )

    def test_releases_lock_after_busy_confirmation_or_nonempty_process_list(self):
        self.probe.side_effect = [(self.uuid, 0, 0), (self.uuid, 0, 70), *[(self.uuid, 0, 0)] * 4]
        self.processes.side_effect = ["1234\n", ""]
        with driver.lease_idle_gpu(6, wait_seconds=7):
            self.assertEqual(self.sleeps, [2, 2])
        self.assertEqual(self.processes.call_count, 2)

    def test_busy_lock_without_wait_fails_without_querying_compute_processes(self):
        with self.lock.open("a") as stream:
            flock(stream, LOCK_EX | LOCK_NB)
            with self.assertRaisesRegex(ValueError, "already owns this physical GPU"):
                with driver.lease_idle_gpu(6):
                    self.fail("a competing worker was admitted")
        self.processes.assert_not_called()
        self.assertEqual(self.sleeps, [])

    def test_busy_device_stops_at_deadline_without_another_attempt(self):
        self.probe.return_value = self.uuid, 0, 1
        with self.assertRaisesRegex(ValueError, "GPU must be idle"):
            with driver.lease_idle_gpu(6, wait_seconds=3):
                self.fail("a busy GPU was admitted")
        self.assertEqual(self.sleeps, [2, 1])
        self.assertEqual(self.probe.call_count, 2)
        self.processes.assert_not_called()

    def test_one_mib_driver_reservation_requires_empty_processes_and_idle_recheck(self):
        self.probe.return_value = self.uuid, 1, 0
        with driver.lease_idle_gpu(4) as (uuid, _):
            self.assertEqual(uuid, self.uuid)
        self.assertEqual(self.probe.call_count, 2)
        self.processes.assert_called_once()
        self.processes.return_value = "3210\n"
        with self.assertRaisesRegex(ValueError, "GPU must be idle"):
            with driver.lease_idle_gpu(4):
                self.fail("an active process was admitted")
        for memory, utilization in ((2,0),(1,1),(0,1)):
            self.probe.return_value = self.uuid, memory, utilization
            with self.subTest(memory=memory,utilization=utilization), self.assertRaises(ValueError):
                with driver.lease_idle_gpu(4):
                    self.fail("a non-idle device was admitted")

    def test_uuid_change_is_not_a_retryable_admission_failure(self):
        for first in ((self.uuid, 0, 0), (self.uuid, 1, 0)):
            with self.subTest(first=first):
                self.probe.side_effect = [first, ("GPU-different-card", 0, 0)]
                with self.assertRaisesRegex(ValueError, "GPU identity changed"):
                    with driver.lease_idle_gpu(6, wait_seconds=5):
                        self.fail("the selected index was remapped")
        self.processes.assert_not_called()


class A800CellPipelineTests(TestCase):
    def args(self, directory, **overrides):
        return SimpleNamespace(**(dict(
            model="ouro-1.4b", draft=1, batch=8, workload="historical", profile="native-packloop",
            reference=None, assets=Path("/data0/benchmark"), directory=directory, calibration=None, width_sweep=None,
            preflight_only=False, huginn_backend_root=None, huginn_compact_kv=False,
            huginn_share_prompt_kv=False, sglang_memory_fraction=None, drift_collection=False,
        ) | overrides))

    def test_execution_anchor_uses_auditors_source_identity_and_explains_changed_files(self):
        source = {"benchmark.py": "1" * 64, "sglang_compat.py": "2" * 64, "a800_summary.py": "3" * 64}
        setup = dict(mode="correctness_only", model="ouro-1.4b", gpu=A800, matrix_sha256="matrix",
                     native_packloop_attention=True, code_sha256=source)
        proof = dict(kind=KIND, schema_version=SCHEMA_VERSION, status="ok", setup=setup)
        timing = dict(schema_version=2, status="ok", setup=dict(setup, mode="formal_paired_timing"))
        args = dict(model="ouro-1.4b", profile="native-packloop", matrix_sha="matrix")
        fingerprint = verify_execution_anchor(proof, source, **args)
        self.assertEqual(verify_execution_anchor(timing, dict(source, **{"a800_summary.py": "4" * 64}), **args),
                         fingerprint)
        with self.assertRaisesRegex(ValueError, "fingerprint differs.*runtime.py"):
            verify_execution_anchor(proof, dict(source, **{"runtime.py": "5" * 64}), **args)
        with self.assertRaisesRegex(ValueError, "fingerprint differs.*benchmark.py"):
            verify_execution_anchor(proof, dict(source, **{"benchmark.py": "6" * 64}), **args)
        for artifact, overloads in ((dict(proof, status="running"), {}), (proof, {"profile": "unified-decode"}),
                                    (proof, {"model": "ouro-2.6b"}), (proof, {"matrix_sha": "other"})):
            with self.subTest(overloads=overloads), self.assertRaisesRegex(ValueError, "Execution anchor must"):
                verify_execution_anchor(artifact, source, **(args | overloads))

    def test_directory_lease_survives_parent_close_while_child_holds_it(self):
        with TemporaryDirectory(dir=ROOT) as temp:
            out = Path(temp) / "result"
            child = None
            try:
                with lease_directory(out) as fd:
                    with self.assertRaisesRegex(ValueError, "owns this result directory"):
                        with lease_directory(out):
                            self.fail("concurrent writer acquired the directory")
                    child = subprocess.Popen(
                        [sys.executable, "-c", "import sys; sys.stdin.buffer.read(1)"],
                        stdin=subprocess.PIPE, pass_fds=(fd,),
                    )
                with self.assertRaisesRegex(ValueError, "owns this result directory"):
                    with lease_directory(out):
                        self.fail("orphaned child did not retain the directory lease")
            finally:
                if child is not None:
                    child.communicate(b"x", timeout=5)
            with lease_directory(out):
                self.assertFalse(list(out.iterdir()))

    def test_full_plan_has_ordered_gates_and_reuses_exact_artifact_paths(self):
        config = read_json(CONFIG)
        out = ROOT / "results" / "example"
        steps = build_steps(self.args(out), config)
        self.assertEqual([module for _, module, _ in steps],
                         [BENCHMARK, CALIBRATE, WIDTH, BENCHMARK, BENCHMARK, SUMMARY])
        self.assertNotIn("--packloop-calibration", steps[0][2])
        for name, _, options in steps[3:5]:
            self.assertIn(str(out / "calibration.json"), options)
            self.assertIn(str(out / "width.json"), options)
            self.assertIn("--native-packloop-attention", options)
            self.assertIn("--deterministic", options)
        self.assertIn(str(out / "correctness.json"), steps[4][2])
        self.assertIn(str(out / "timing.json.gz"), steps[5][2])
        reused = build_steps(self.args(out, width_sweep=Path("/archive/width.json"),
                                       calibration=Path("/archive/cal.json")), config)
        self.assertEqual([name for name, _, _ in reused], ["preflight", "correctness", "timing", "summary"])
        self.assertIn("/archive/cal.json", reused[1][2])
        self.assertIn("/archive/width.json", reused[1][2])

    def test_calibration_cap_changes_only_the_new_calibration_grid(self):
        config = read_json(CONFIG)
        args = self.args(ROOT, model="huginn-3.5b", draft=8, batch=32, huginn_backend_root=Path("/backend"),
                         width_sweep=Path("/archive/width.json"), huginn_compact_kv=True, drift_collection=True)
        old_steps = build_steps(args, config)
        args.calibration_context_cap = 618
        new_steps = build_steps(args, config)
        self.assertEqual(old_steps[1:], new_steps[1:])
        name, module, options = new_steps[0]
        self.assertEqual((name, module), ("calibration", CALIBRATE))
        start = options.index("--contexts")
        self.assertEqual(options[start + 1:options.index("--deterministic")], ["8", "64", "256", "576", "618"])
        self.assertEqual(options[options.index("--batches") + 1:start], ["1", "2", "4", "8", "16", "32"])
        driver.verify_calibration_context_cap(618, (26, 618))
        with self.assertRaisesRegex(ValueError, "does not cover frozen positions"):
            driver.verify_calibration_context_cap(617, (26, 618))
        for changes in (dict(width_sweep=None), dict(calibration=Path("/archive/cal.json")),
                        dict(calibration_context_cap=8), dict(calibration_context_cap=1057)):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "Calibration context cap"):
                build_steps(SimpleNamespace(**(vars(args) | changes)), config)

    def test_saved_width_defaults_to_a_frozen_context_cap_in_the_cli(self):
        opts = ["driver", "--assets", str(ROOT), "--model", "ouro-2.6b", "--workload", "historical",
                "--batch", "32", "--draft", "1", "--profile", "native-packloop", "--gpu", "5",
                "--width-sweep", str(ROOT / "width.json"), "--directory", str(ROOT / "unused-run"), "--dry-run",
                "--legacy-repeats"]
        prompts = {"short": ([0] * 32, None), "long": ([0] * 418, None)}
        cfg = read_json(CONFIG)
        for flags, expected in (([], ("8", "64", "256", "545")),
                                (["--calibration-context-cap", "576"], ("8", "64", "256", "576"))):
            output = StringIO()
            with (self.subTest(flags=flags), patch.object(sys, "argv", opts + flags),
                  patch.object(driver, "read_json", side_effect=[cfg, {"manifest_sha256": "checkpoint"}]),
                  patch.object(driver, "historical_records", return_value=(prompts, (2048, 0))),
                  patch.object(driver, "query_gpu", return_value=("GPU-test-card", 100, 99)),
                  patch.object(driver, "verify_packloop_inputs") as verify,
                  patch.object(driver, "lease_idle_gpu") as lease, redirect_stdout(output)):
                self.assertEqual(driver.main(), 0)
            verify.assert_called_once()
            self.assertEqual(verify.call_args.args[-1], (32, 545))
            lease.assert_not_called()
            commands = [shlex.split(line) for line in output.getvalue().splitlines()]
            calibration = next(row for row in commands if CALIBRATE in row)
            self.assertEqual(tuple(calibration[calibration.index("--contexts") + 1:
                                                calibration.index("--deterministic")]), expected)
            self.assertTrue(all("--contexts" not in row for row in commands if row is not calibration))

    def test_default_cli_plans_only_one_sglang_ar_per_case(self):
        opts = ["driver", "--assets", str(ROOT), "--model", "ouro-1.4b", "--workload", "historical",
                "--batch", "4", "--draft", "1", "--profile", "native-packloop", "--gpu", "5",
                "--calibration", str(ROOT / "calibration.json"), "--width-sweep", str(ROOT / "width.json"),
                "--directory", str(ROOT / "unused-run"), "--dry-run"]
        plans = []
        for flags in ([], ["--single-pass"]):
            output = StringIO()
            with (patch.object(sys, "argv", opts + flags),
                  patch.object(driver.paired64, "load_cases", return_value=({"a": ([0] * 32, None)}, [])),
                  patch.object(driver, "historical_records") as legacy,
                  patch.object(driver, "query_gpu", return_value=("GPU-test-card", 100, 99)),
                  patch.object(driver, "verify_packloop_inputs"), redirect_stdout(output)):
                self.assertEqual(driver.main(), 0)
            legacy.assert_not_called()
            plans.append(output.getvalue())
        self.assertEqual(plans[0], plans[1])
        [command] = [shlex.split(line) for line in plans[0].splitlines()]
        self.assertIn("--a800-paired64", command)
        self.assertTrue(command[-1].endswith("/single-pass.json.gz"))
        self.assertFalse({"--reference", "--a800-ar-preflight", "--verified-correctness"} & set(command))

    def test_independent_cap_checks_frozen_prompt_bounds_before_gpu_admission(self):
        options = ["driver", "--assets", str(ROOT), "--model", "huginn-3.5b", "--workload", "independent",
                   "--batch", "32", "--draft", "8", "--profile", "native-packloop", "--gpu", "6",
                   "--width-sweep", str(ROOT / "width.json"), "--reference", str(ROOT / "hf.jsonl"),
                   "--huginn-backend-root", str(ROOT / "backend"), "--huginn-compact-kv", "--drift-collection",
                   "--calibration-context-cap", "617", "--directory", str(ROOT / "unused-run"), "--dry-run"]
        with (patch.object(sys, "argv", options),
              patch.object(driver, "verify_independent_reference", return_value=({}, (26, 618))) as verify,
              patch.object(driver, "query_gpu") as gpu,
              patch.object(driver, "lease_directory") as directory,
              self.assertRaises(SystemExit) as error):
            driver.main()
        self.assertEqual(error.exception.code, 2)
        self.assertTrue(verify.call_args.kwargs["include_bounds"])
        gpu.assert_not_called()
        directory.assert_not_called()

    def test_generated_huginn_calibration_uses_real_attention_geometry(self):
        shape = dict(n_layers_in_prelude=2, n_layers_in_recurrent_block=4, n_layers_in_coda=2,
                     num_key_value_heads=55, head_dim=96)
        payload = lambda slots: (slots + 1) * 55 * 96 * 4
        capacity = 64 * (618 + 8)
        compact = 4 * payload(32 * capacity) + 4 * payload(capacity)
        rectangular = 8 * payload(32 * capacity)
        for layout, expected in [(True, compact), (False, rectangular)]:
            self.assertEqual(driver.huginn_calibration_kv_bytes(64, 618, compact=layout, shape=shape), expected)
        with self.assertRaisesRegex(ValueError, "physical Huginn attention geometry"):
            driver.huginn_calibration_kv_bytes(64, 618, compact=True, shape=dict(shape, head_dim=64))
        with patch.object(driver.subprocess, "check_output", return_value="GPU-control, 81920\n") as smi:
            self.assertEqual(driver.query_gpu_capacity("GPU-control"), 80 * 1024 ** 3)
            self.assertEqual(smi.call_args.args[0][1:4], ["-i", "GPU-control", "--query-gpu=uuid,memory.total"])
            with self.assertRaisesRegex(ValueError, "does not match"):
                driver.query_gpu_capacity("GPU-other")

    def test_impossible_calibration_rejected_without_allocating_a_run(self):
        argv = ["driver", "--assets", str(ROOT), "--model", "huginn-3.5b", "--workload", "independent",
                "--batch", "64", "--draft", "8", "--profile", "native-packloop", "--gpu", "6",
                "--width-sweep", str(ROOT / "width.json"), "--reference", str(ROOT / "hf.jsonl"),
                "--huginn-backend-root", str(ROOT / "backend"), "--huginn-compact-kv", "--drift-collection",
                "--calibration-context-cap", "618", "--directory", str(ROOT / "unused-run")]
        shape = dict(n_layers_in_prelude=2, n_layers_in_recurrent_block=4, n_layers_in_coda=2,
                     num_key_value_heads=55, head_dim=96)
        for extra in ([], ["--dry-run"]):
            with (self.subTest(extra=extra), patch.object(sys, "argv", argv + extra),
                  patch.object(driver, "read_json", side_effect=lambda p: shape if p.name == "config.json"
                               else read_json(p)),
                  patch.object(driver, "verify_independent_reference", return_value=({}, (26, 618))),
                  patch.object(driver, "query_gpu", return_value=("GPU-test-card", 0, 0)),
                  patch.object(driver, "query_gpu_capacity", return_value=80 * 1024 ** 3) as capacity,
                  patch.object(driver, "verify_packloop_inputs") as inputs,
                  patch.object(driver, "lease_directory") as directory,
                  patch.object(driver, "lease_idle_gpu") as gpu,
                  self.assertRaises(SystemExit) as error):
                driver.main()
            self.assertEqual(error.exception.code, 2)
            capacity.assert_called_once_with("GPU-test-card")
            inputs.assert_not_called()
            directory.assert_not_called()
            gpu.assert_not_called()

    def test_huginn_budget_check_does_not_reject_a_feasible_kv_lower_bound(self):
        args = self.args(ROOT, model="huginn-3.5b", draft=8, batch=32,
                         calibration_context_cap=618, width_sweep=Path("/archive/width.json"), huginn_compact_kv=True)
        shape = dict(n_layers_in_prelude=2, n_layers_in_recurrent_block=4, n_layers_in_coda=2,
                     num_key_value_heads=55, head_dim=96)
        with (patch.object(driver, "read_json", return_value=shape),
              patch.object(driver, "query_gpu_capacity", return_value=80 * 1024 ** 3)):
            driver.verify_generated_huginn_calibration_budget(args, read_json(CONFIG), "GPU-test-card")

    def test_drift_collection_cannot_be_published_as_strict(self):
        from bench.recurrent.a800_summary import require_formal_timing

        config = read_json(CONFIG)
        out = ROOT / "results" / "example"
        args = self.args(out, calibration=Path("/archive/cal.json"), width_sweep=Path("/archive/width.json"))
        args.drift_collection = True
        [(name, module, options)] = build_steps(args, config)
        self.assertEqual((name, module), ("drift-timing", BENCHMARK))
        self.assertIn("--a800-drift-collection", options)
        self.assertNotIn("--verified-correctness", options)
        with self.assertRaisesRegex(ValueError, "formal shared-AR"):
            require_formal_timing({"schema_version": 2, "status": "ok",
                                   "setup": {"mode": "numeric_drift_collection", "comparison": "shared_ar"}}, None)
        args.preflight_only = True
        with self.assertRaises(ValueError):
            build_steps(args, config)

    def test_independent_reference_checks_frozen_inputs_and_historical_output(self):
        model = "ouro-1.4b"
        with TemporaryDirectory(dir=ROOT) as temp:
            root = Path(temp)
            reference = root / "independent.jsonl"
            samples = root / "samples.json"
            write_json(root / "models/Ouro-1.4B/benchmark_manifest.json",
                       dict(weights_verified=True, manifest_sha256="ckpt"))
            historical = {"gsm8k:0": ((7, 8), (10, 11))}
            prompts = ((7, 8), (9,))
            write_json(samples, {"records": [
                dict(id=f"gsm8k:{i}", input_ids_by_model={model: p}, input_sha256_by_model={model: digest(p)})
                for i, p in enumerate(prompts)
            ]})
            config = dict(models={model: {"dtype": "float16"}}, tokens=2, datasets=["gsm8k"],
                          independent_samples_per_dataset=2, independent_cohort_sha256=sha256_file(samples))
            job_path = reference.with_suffix(".job.json")
            job = dict(id="expanded", reference_protocol=EXPANDED_REFERENCE_PROTOCOL, model=model,
                       method="reference", mode="greedy", dtype="float16", max_new_tokens=2, batch_size=1,
                       fixed_tokens=True, total_depth=4, max_context_tokens=32, seed=72, samples=str(samples),
                       datasets=["gsm8k"], samples_per_dataset=2, canonical_input_ids=True,
                       expected_samples_sha256=config["independent_cohort_sha256"],
                       expected_model_manifest_sha256="ckpt")
            write_json(job_path, dict(job, config_hash=job_digest(job)))
            entries = [dict(model=model, model_manifest_sha256="ckpt", method="reference", mode="greedy",
                            reference_only=True, batch_size=1, job_id="expanded", sample_id=f"gsm8k:{i}",
                            input_ids=p, input_sha256=digest(p), token_ids=[[10, 11]]) for i, p in enumerate(prompts)]

            def store(rows):
                reference.write_text("".join(json.dumps(row) + "\n" for row in rows))

            args = self.args(root / "unused", assets=root, batch=2, workload="independent", reference=reference)
            with patch.object(driver, "historical_records", return_value=(historical, (32, 72))):
                store(entries)
                self.assertEqual(verify_independent_reference(args, config),
                                 {str(p): sha256_file(p) for p in (reference, job_path)})
                store([dict(entries[0], token_ids=[[10, 12]]), entries[1]])
                with self.assertRaisesRegex(ValueError, "historical HF for gsm8k:0 at token index 1"):
                    verify_independent_reference(args, config)
                store(entries[:1])
                with self.assertRaisesRegex(ValueError, "exactly the frozen cohort"):
                    verify_independent_reference(args, config)
                store(entries)
                other_job = dict(job, seed=73)
                write_json(job_path, dict(other_job, config_hash=job_digest(other_job)))
                with self.assertRaisesRegex(ValueError, "frozen A800 cohort or checkpoint"):
                    verify_independent_reference(args, config)

    def test_reference_failure_precedes_directory_and_gpu_leases(self):
        options = ["run", "--assets", str(ROOT), "--model", "ouro-1.4b", "--workload", "independent",
                   "--batch", "4", "--draft", "1", "--gpu", "4", "--profile", "native-packloop",
                   "--legacy-repeats", "--reference", str(ROOT / "test-unused.jsonl"),
                   "--directory", str(ROOT / "test-unused-run")]
        with (patch.object(sys, "argv", options),
              patch.object(driver, "verify_independent_reference", side_effect=ValueError("bad reference")) as verify,
              patch.object(driver, "lease_directory") as directory,
              patch.object(driver, "lease_idle_gpu") as gpu,
              self.assertRaises(SystemExit) as error):
            driver.main()
        self.assertEqual(error.exception.code, 2)
        verify.assert_called_once()
        directory.assert_not_called()
        gpu.assert_not_called()

    def test_input_mutation_during_admission_cannot_start_a_pipeline(self):
        with TemporaryDirectory(dir=ROOT) as tmp:
            root = Path(tmp)
            anchor = root / "anchor.json"
            write_json(anchor, {"test": "verified"})
            out = root / "cell"
            options = ["run", "--assets", str(ROOT), "--model", "ouro-1.4b", "--workload", "historical",
                       "--batch", "4", "--draft", "1", "--gpu", "4", "--profile", "native-packloop",
                       "--preflight-only", "--execution-anchor", str(anchor), "--directory", str(out)]

            @contextmanager
            def mutate_before_lease(index, *, wait_seconds):
                self.assertEqual((index, wait_seconds), (4, 15))
                write_json(anchor, {"test": "changed"})
                yield "GPU-test-card", None

            with (patch.object(sys, "argv", options),
                  patch.object(driver, "verify_execution_anchor"),
                  patch.object(driver, "verify_upstream", return_value={}),
                  patch.object(driver, "lease_idle_gpu", mutate_before_lease),
                  patch.object(driver, "run_steps") as run,
                  self.assertRaises(SystemExit) as error):
                driver.main()
            self.assertEqual(error.exception.code, 2)
            run.assert_not_called()
            self.assertFalse((out / "pipeline.json").exists())

    def test_packloop_artifact_checks_gpu_profile_and_both_context_grids(self):
        from bench.recurrent import packloop_width as width

        config = read_json(CONFIG)
        batches = config["batch_sizes"]
        identity = {field: field for field in width.HARDWARE_FIELDS}
        identity.update(model="ouro-1.4b", model_manifest_sha256="checkpoint", gpu=A800, gpu_uuid="test-card",
                        dtype="torch.float16", deterministic=True, native_packloop_sha256="native")
        contexts = (8, 640)
        rows = calibration_rows((1, 8), contexts, (3, 8), 4, 1, 8, lambda *shape: shape[3] - shape[2])
        calibration = dict(schema=LAYOUT_SCHEMA, input="synthetic_kv_and_queries",
                           identity=identity, depth=4, draft_depth=1, block=8,
                           batches=(1, 8), contexts=contexts, widths=(3, 8),
                           rows_by_layout={"packed": rows, "split": rows})
        sweep = dict(schema=width.SCHEMA, status="ok", model=width.CALIBRATION_MODEL, contexts=width.CONTEXTS,
                     tokens=width.BUDGET, matrix_sha256=sha256_file(CONFIG), identity=identity, batches=batches,
                     repeats=3, heldout_start=config["independent_samples_per_dataset"], narrow_at=1,
                     crossover_observed=True, measurements=[
                         dict(batch=b, context=c, repeat=r, shared_ar_match=True, max_forward_requests=b,
                              width_3_seconds=1, width_8_seconds=2)
                         for b, c, r in product(batches, width.CONTEXTS, range(3))
                     ])
        with TemporaryDirectory(dir=ROOT) as temp:
            path = Path(temp)
            manifest = path / "models" / MODELS["ouro-1.4b"] / "benchmark_manifest.json"
            manifest.parent.mkdir(parents=True)
            write_json(manifest, dict(manifest_sha256="checkpoint", weights_verified=True))
            args = self.args(path / "cell", assets=path, calibration=path / "calibration.json",
                             width_sweep=path / "width.json")
            write_json(args.calibration, calibration)
            write_json(args.width_sweep, sweep)
            bounds = driver.context_bounds({"a": ((1,) * 32, ()), "b": ((1,) * 480, ())}, config["tokens"])
            self.assertEqual(bounds, (32, 607))
            self.assertEqual(driver.verify_packloop_inputs(args, config, "GPU-test-card", bounds),
                             {str(p): sha256_file(p) for p in (args.calibration, args.width_sweep)})
            for invalid in ({k: v for k, v in calibration.items() if k != "input"},
                            dict(calibration, diagnostic_only=True),
                            dict(calibration, input="two_bank_control"),
                            dict(kind="huginn_packloop_two_bank_probe", diagnostic_only=True,
                                 measurements=calibration)):
                write_json(args.calibration, invalid)
                with self.assertRaisesRegex(ValueError, "diagnostic bank-control measurements"):
                    driver.verify_packloop_inputs(args, config, "GPU-test-card", bounds)
            write_json(args.calibration, calibration)
            with self.assertRaisesRegex(ValueError, "cannot extrapolate 641"):
                driver.verify_packloop_inputs(args, config, "GPU-test-card", (32, 641))
            with self.assertRaisesRegex(ValueError, "different GPU"):
                driver.verify_packloop_inputs(args, config, "GPU-other-card", bounds)
            with self.assertRaisesRegex(ValueError, "cannot extrapolate 64"):
                driver.verify_packloop_inputs(SimpleNamespace(**(vars(args) | {"width_sweep": None})),
                                              config, "GPU-test-card", bounds)
            write_json(args.width_sweep, dict(sweep, identity=dict(identity, native_packloop_sha256="other")))
            with self.assertRaisesRegex(ValueError, "different GPU or engine"):
                driver.verify_packloop_inputs(args, config, "GPU-test-card", bounds)

    def test_packloop_dry_run_checks_supplied_width_before_leases(self):
        options = ["run", "--assets", str(ROOT), "--model", "ouro-2.6b", "--workload", "historical",
                   "--batch", "4", "--draft", "1", "--gpu", "4", "--profile", "native-packloop",
                   "--width-sweep", str(ROOT / "test-width.json"), "--directory", str(ROOT / "test-unused-run"),
                   "--dry-run", "--legacy-repeats"]
        with (patch.object(sys, "argv", options),
              patch.object(driver, "read_json", side_effect=[read_json(CONFIG), {"manifest_sha256": "checkpoint"}]),
              patch.object(driver, "historical_records", return_value=({"case": ([0] * 32, None)}, (2048, 0))),
              patch.object(driver, "query_gpu", return_value=("GPU-test-card", 100, 99)),
              patch.object(driver, "verify_packloop_inputs", side_effect=ValueError("invalid width")) as verify,
              patch.object(driver, "lease_directory") as directory,
              patch.object(driver, "lease_idle_gpu") as gpu,
              self.assertRaises(SystemExit) as error):
            driver.main()
        self.assertEqual(error.exception.code, 2)
        verify.assert_called_once()
        directory.assert_not_called()
        gpu.assert_not_called()

    def test_imported_ar_only_removes_the_redundant_preflight(self):
        out = ROOT / "results" / "proof-example"
        config = read_json(CONFIG)
        args = self.args(out, ar_preflight_proof=Path("/archive/preflight.json"), width_sweep=Path("/archive/width.json"),
                         calibration=Path("/archive/calibration.json"))
        steps = build_steps(args, config)
        self.assertEqual([name for name, _, _ in steps], ["correctness", "timing", "summary"])
        self.assertIn("--correctness-only", steps[0][2])
        i = steps[1][2].index("--verified-correctness")
        self.assertEqual(steps[1][2][i + 1], str(out / "correctness.json"))
        args.preflight_only = True
        with self.assertRaisesRegex(ValueError, "Invalid frozen cell"):
            build_steps(args, config)

    def test_preflight_verifies_frozen_tokens_and_same_ar_geometry_across_drafts(self):
        config = read_json(CONFIG)
        args = self.args(ROOT, draft=2, batch=1)
        methods = correctness_methods(config["speculative_methods"])
        source = {"benchmark.py": "1" * 64, "sglang_compat.py": "2" * 64, "runtime.py": "3" * 64}
        versions = {"torch": "test"}
        ctx = dict(gpu_uuid="GPU-matched", host="n1", versions=versions)
        tokens = config["tokens"]
        cases = [("gsm8k:0",)]
        prompt, output = (1, 3), tuple(range(tokens))
        records = {"gsm8k:0": (prompt, output)}
        setup = dict(mode="ar_preflight", model="ouro-1.4b", workload="historical", batch=1, draft=1,
                     backend="shared_eager_sglang_model_runner", model_manifest_sha256="manifest",
                     runtime=versions, host="n1", gpu=A800, gpu_uuid="matched", target_depth=4,
                     dtype="float16", tokens=tokens, repeats=1, methods=[], planned_methods=methods,
                     shared_ar_runs_per_case=1, hf_reference_role="independent_token_reference",
                     comparison=config["comparison"], audit_target_logits=False, coda_depths=None,
                     code_sha256=source, native_packloop_attention=True, context=2048, seed=20261125,
                     case_count=1, cases_sha256=digest(cases),
                     arena=dict(mapping_rows=49, logical_kv_slots=49 + tokens + len(prompt),
                                sglang_memory_fraction=None, shared_prompt_kv=False, layout="rectangular"))
        row = dict(request_id="gsm8k:0/0", input_sha256=digest(prompt), output_tokens=tokens,
                   output_sha256=digest(output), first_hf_ar_difference=None, first_shared_ar_difference=None)
        arm = dict(requests=[row], max_forward_requests=1, recurrent_forwards=1,
                   mixed_forwards=0, full_batch=True, hf_ar_match=True, shared_ar_match=True, strict_match=True)
        report = dict(setup=setup, kind=PREFLIGHT, schema_version=SCHEMA_VERSION, status="ok",
                      cases=[dict(samples=cases[0], arms={"ar": arm})], passed_cases_by_arm={"ar": 1})
        with (
            patch("scripts.run_shared_a800_cell.read_json",
                  return_value={"weights_verified": True, "manifest_sha256": "manifest"}),
            patch("scripts.run_shared_a800_cell.load_cell", return_value=(cases, records)),
            patch("scripts.run_shared_a800_cell.historical_records", return_value=(records, (2048, 20261125))),
        ):
            verified = verify_ar_preflight(report, args, config, source, **ctx)
            self.assertEqual(verified["passed_cases_by_arm"], {"ar": 1})
            for field, value, error in (
                ("gpu_uuid", "other", "identity"),
                ("code_sha256", dict(source, **{"runtime.py": "4" * 64}), "identity"),
                ("arena", dict(setup["arena"], mapping_rows=50), "arena"),
                ("coda_depths", [4], "coda"),
                ("seed", 3, "seed"),
            ):
                changed = dict(report, setup=dict(setup, **{field: value}))
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, error):
                    verify_ar_preflight(changed, args, config, source, **ctx)
            changed = deepcopy(report)
            changed["cases"][0]["arms"]["ar"]["requests"][0]["output_sha256"] = "a" * 64
            with self.assertRaisesRegex(ValueError, "Token hash or count"):
                verify_ar_preflight(changed, args, config, source, **ctx)

    def test_preflight_rejects_upstream_checkout_changes(self):
        commit, pin = "a" * 40, "b" * 40
        with patch("scripts.run_shared_a800_cell.subprocess.check_output",
                   return_value=f"160000 commit {pin}\tthird_party/loopspec\n") as git:
            verify_preflight_upstream(commit, {"loopspec": pin})
            self.assertIn(commit, git.call_args.args[0])
            with self.assertRaisesRegex(ValueError, "different upstream pin"):
                verify_preflight_upstream(commit, {"loopspec": "c" * 40})

    def test_independent_huginn_does_not_silently_run_without_its_assets(self):
        config = read_json(CONFIG)
        args = self.args(ROOT, model="huginn-3.5b", draft=4, workload="independent",
                         reference=Path("/archive/hf.jsonl"), huginn_backend_root=Path("/backend"),
                         huginn_compact_kv=True)
        with self.assertRaisesRegex(ValueError, "same-GPU"):
            build_steps(args, config)
        args.preflight_only = True
        steps = build_steps(args, config)
        self.assertEqual(len(steps), 1)
        self.assertIn("--huginn-compact-kv", steps[0][2])
        self.assertIn(str(args.reference), steps[0][2])
        args.huginn_share_prompt_kv = True
        with self.assertRaisesRegex(ValueError, "Huginn configuration"):
            build_steps(args, config)

    def test_huginn_draft_four_replaces_sixteen_without_removing_batch_sixteen(self):
        config = read_json(CONFIG)
        model = "huginn-3.5b"
        cells = planned_cells(config)
        self.assertEqual(len(cells), 84)
        self.assertEqual({(c["draft"], c["workload"], c["batch"]) for c in cells if c["model"] == model}, {
            (draft, workload, batch) for draft in (4, 8) for workload in ("historical", "independent")
            for batch in (1, 2, 4, 8, 16, 32, 64)
        })
        args = self.args(ROOT, model=model, batch=16, draft=4, huginn_backend_root=Path("/backend"),
                         width_sweep=Path("/archive/width.json"), huginn_compact_kv=True)
        steps = {stage: options for stage, _, options in build_steps(args, config)}
        for stage in ("preflight", "correctness", "timing"):
            options = steps[stage]
            self.assertEqual(options[options.index("--draft") + 1], "4")
            self.assertEqual(options[options.index("--batch") + 1], "16")
        options = steps["calibration"]
        self.assertEqual(options[options.index("--draft-depth") + 1], "4")
        args.draft = 16
        with self.assertRaisesRegex(ValueError, "Invalid frozen cell"):
            build_steps(args, config)

        methods = correctness_methods(config["speculative_methods"])
        by_draft = [method_prefills(methods, d, HUGINN_DEPTH, config["tokens"]) for d in (4, 8)]
        for d, prefills in zip((4, 8), by_draft, strict=True):
            for method in ("wavefront", "loopspec", "copyloop", *methods[-2:]):
                self.assertEqual(prefills[method].draft_depths, (d,))
            self.assertEqual(prefills["loopspec_dual"].draft_depths, (d, 2 * d))
            self.assertEqual(prefills["loopfill"].draft_depths, (4, 8))
            self.assertEqual({HUGINN_DEPTH} | {v for p in prefills.values() for v in p.stored_readout_depths},
                             {4, 8, 32} if d == 4 else {4, 8, 16, 32})
            for method in ("loopcache2", "loopcache3"):
                self.assertEqual(cyclic_options(method, model, d, "matrix")["draft_depth"], d)

    def test_ar_mismatch_persists_without_calibrating_or_measuring(self):
        with TemporaryDirectory(dir=ROOT) as temp:
            out = Path(temp)
            steps = build_steps(self.args(out), read_json(CONFIG))
            calls = []

            def run(name, command):
                calls.append(name)
                self.assertEqual(command[-1], str(out / "preflight.json"))
                write_json(out / "preflight.json", {"status": "mismatch"})
                return 1

            self.assertEqual(run_steps(out, steps, {}, run), 1)
            self.assertEqual(run_steps(out, steps, {}, run), 1)
            self.assertEqual(calls, ["preflight"])
            write_json(out / "preflight.json", {"status": "ok"})
            with self.assertRaisesRegex(ValueError, "mismatch artifact changed"):
                run_steps(out, steps, {}, run)

    def test_resume_only_restarts_the_failed_benchmark_checkpoint(self):
        with TemporaryDirectory(dir=ROOT) as temp:
            out = Path(temp)
            steps = build_steps(self.args(out, calibration=Path("/calibration"), width_sweep=Path("/width")),
                                read_json(CONFIG))
            phases = []

            def interrupted(name, command):
                phases.append(name)
                write_json(out / f"{name}.json", {"status": "ok" if name == "preflight" else "failed"})
                return 0 if name == "preflight" else 2

            self.assertEqual(run_steps(out, steps, {"gpu": "a"}, interrupted), 2)
            with self.assertRaisesRegex(ValueError, "different GPU"):
                run_steps(out, steps, {"gpu": "b"}, interrupted)

            def resumed(name, command):
                phases.append(name)
                self.assertEqual("--resume" in command, name == "correctness")
                write_json(Path(command[command.index("--output") + 1]), {"status": "ok"})
                return 0

            self.assertEqual(run_steps(out, steps, {"gpu": "a"}, resumed), 0)
            self.assertEqual(phases, ["preflight", "correctness", "correctness", "timing", "summary"])
            self.assertNotIn("exit_code", read_json(out / "pipeline.json"))

    def test_failure_signal_excludes_previous_attempt_and_unattributed_sigkill(self):
        with TemporaryDirectory(dir=ROOT) as temp:
            log = Path(temp) / "calibration.log"
            stale = b"torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 1 GiB.\n"
            log.write_bytes(stale + b"RuntimeError: another failure\n")
            self.assertEqual(driver.stage_failure(log, len(stale), 1), {"kind": "stage_error"})
            self.assertEqual(driver.stage_failure(log, 0, -9), {"kind": "process_signal", "signal": "SIGKILL"})
            log.write_bytes(stale + b"ValueError: Compact Huginn KV pool needs 10 bytes, have 9 profiled bytes\n")
            self.assertEqual(driver.stage_failure(log, len(stale), 1)["kind"], "kv_capacity_rejected")
            log.write_bytes(b"RuntimeError: CUDA error: out of memory\n")
            self.assertEqual(driver.stage_failure(log, 0, 1)["kind"], "cuda_oom")

    def test_distributed_failure_preserves_original_signal(self):
        with TemporaryDirectory(dir=ROOT) as temp:
            log = Path(temp) / "calibration.log"
            kv_error = "[rank0]: ValueError: SGLang KV pool is too small: need 144896 slots, have 133608 available"
            arena_error = "[rank0]: ValueError: Ouro KV arena exhausted: need 1 slots, have 0"
            cuda_error = "[rank3]: torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 1 GiB."
            for signal, kind in ((kv_error, "kv_capacity_rejected"), (arena_error, "kv_capacity_rejected"),
                                 (cuda_error, "cuda_oom")):
                with self.subTest(kind=kind):
                    log.write_text(signal + "\nWARNING:root:worker exited\n")
                    result = driver.stage_failure(log, 0, 1)
                    self.assertEqual(result["kind"], kind)
                    self.assertEqual(result["signal"], signal)
                    self.assertEqual(result["log_offset"], 0)
            log.write_text(f"{cuda_error}\n[rank0]: RuntimeError: unrelated terminal failure\n")
            self.assertEqual(driver.stage_failure(log, 0, 1), {"kind": "stage_error"})

    def test_resumes_compressed_timing_and_binds_summary_to_it(self):
        with TemporaryDirectory(dir=ROOT) as temp:
            out = Path(temp)
            steps = build_steps(self.args(out, calibration=Path("/calibration"), width_sweep=Path("/width")),
                                read_json(CONFIG))
            timing = out / "timing.json.gz"
            invocations = []

            def run(name, command):
                invocations.append(name)
                output = Path(command[command.index("--output") + 1])
                if name == "timing":
                    self.assertEqual(output, timing)
                    if "--resume" not in command:
                        write_json(output, {"status": "running"})
                        return 2
                if name == "summary":
                    self.assertEqual(command[command.index("--timing") + 1], str(timing))
                write_json(output, {"status": "ok"})
                return 0

            self.assertEqual(run_steps(out, steps, {}, run), 2)
            self.assertEqual(read_json(timing), {"status": "running"})
            self.assertEqual(run_steps(out, steps, {}, run), 0)
            self.assertEqual(invocations, ["preflight", "correctness", "timing", "timing", "summary"])
            state = read_json(out / "pipeline.json")
            self.assertIn(dict(name="timing", sha256=sha256_file(timing)), state["completed"])
            write_json(timing, {"status": "mismatch"})
            with self.assertRaisesRegex(ValueError, "Completed artifact changed: timing"):
                run_steps(out, steps, {}, run)
