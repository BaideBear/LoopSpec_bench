from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

from bench.common import ROOT, read_json, write_json
from bench.recurrent.acceptance import KIND, SCHEMA_VERSION
from bench.recurrent.matrix import CONFIG, sha256_file
from scripts.audit_shared_a800 import A800
from scripts.run_shared_a800_cell import (
    BENCHMARK, CALIBRATE, SUMMARY, WIDTH, build_steps, lease_directory, run_steps, verify_execution_anchor,
)


class A800CellPipelineTests(TestCase):
    def args(self, directory, **overrides):
        return SimpleNamespace(**(dict(
            model="ouro-1.4b", draft=1, batch=8, workload="historical", profile="native-packloop",
            reference=None, assets=Path("/data0/benchmark"), directory=directory, calibration=None, width_sweep=None,
            preflight_only=False, huginn_backend_root=None, huginn_compact_kv=False,
            huginn_share_prompt_kv=False, sglang_memory_fraction=None,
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

    def test_independent_huginn_does_not_silently_run_without_its_assets(self):
        config = read_json(CONFIG)
        args = self.args(ROOT, model="huginn-3.5b", draft=16, workload="independent",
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
