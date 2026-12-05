from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from scripts.run_h800_panel import lease_pinned_gpu
from scripts.prepare_h800_toolchain import qualify
from scripts.resume_h800_interrupted import replica_finished


class H800AdmissionTests(TestCase):
    def test_recovery_waits_for_all_original_jobs_on_the_same_replica(self):
        jobs = [dict(key="b32", replica=1), dict(key="b8", replica=1),
                dict(key="b2", replica=1), dict(key="b64", replica=0)]
        launch = dict(jobs=jobs)
        state = dict(active={"0": dict(key="b64")},
                     completed=dict(b32={}, b8={}))
        self.assertFalse(replica_finished(launch, state, jobs[0]))
        state["completed"]["b2"] = {}
        state["active"]["1"] = dict(key="b2")
        self.assertFalse(replica_finished(launch, state, jobs[0]))
        del state["active"]["1"]
        self.assertTrue(replica_finished(launch, state, jobs[0]))

    def test_index_api_and_physical_uuid_are_both_verified_and_released(self):
        calls = []

        @contextmanager
        def lease(index, *, wait_seconds):
            calls.append((index, wait_seconds))
            try:
                yield "GPU-fixed", 17
            finally:
                calls.append("released")

        with patch("scripts.run_h800_panel.lease_idle_gpu", lease):
            with lease_pinned_gpu(dict(index="2", uuid="GPU-fixed")) as actual:
                self.assertEqual(actual, ("GPU-fixed", 17))
            self.assertEqual(calls, [(2, 5), "released"])
            with self.assertRaisesRegex(ValueError, "identity changed"):
                with lease_pinned_gpu(dict(index="2", uuid="GPU-other")):
                    self.fail("Must reject remapped devices")
            self.assertEqual(calls[-1], "released")

    def test_header_compiler_mismatch_rejects_before_any_gpu_admission(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "tmp").mkdir()
            failed = SimpleNamespace(returncode=1, stdout="", stderr="CUDA headers incompatible")
            with patch("scripts.prepare_h800_toolchain.subprocess.run", return_value=failed) as compiler:
                with self.assertRaisesRegex(ValueError, "CPU CUDA/CCCL compile failed"):
                    qualify(root, root / "toolchain")
            self.assertEqual(compiler.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "")
            self.assertIn("incompatible", (root / "toolchains/cpu-qualification/compiler.log").read_text())

    def test_missing_runtime_link_library_rejects_even_after_successful_cubin(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "tmp").mkdir()

            def compile_or_link(command, **kwargs):
                if command[0].endswith("/nvcc"):
                    Path(command[-1]).write_bytes(b"cubin")
                    return SimpleNamespace(returncode=0, stdout="", stderr="")
                self.assertEqual(kwargs["env"]["CUDA_VISIBLE_DEVICES"], "")
                return SimpleNamespace(returncode=1, stdout="", stderr="cannot find -lcudart")

            with patch("scripts.prepare_h800_toolchain.subprocess.run", side_effect=compile_or_link):
                with self.assertRaisesRegex(ValueError, "CPU CUDA runtime link failed"):
                    qualify(root, root / "toolchain")
