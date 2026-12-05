from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from scripts.run_h800_panel import lease_pinned_gpu
from scripts.prepare_h800_toolchain import qualify


class H800AdmissionTests(TestCase):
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
