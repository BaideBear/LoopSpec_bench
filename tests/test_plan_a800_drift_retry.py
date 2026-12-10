from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from scripts.audit_shared_a800 import A800
from scripts.plan_a800_drift_retry import build_retry
from scripts.run_shared_a800_cell import BENCHMARK


class DriftRetryTests(TestCase):
    gpu = "GPU-8c80a093-8254-7eb4-db21-6a1bbe2d5d83"
    commit = "a" * 40

    def write(self, path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(data).encode()
        path.write_bytes(payload)
        return sha256(payload).hexdigest()

    def fixture(self, repo, stage):
        cell = repo / "strict"
        matrix = self.write(repo / "configs/shared_a800_matrix.json", {})
        code = {"benchmark.py": self.write(repo / "bench/recurrent/benchmark.py", "archived")}
        setup = dict(
            mode="ar_preflight" if stage == "preflight" else "correctness_only",
            gpu=A800, gpu_uuid=self.gpu[4:], git_commit=self.commit, matrix_sha256=matrix, code_sha256=code,
            model="ouro-2.6b", draft=2, workload="historical", batch=8,
            native_packloop_attention=True, deterministic=True,
            arena=dict(layout="rectangular", shared_prompt_kv=False, sglang_memory_fraction=0.86),
        )
        common = [
            "--a800-assets", "/assets", "--model-root", "/assets/models", "--model", "ouro-2.6b",
            "--workload", "historical", "--batch", "8", "--draft", "2", "--executor", "sglang_model_runner",
            "--loopfill-index", "indexed", "--deterministic", "--native-packloop-attention",
            "--sglang-memory-fraction", "0.86",
        ]
        preflight = ["preflight", BENCHMARK, common + ["--a800-ar-preflight"]]
        width = repo / "width.json"
        width_hash = self.write(width, {"identity": {"gpu_uuid": self.gpu[4:], "native_packloop_sha256": "native"}})
        inputs, completed, steps = {}, [], [preflight]
        if stage == "correctness":
            inputs[str(width)] = width_hash
            for name in ("preflight", "calibration"):
                completed.append(dict(name=name, sha256=self.write(cell / f"{name}.json", {"status": "ok"})))
            qualified = common + [
                "--packloop-calibration", str(cell / "calibration.json"), "--packloop-width-sweep", str(width),
            ]
            steps += [
                ["calibration", "bench.recurrent.packloop_calibrate", []],
                ["correctness", BENCHMARK, qualified + ["--correctness-only"]],
                ["timing", BENCHMARK, qualified + ["--verified-correctness", str(cell / "correctness.json")]],
                ["summary", "bench.recurrent.a800_summary", []],
            ]
        failure = self.write(cell / f"{stage}.json", dict(status="mismatch", setup=setup))
        info = dict(status="mismatch", stage=stage, completed=completed, artifact_sha256=failure,
                    manifest=dict(steps=steps, code_sha256=code, gpu_uuid=self.gpu, git_commit=self.commit,
                                  matrix_sha256=matrix, inputs=inputs))
        pipeline = cell / "pipeline.json"
        self.write(pipeline, info)
        return pipeline, width, info

    def test_reuses_verified_calibration_and_preserves_geometry(self):
        with TemporaryDirectory() as directory, patch(
            "scripts.plan_a800_drift_retry.git_revision", return_value=self.commit,
        ):
            repo = Path(directory).resolve()
            pipeline, width, info = self.fixture(repo, "correctness")
            retry = repo / "retry"
            result = build_retry(pipeline, repo, retry, 6, (self.gpu, 9000, 91))
            argv = result["python_args"]
            for flag, value in {
                "--batch": "8", "--draft": "2", "--profile": "native-packloop", "--gpu": "6",
                "--sglang-memory-fraction": "0.86", "--directory": str(retry), "--width-sweep": str(width),
                "--calibration": str(pipeline.parent / "calibration.json"),
            }.items():
                self.assertEqual(argv[argv.index(flag) + 1], value)
            self.assertIn("--drift-collection", argv)
            self.assertNotIn("--correctness-only", argv)
            self.assertEqual(result["source_mismatch_sha256"], info["artifact_sha256"])
            self.assertFalse(retry.exists())
            self.write(pipeline.parent / "calibration.json", {})
            with self.assertRaisesRegex(ValueError, "calibration artifact changed"):
                build_retry(pipeline, repo, retry, 6, (self.gpu, 0, 0))

    def test_preflight_only_requires_same_card_width_and_cannot_retry_running_cell(self):
        with TemporaryDirectory() as directory, patch(
            "scripts.plan_a800_drift_retry.git_revision", return_value=self.commit,
        ):
            repo = Path(directory).resolve()
            pipeline, width, state = self.fixture(repo, "preflight")
            args = (pipeline, repo, repo / "retry", 6, (self.gpu, 0, 0))
            with self.assertRaisesRegex(ValueError, "Supply a same-card"):
                build_retry(*args)
            result = build_retry(*args, width_sweep=width)
            self.assertNotIn("--calibration", result["python_args"])
            self.assertNotIn("--a800-ar-preflight", result["python_args"])
            self.write(width, {"identity": {"gpu_uuid": "different", "native_packloop_sha256": "native"}})
            with self.assertRaisesRegex(ValueError, "archived GPU"):
                build_retry(*args, width_sweep=width)
            with self.assertRaisesRegex(ValueError, "archived A800 card"):
                build_retry(*args[:-1], ("GPU-other", 0, 0), width_sweep=width)
            state["status"] = "running"
            self.write(pipeline, state)
            with self.assertRaisesRegex(ValueError, "terminal strict token mismatch"):
                build_retry(*args, width_sweep=width)
