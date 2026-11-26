import json
import ast
import io
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from bench.common import ROOT, project_path, write_json
from bench.report import summarize
from bench.worker import LoopCacheRuntime, ServerRuntime, resume_records


class BenchmarkRecordTests(unittest.TestCase):
    def test_server_request_matches_installed_sampling_api(self):
        module = ROOT / ".venvs/loopspec/lib/python3.11/site-packages/sglang/srt/sampling/sampling_params.py"
        if not module.exists():
            self.skipTest("Native SGLang environment is not installed")
        tree = ast.parse(module.read_text())
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "SamplingParams")
        init = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "__init__")
        allowed = {arg.arg for arg in (*init.args.args, *init.args.kwonlyargs)}
        runtime = ServerRuntime.__new__(ServerRuntime)
        runtime.job = {"max_new_tokens": 1, "mode": "greedy", "seed": 123}
        runtime.port = 32000
        with tempfile.TemporaryDirectory(dir=ROOT / "local/tmp") as name:
            log = Path(name) / "server.log"
            log.write_text("")
            runtime.log = SimpleNamespace(name=str(log))
            def respond(*args, **kwargs):
                log.write_text('generation_metrics {"decode_tokens": 0, "decode_seconds": null}\n')
                return io.StringIO('{"output_ids": [7]}')
            with patch("bench.worker.urlopen", side_effect=respond) as request:
                result = runtime.generate([1, 2])
            self.assertGreater(result["request_seconds"], 0)
            self.assertEqual(result["decode_tokens"], 0)
        payload = json.loads(request.call_args.args[0].data)
        self.assertFalse(set(payload["sampling_params"]) - allowed)
        self.assertEqual(payload["sampling_params"]["sampling_seed"], 123)

    def test_reference_comparison_checks_length_and_every_batch_member(self):
        for actual, expected, failed in (
            ([[1, 2, 3], [1, 2, 3]], [1, 2, 3], False),
            ([[1, 2, 3], [1, 2, 3]], [1, 2, 3, 4], True),
            ([[1, 2, 3], [1, 2, 4]], [1, 2, 3], True),
        ):
            with self.subTest(actual=actual, expected=expected):
                with tempfile.TemporaryDirectory(dir=ROOT / "local/tmp") as name:
                    directory = Path(name)
                    main = directory / "main"
                    reference = directory / "reference"
                    main.mkdir()
                    reference.mkdir()
                    record = {
                        "model": "ouro-1.4b", "sample_id": "gsm8k:0", "dataset": "gsm8k",
                        "input_sha256": "same-prompt", "repeat": 0, "baseline": False,
                        "model_manifest_sha256": "same-verified-model",
                        "token_ids": actual, "request_seconds": 1.0,
                        "output_tokens": sum(map(len, actual)),
                        "timing_scope": "engine_request", "peak_allocated_bytes": None,
                    }
                    output = main / "job.jsonl"
                    output.write_text(json.dumps(record) + "\n")
                    job = {"id": "job", "method": "loopcache", "model": "ouro-1.4b",
                           "draft_depth": 1, "batch_size": 2, "mode": "greedy",
                           "datasets": ["gsm8k"], "output": str(output),
                           "samples": str(directory / "samples.json"), "repeats": 1,
                           "samples_per_dataset": 1, "max_new_tokens": 3}
                    write_json(directory / "samples.json", {"records": [{"id": "gsm8k:0", "dataset": "gsm8k"}]})
                    write_json(main / "job.status.json", {"status": "ok", "job": job})
                    reference_output = reference / "reference.jsonl"
                    reference_output.write_text(json.dumps({**record, "token_ids": [expected]}) + "\n")
                    write_json(reference / "reference.status.json", {
                        "status": "ok", "job": {"method": "reference", "output": str(reference_output)}})
                    rows, _ = summarize(main, reference)
                    self.assertEqual(rows[0]["reference_checked_requests"], 1)
                    self.assertEqual(rows[0]["status"], "correctness_failed" if failed else "ok")
                    self.assertEqual(rows[0]["eligible_for_ranking"], not failed)
                    if not failed:
                        reference_output.write_text(json.dumps({**record, "token_ids": [expected],
                            "model_manifest_sha256": "different-model-weights"}) + "\n")
                        rows, _ = summarize(main, reference)
                        self.assertEqual(rows[0]["reference_checked_requests"], 0)
                        self.assertEqual(rows[0]["status"], "unverified")
                        self.assertFalse(rows[0]["eligible_for_ranking"])
                        job.update(repeats=2, samples_per_dataset=1)
                        write_json(main / "job.status.json", {"status": "ok", "job": job})
                        rows, _ = summarize(main, reference)
                        self.assertEqual(rows[0]["status"], "invalid_output")
                        self.assertFalse(rows[0]["eligible_for_ranking"])

    def test_resume_rejects_model_changes_and_preserves_complete_records(self):
        from bench.common import digest
        with tempfile.TemporaryDirectory(dir=ROOT / "local/tmp") as name:
            output = Path(name) / "requests.jsonl"
            job = {"id": "resume", "model": "ouro-1.4b", "draft_depth": 1,
                   "batch_size": 1, "mode": "greedy", "max_new_tokens": 2}
            record = {**job, "job_id": job["id"], "baseline": False, "repeat": 0,
                      "sample_id": "gsm8k:0", "input_ids": [1, 2], "input_sha256": digest([1, 2]),
                      "token_ids": [[3, 4]], "model_manifest_sha256": "verified-model"}
            complete = json.dumps(record) + "\n"
            output.write_text(complete + '{"interrupted":')
            self.assertEqual(resume_records(output, job, "verified-model"), {(False, 0, "gsm8k:0"): digest([1, 2])})
            self.assertEqual(output.read_text(), complete)
            with self.assertRaisesRegex(ValueError, "model manifest"):
                resume_records(output, job, "different-model")
            self.assertEqual(output.read_text(), complete)

    def test_loopcache_preserves_algorithm_identity(self):
        native = ModuleType("loopcache.batching")
        native.generate_batch = lambda *args, **kwargs: {"method": 1, "token_ids": [[7]]}
        runtime = LoopCacheRuntime.__new__(LoopCacheRuntime)
        runtime.model = object()
        runtime.job = {"batch_size": 1, "max_new_tokens": 1, "loopcache_method": 1,
                       "draft_depth": 1, "seed": 0}
        with patch.dict(sys.modules, {"loopcache.batching": native}):
            result = runtime.generate([1, 2])
        self.assertEqual({"method": "loopcache", **result}["method"], "loopcache")
        self.assertEqual(result["native_method"], 1)

    def test_project_paths_reject_external_symlink_targets(self):
        with self.assertRaises(ValueError):
            project_path("/tmp")
        with tempfile.TemporaryDirectory(dir=ROOT / "local/tmp") as name:
            directory = Path(name)
            (directory / "external").symlink_to("/tmp", target_is_directory=True)
            with self.assertRaises(ValueError):
                project_path(directory / "external" / "output.json")
            self.assertEqual(project_path(directory / "output.json"), directory / "output.json")


if __name__ == "__main__":
    unittest.main()
