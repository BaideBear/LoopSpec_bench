from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, skipIf
from unittest.mock import patch

from bench.common import ROOT, digest, read_json, write_json
from bench.recurrent import huginn_ar_probe as probe
from bench.recurrent import huginn_stage_trace as stages

try:
    import torch
except ImportError:
    torch = None


def trace(tokens, prompt=(7, 8), request="a"):
    return [dict(request_id=request, prefix_tokens=len(prompt) + i,
                 prefix_sha256=digest((*prompt, *tokens[:i])), argmax=token, top=[(token, 1.0)])
            for i, token in enumerate(tokens)]


class HuginnARProbeTests(TestCase):
    def test_qkv_replay_requires_the_deterministic_single_row_decode_control(self):
        with (TemporaryDirectory(dir=ROOT) as temp, patch.object(probe, "read_json", wraps=read_json),
              patch.object(probe, "historical_records") as load_history):
            base = ["probe", "--assets", temp, "--sample", "gsm8k:0", "--tokens", "21",
                    "--backend", "sglang", "--qkv-replay", "--output", str(Path(temp) / "unused.json")]
            comparison = ["--compare-hf", str(Path(temp) / "unused-hf.json")]
            for options in (comparison + ["--stage-index", "20"], ["--deterministic", "--stage-index", "20"],
                            comparison + ["--deterministic", "--stage-index", "0"],
                            comparison + ["--deterministic", "--stage-index", "20", "--batch", "2"]):
                with self.subTest(options=options), patch.object(sys, "argv", [*base, *options]):
                    with self.assertRaises(SystemExit) as exc:
                        probe.main()
                    self.assertEqual(exc.exception.code, 2)
            load_history.assert_not_called()

    @skipIf(torch is None, "requires torch CPU tensors")
    def test_stage_capture_follows_the_selected_hf_and_shared_rows(self):
        class Toy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.adapter = torch.nn.Identity()
                self.final_norm = torch.nn.Identity()
                self.block = torch.nn.Identity()

            def forward(self, x):
                for _ in range(2):
                    x = self.block(self.adapter(x))
                return self.final_norm(self.final_norm(x))

        model = Toy()
        taps = [("adapter/input", model.adapter, True), ("adapter/output", model.adapter, False),
                ("recurrent/0/output", model.block, False), ("coda_norm/output", model.final_norm, False)]
        source = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4)
        replica = SimpleNamespace(request_id="r/0", prompt=(8, 9))
        other = SimpleNamespace(request_id="r/1", prompt=(1,))
        reqs = [SimpleNamespace(request=r) for r in (other, replica)]
        executor = SimpleNamespace(prefill=lambda items: model(source), advance=lambda lanes: model(source[-2:]))
        at_target = [SimpleNamespace(position=2, key=(rid, 0)) for rid in ("r/1", "r/0")]
        not_target = [SimpleNamespace(position=1, key=(rid, 0)) for rid in ("r/1", "r/0")]
        with patch.object(stages, "stage_modules", return_value=taps):
            for index in (0, 1):
                with self.subTest(index=index):
                    hf, shared = stages.StageTrace(index), stages.StageTrace(index)
                    with hf.install(model):
                        model((source if index == 0 else source + 1)[None])
                        model(source[-1:][None])
                    with shared.install(model, executor=executor, request=replica):
                        executor.prefill(reqs)
                        executor.advance(not_target)
                        executor.advance(at_target)
                    a, b = hf.report(2), shared.report(2)
                    full = stages.compare_stage_traces(a, b, "prefix", "prefix")
                    self.assertEqual(full["differing_stages"], 0)
                    self.assertEqual(full["stages"], 8)
                    self.assertEqual(stages.compare_stage_traces(a, b, "prefix", "other"),
                                     {"status": "different_token_prefix"})
                    b["cuts"][1]["sha256"] = "different"
                    diff = stages.compare_stage_traces(a, b, "prefix", "prefix")
                    self.assertEqual(diff["first_observed_difference"], "adapter/output@1")
                    shared.tensors.pop()
                    with self.assertRaisesRegex(ValueError, "missed its expected"):
                        shared.report(2)

    def test_first_disagreement_keeps_only_the_same_prefix_comparison(self):
        hf = trace((3, 4, 5))
        shared = trace((3, 6, 9))
        self.assertEqual(probe.compare_traces(hf, shared), dict(index=1, hf=hf[1], shared=shared[1]))
        self.assertIsNone(probe.compare_traces(hf, hf))
        with self.assertRaisesRegex(ValueError, "Different causal prefixes"):
            probe.compare_traces(hf, trace((3, 6, 9), prompt=(8, 7)))
        with self.assertRaisesRegex(ValueError, "different token budgets"):
            probe.compare_traces(hf, shared[:1])

    def test_trace_checks_every_token_and_the_actual_causal_history(self):
        events = trace((3, 6))
        probe.validate_trace(events, (7, 8), (3, 6))
        with self.assertRaisesRegex(ValueError, "actual token or causal prefix"):
            probe.validate_trace(events, (7, 8), (3, 9))
        with self.assertRaisesRegex(ValueError, "actual token or causal prefix"):
            probe.validate_trace(events, (7, 9), (3, 6))
        with self.assertRaises(ValueError):
            probe.validate_trace(events[:1], (7, 8), (3, 6))

    @skipIf(torch is None, "requires torch CPU tensors")
    def test_audit_preserves_tie_order_and_agrees_between_slot_and_prompt_traces(self):
        from bench.recurrent.sglang_huginn import TargetLogitAudit

        audit = TargetLogitAudit()
        audit.begin()
        audit.write([11, 5], [7, 8])
        logits = torch.tensor([[0.0, 2.0, 2.0, 1.0, -1.0]], dtype=torch.bfloat16)
        audit.record(("a",), [(11, 5)], logits)
        audit.record_prefixes(("a",), [(7, 8)], logits)
        self.assertEqual(audit.events[0], audit.events[1])
        self.assertEqual(audit.events[0]["argmax"], 1)
        self.assertEqual(audit.events[0]["top"], [(1, 2.0), (2, 2.0), (3, 1.0), (0, 0.0)])
        probe.validate_trace(audit.events[:1], (7, 8), (1,))

    def test_cli_checks_reference_provenance_and_reports_each_replica(self):
        fake_torch = SimpleNamespace(cuda=SimpleNamespace(
            device_count=lambda: 1, get_device_properties=lambda i: SimpleNamespace(uuid="uuid", name="A800"),
        ))
        with (TemporaryDirectory(dir=ROOT) as temp,
              patch.object(probe, "read_json", side_effect=lambda path: (
                  {"weights_verified": True, "manifest_sha256": "manifest"}
                  if path.name == "benchmark_manifest.json" else read_json(path))),
              patch.object(probe, "historical_records", return_value=({"gsm8k:0": ((7, 8), (3, 4, 5))}, (20, 8))),
              patch.dict(sys.modules, torch=fake_torch),
              patch.object(probe, "version", return_value="mock"),
              patch.object(probe, "git_revision", return_value="test-revision"),
              patch.object(probe, "hf_probe", return_value=([(3, 4, 5)], [trace((3, 4, 5))], {})) as hf,
              patch.object(probe, "shared_probe", return_value=(
                  [(3, 6, 9), (3, 4, 5)], [trace((3, 6, 9)), trace((3, 4, 5))], {},
              ))):
            hf_path = Path(temp) / "hf.json"
            base = ["probe", "--assets", temp, "--sample", "gsm8k:0", "--tokens", "3"]
            hf_flags = [*base, "--backend", "hf", "--output", str(hf_path)]
            with patch.object(sys, "argv", hf_flags):
                probe.main()
            output = Path(temp) / "shared.json"
            shared_flags = [*base, "--backend", "sglang", "--batch", "2", "--compare-hf", str(hf_path)]
            with patch.object(sys, "argv", [*shared_flags, "--output", str(output)]):
                probe.main()
            report = read_json(output)
            self.assertTrue(report["diagnostic_only"])
            self.assertEqual(report["compared_hf_sha256"], probe.sha256_file(hf_path))
            self.assertEqual(report["requests"][0]["first_same_prefix_divergence"]["index"], 1)
            self.assertIsNone(report["requests"][1]["first_same_prefix_divergence"])
            with patch.object(sys, "argv", [*shared_flags, "--tokens", "2", "--output", str(Path(temp) / "bad.json")]):
                with self.assertRaisesRegex(ValueError, "provenance differs"):
                    probe.main()
            other_gpu = Path(temp) / "hf_other_gpu.json"
            write_json(other_gpu, {**read_json(hf_path), "gpu_uuid": "other"})
            with patch.object(sys, "argv", [*shared_flags, "--compare-hf", str(other_gpu),
                                           "--output", str(Path(temp) / "bad.json")]):
                with self.assertRaisesRegex(ValueError, "same physical GPU"):
                    probe.main()
            hf.return_value = ([(3, 9, 5)], [trace((3, 9, 5))], {})
            bad_hf = Path(temp) / "hf_nonmatching.json"
            with patch.object(sys, "argv", [*hf_flags, "--output", str(bad_hf)]):
                probe.main()
            with patch.object(sys, "argv", [*shared_flags, "--compare-hf", str(bad_hf),
                                           "--output", str(Path(temp) / "bad.json")]):
                with self.assertRaisesRegex(ValueError, "did not reproduce archived"):
                    probe.main()
