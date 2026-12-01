from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, skipIf
from unittest.mock import patch

from bench.common import ROOT, digest, write_json
from bench.recurrent.matrix import OURO_DEPTH, sha256_file
from bench.recurrent.runtime import Request
from scripts.diagnose_packloop_bf16_ar import checkpoint_rotary, compare_variant, load_diagnostic, read_bound
from scripts.freeze_packloop_gsm8k import OUTPUT_TOKENS
from scripts.preflight_packloop_gsm8k import KIND, preflight
from scripts.run_packloop_gsm8k_hf import KIND as HF_KIND, reference_setup
from tests.test_recurrent_runtime import OracleExecutor

try:
    import torch
except ImportError:
    torch = None


def request(i, *, differs):
    return dict(request_id=f"gsm8k:{i}", input_sha256=f"input-{i}", hf_output_sha256=f"hf-{i}",
                output_sha256=f"output-{i}",
                first_hf_difference={"index": 1, "actual": 32, "expected": 12} if differs else None)


class PackLoopBF16DiagnosticTests(TestCase):
    def test_variant_counts_recovery_and_new_failures_independently(self):
        queue = dict(max_decode_requests=4, prefill_admissions=[1, 2])
        archive = dict(queue=queue, requests=[request(0, differs=True), request(1, differs=False),
                                               request(2, differs=True), request(3, differs=False)])
        candidate = dict(queue=queue, requests=[request(0, differs=False), request(1, differs=True),
                                                 request(2, differs=True), request(3, differs=False)])
        self.assertEqual(compare_variant("norm+rope", candidate, archive),
                         dict(restored=["gsm8k:0"], regressed=["gsm8k:1"], remaining=["gsm8k:2"]))
        with self.assertRaisesRegex(ValueError, "reproduce all archived outputs"):
            compare_variant("native", candidate, archive)
        with self.assertRaisesRegex(ValueError, "queue admission or batching"):
            compare_variant("rope", dict(candidate, queue={"max_decode_requests": 2}), archive)
        with self.assertRaisesRegex(ValueError, "frozen request or HF target"):
            compare_variant("norm", dict(candidate, requests=list(reversed(candidate["requests"]))), archive)

    def test_archive_cannot_be_substituted_under_a_verified_digest(self):
        with TemporaryDirectory(dir=ROOT) as tmp:
            path = Path(tmp) / "saved.json.gz"
            write_json(path, {"record": "reference"})
            checksum = sha256_file(path)
            self.assertEqual(read_bound(path, checksum), {"record": "reference"})
            write_json(path, {"record": "other"})
            with self.assertRaisesRegex(ValueError, "Artifact SHA-256 differs"):
                read_bound(path, checksum)

    def test_prefix_requires_matching_archived_queue_and_independent_reference(self):
        requests = [Request(str(i), (i + 1,), OUTPUT_TOKENS) for i in range(3)]
        manifest = dict(manifest_sha256="model")
        selected = requests[:2]
        setup = reference_setup("ouro-1.4b", manifest, 256, 0, "cohort", selected)
        expected = {r.request_id: (0,) * OUTPUT_TOKENS for r in selected}
        cases = [dict(samples=[r.request_id], input_sha256=digest(r.prompt), output_ids=expected[r.request_id],
                      output_sha256=digest(expected[r.request_id])) for r in selected]
        with TemporaryDirectory(dir=ROOT) as tmp:
            archive, ref = (Path(tmp) / name for name in ("archive.json", "ref.json"))
            write_json(ref, dict(schema_version=1, kind=HF_KIND, status="ok", setup=setup, diagnostic_only=True,
                                 execution=dict(attention="hf_checkpoint_eager", batch=1),
                                 cases=cases, rows_sha256=digest(cases)))
            result = preflight(OracleExecutor(), selected, expected, 2)
            write_json(archive, dict(result, schema_version=1, kind=KIND, diagnostic_only=True, setup=setup,
                                     full_reference=False, concurrency=2, reference_sha256=sha256_file(ref),
                                     loopspec_commit="upstream",
                                     arena=dict(mapping_rows=2 * OURO_DEPTH * 8,
                                                logical_kv_slots=2 * (256 + OUTPUT_TOKENS)),
                                     identity=dict(model="ouro-1.4b", model_manifest_sha256="model",
                                                   dtype="torch.bfloat16", attention_backend="triton", page_size=1,
                                                   deterministic=True, loopspec_commit="upstream",
                                                   native_packloop_sha256="kernel")))
            args = dict(archive=archive, archive_sha256=sha256_file(archive), reference=ref,
                        reference_sha256=sha256_file(ref), assets=Path(tmp), cohort=Path(tmp),
                        cohort_sha256="cohort", model="ouro-1.4b", context=256, sample_set=0, concurrency=2)
            with patch("scripts.diagnose_packloop_bf16_ar.load_workload", return_value=(manifest, requests)):
                observed, _, replay, _, tokens = load_diagnostic(SimpleNamespace(**args, limit=2))
                self.assertEqual((observed["status"], replay, tokens), ("mismatch", selected, expected))
                for limit in (None, 1, 3):
                    with self.subTest(limit=limit), self.assertRaisesRegex(ValueError, "complete independent HF"):
                        load_diagnostic(SimpleNamespace(**args, limit=limit))

    @skipIf(torch is None, "requires torch CPU tensors")
    def test_rotary_retains_bf16_rounding_and_rejects_fused_writes(self):
        with TemporaryDirectory(dir=ROOT) as tmp:
            path = Path(tmp)
            native = SimpleNamespace(base=10000.0, rotary_dim=4, head_size=4, is_neox_style=True)
            write_json(path / "config.json", {"rope_theta": native.base})
            rotary = checkpoint_rotary(path, native, "cpu", 8)
            positions = torch.tensor([0, 5])
            q = torch.tensor([[1.0, 3.0, -5.0, 9.0], [2.0, -7.0, 11.0, 42.0]], dtype=torch.bfloat16)
            k = q * 2
            a, b = rotary(positions, q, k)
            angles = positions[:, None] * torch.tensor([1.0, 0.01], dtype=torch.float32)
            cos, sin = (torch.cat((x, x), -1).bfloat16() for x in (angles.cos(), angles.sin()))
            for inputs, output in ((q, a), (k, b)):
                first, second = inputs.chunk(2, -1)
                torch.testing.assert_close(output, inputs * cos + torch.cat((-second, first), -1) * sin,
                                           rtol=0, atol=0)
            with self.assertRaisesRegex(ValueError, "unfused KV write"):
                rotary(positions, q, k, fused_set_kv_buffer_arg=object())
            write_json(path / "config.json", {"rope_theta": native.base, "rope_scaling": {"factor": 2.0}})
            with self.assertRaisesRegex(ValueError, "unscaled"):
                checkpoint_rotary(path, native, "cpu", 8)
