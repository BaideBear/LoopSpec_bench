from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from bench.common import ROOT, read_json, write_json
from scripts import audit_loopfill_node_ablation as audit
from scripts import run_loopfill_node_ablation as ablation


class LoopFillNodeAblationTests(TestCase):
    def test_ouro_uses_the_fixed_batch_runner_signature(self):
        cell = dict(model="ouro-1.4b", target_depth=4)
        args = SimpleNamespace(assets=Path("assets"))

        def load(path, depth, capacity, rows, *, deterministic, native_packloop):
            return path, depth, capacity, rows, deterministic, native_packloop

        with (patch.object(ablation, "verify_upstream"),
              patch("bench.recurrent.sglang_ouro.load_sglang_ouro", side_effect=load)):
            actual = ablation.create_executor(args, {}, cell, dict(logical_slots=32, rows=17))
        self.assertEqual(actual, (Path("assets/models/Ouro-1.4B"), 4, 32, 17, True, True))

    def test_ar_is_measured_once_and_smaller_tree_budgets_keep_the_same_batch(self):
        cell = dict(model="ouro-1.4b", batch=16, target_depth=4, samples=[], arenas_by_n={
            str(n): dict(rows=n * 16, logical_slots=8192 + n * 16, kv_bytes=None) for n in ablation.NODES
        })
        plan = dict(tokens=2)
        groups = []

        def stage(command, stdout, **kwargs):
            def value(flag):
                return command[command.index(flag) + 1]

            arm, n = value("--worker-arm"), value("--ceiling")
            groups.append((arm, n))
            if (arm, n) == ("probe", "64"):
                stdout.write("Ablation stage: arena\ntorch.OutOfMemoryError: CUDA out of memory.\n")
                return SimpleNamespace(returncode=1)
            path = Path(value("--worker-output"))
            if arm != "probe":
                path.write_bytes(arm.encode())
            return SimpleNamespace(returncode=0)

        def verify(path, args, cell, arena, slots, records, tokens, gpu, arm):
            self.assertEqual(arena, cell["arenas_by_n"]["32"])
            return [dict(slot=0, sequences=[(1, 3 if arm == "16" else 2)],
                         timing=dict(decoded_tokens=100, output_tokens=116, batch_seconds=2,
                                     loop_steps=200, loop_rows=400))]

        with TemporaryDirectory(dir=ROOT / "tests") as tmp:
            args = SimpleNamespace(directory=Path(tmp), plan_sha256="plan", commit="commit")
            uuid = "GPU-1094da48-3df4-418e-9a33-b9813c41b119"
            with (patch.object(ablation, "git_revision", return_value="commit"),
                  patch.object(ablation, "query_gpu_capacity", return_value=10**9),
                  patch.object(ablation, "validated_arm", side_effect=verify),
                  patch.object(ablation.subprocess, "run", side_effect=stage)):
                rc = ablation.run_parent(args, plan, cell, (), {}, uuid, 9)
            path = Path(tmp) / "cell.json"
            report = read_json(path)
            with patch.object(audit, "validated_arm", side_effect=verify):
                audited = audit.verify_cell(args.directory, args, cell, plan["tokens"], {})
                self.assertEqual(audited["arms"], report["arms"])
                self.assertEqual(audited["status"], "partial")
                tampered = read_json(path)
                tampered["arms"]["8"]["speedup"] = 0
                write_json(path, tampered)
                with self.assertRaisesRegex(ValueError, "metrics differ"):
                    audit.verify_cell(args.directory, args, cell, plan["tokens"], {})
                write_json(path, report)
                (args.directory / "probe-n64.log").write_text("RuntimeError: unrelated failure\n")
                with self.assertRaisesRegex(ValueError, "Failure receipt differs"):
                    audit.verify_cell(args.directory, args, cell, plan["tokens"], {})
        self.assertEqual(rc, 1)
        self.assertEqual(groups, [("probe", "64"), ("probe", "32"), ("ar", "32"),
                                  ("8", "32"), ("16", "32"), ("32", "32")])
        self.assertEqual(report["cell"]["batch"], 16)
        self.assertEqual(report["arms"]["64"]["kind"], "cuda_oom")
        self.assertNotIn("speedup", report["arms"]["64"])
        self.assertIsNone(report["arms"]["16"]["speedup"])
        self.assertEqual(report["arms"]["8"]["metrics"],
                         dict(tokens_per_second=58, gamma=2, rows_per_decode_token=4))
