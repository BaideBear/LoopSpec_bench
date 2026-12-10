from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from bench.common import ROOT, digest, read_json, write_json
from bench.recurrent.paired64 import request_id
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

    def test_ouro_b64_capacity_recovery_shares_the_larger_pool(self):
        args = SimpleNamespace(assets=Path("assets"), recover_kv_capacity=True)
        cell = dict(model="ouro-2.6b", batch=64, target_depth=4)
        arena = dict(logical_slots=39104, rows=4160)
        with (patch.object(ablation, "verify_upstream"),
              patch("bench.recurrent.sglang_ouro.load_sglang_ouro") as load):
            ablation.create_executor(args, {}, cell, arena)
            load.assert_called_once_with(Path("assets/models/Ouro-2.6B"), 4, 39104, 4160,
                                         deterministic=True, native_packloop=True, mem_fraction_static=0.92)
        with self.assertRaisesRegex(ValueError, "requires Ouro-2.6B B=64"):
            ablation.memory_fraction_for(args, dict(cell, batch=32))

    def test_admission_retry_keeps_original_signal_and_rejects_an_existing_timing(self):
        original = dict(status="failed", arms={
            str(n): dict(stage="arena", kind="kv_capacity_rejected") for n in ablation.NODES
        })
        args = SimpleNamespace(retry_commit="recovery")
        cell = dict(model="ouro-2.6b", batch=64)
        with TemporaryDirectory(dir=ROOT / "tests") as tmp:
            directory = Path(tmp)
            replacement = directory / "retry"
            with patch.object(audit, "verify_cell", return_value={"status": "ok"}) as verify:
                report = audit.verify_admission_retry(directory, original, replacement, args, cell, 128, {})
                self.assertEqual(report["original_runtime_admission"], original)
                self.assertEqual(report["commit"], "recovery")
                retry_args = verify.call_args.args[1]
                self.assertTrue(retry_args.recover_kv_capacity)
                (directory / "ar.json.gz").touch()
                with self.assertRaisesRegex(ValueError, "before all timing"):
                    audit.verify_admission_retry(directory, original, replacement, args, cell, 128, {})

    def test_arm_audit_checks_recurrent_work_against_each_request(self):
        slots = [("gsm8k:10", "gsm8k:20")]
        records = {key: ((i,), None) for i, key in enumerate(slots[0], start=1)}
        ids = (5, 6)
        requests = [dict(request_id=request_id(0, key, i), input_tokens=1,
                         input_sha256=digest(records[key][0]), output_tokens=2, output_sha256=digest(ids),
                         ttft_seconds=0.1, tpot_seconds=0.2, latency_scope="shared_engine",
                         loop_steps=4, loop_rows=4)
                    for i, key in enumerate(slots[0])]
        timing = dict(output_tokens=4, decoded_tokens=2, max_forward_requests=2, recurrent_forwards=4,
                      mixed_forwards=4, batch_seconds=0.3, decode_seconds=0.2, requests=requests,
                      loop_steps=8, loop_rows=8)
        args = SimpleNamespace(plan_sha256="plan")
        cell = dict(slots_sha256="slots", share_prompt_kv=False, target_depth=4)
        arena = dict(logical_slots=32, rows=17)
        gpu = "GPU-1094da48-3df4-418e-9a33-b9813c41b119"
        packet = dict(kind="loopfill-fixed-n-ablation-arm-v1", status="ok", gpu_uuid=gpu, arena=arena,
                      setup=dict(arm="ar", plan_sha256="plan", slots_sha256="slots"),
                      cases=[dict(samples=slots[0], slot=0, timing=timing, sequences=[ids, ids])])

        with TemporaryDirectory(dir=ROOT / "tests") as tmp:
            path = Path(tmp) / "arm.json"
            values = (path, args, cell, arena, slots, records, 2, gpu, "ar")
            write_json(path, packet)
            self.assertEqual(ablation.validated_arm(*values)[0]["timing"]["loop_rows"], 8)
            timing["loop_rows"] = 7
            write_json(path, packet)
            with self.assertRaisesRegex(ValueError, "per-request counters"):
                ablation.validated_arm(*values)
            requests[0].update(loop_steps=3, loop_rows=3)
            timing["loop_steps"] = 7
            write_json(path, packet)
            with self.assertRaisesRegex(ValueError, "Invalid recurrent work counters"):
                ablation.validated_arm(*values)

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
