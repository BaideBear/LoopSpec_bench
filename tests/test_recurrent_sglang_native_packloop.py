from importlib.util import find_spec
from itertools import accumulate
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import Mock

try:
    import torch
except ImportError:
    torch = None


CUDA_SGLANG = torch is not None and torch.cuda.is_available() and find_spec("sglang") is not None


@skipUnless(torch is not None, "PackLoop metadata requires PyTorch")
class NativePackLoopTests(TestCase):
    def test_plan_splits_ragged_chains_at_native_partition_boundaries(self):
        from bench.recurrent.sglang_native_packloop import plan_geometry

        groups, lengths = plan_geometry(((254, 5), (0, 3), (31, 2)))
        self.assertEqual(groups, [(0, 0, 255, 2, 256), (0, 2, 257, 2, 160), (0, 4, 259, 1, 160),
                                  (259, 5, 1, 2, 32), (259, 7, 3, 1, 32),
                                  (262, 8, 32, 1, 32), (262, 9, 33, 1, 64)])
        self.assertEqual(lengths, [255, 256, 257, 258, 259, 1, 2, 3, 32, 33])
        for extents in ((), ((-1, 2),), ((2, 0),)):
            with self.subTest(extents=extents), self.assertRaises(ValueError):
                plan_geometry(extents)

    def test_scoped_dispatch_requires_real_kernel_calls_and_always_clears_state(self):
        from bench.recurrent.sglang_native_packloop import NativePackLoop

        native, launch, write = Mock(), Mock(), Mock()
        q = torch.ones((1, 1, 4), dtype=torch.float16)
        kv = torch.empty((8, 1, 4), dtype=q.dtype)
        pool = SimpleNamespace(get_kv_buffer=lambda _: (kv, kv), set_kv_buffer=write)
        adapter = NativePackLoop(SimpleNamespace(forward_extend=native, token_to_kv_pool=pool, max_kv_splits=1),
                                 launch)
        row = SimpleNamespace(prefix=(2,), writes=(5,))
        plan = adapter.prepare((row,), q.device)
        layer = SimpleNamespace(layer_id=0, scaling=0.5, tp_q_head_num=1, qk_head_dim=4, is_cross_attention=False,
                                logit_cap=0, sliding_window_size=None, xai_temperature_len=0, k_scale=None, v_scale=None)
        batch = SimpleNamespace(forward_mode=SimpleNamespace(is_extend=lambda: True),
                                out_cache_loc=torch.tensor([5]))
        with self.assertRaisesRegex(ValueError, "did not dispatch"):
            with adapter.scope(plan, expected_calls=1):
                pass
        # No reliance on object identity or nonstandard ForwardBatch attributes.
        with adapter.scope(plan, expected_calls=1):
            with self.assertRaisesRegex(ValueError, "Nested"):
                with adapter.scope(plan):
                    pass
            self.assertEqual(adapter.forward(q, q, q, layer, batch).shape, (1, 4))
        write.assert_called_once_with(layer, batch.out_cache_loc, q, q)
        launch.assert_called_once()
        self.assertIsNone(adapter.active)
        self.assertIs(adapter.forward(q, q, q, layer, batch), native.return_value)
        native.assert_called_once()
        with self.assertRaisesRegex(RuntimeError, "failed"):
            with adapter.scope(plan):
                raise RuntimeError("failed")
        self.assertIsNone(adapter.active)

    @skipUnless(CUDA_SGLANG, "Native attention oracle requires SGLang on CUDA")
    def test_packed_outputs_equal_native_split_kv_attention(self):
        from sglang.srt.layers.attention.triton_ops.decode_attention import decode_attention_fwd_normal

        from bench.recurrent.sglang_native_packloop import NativePackLoop
        from bench.recurrent.sglang_native_packloop_kernel import launch_packed

        generator = torch.Generator(device="cuda").manual_seed(741)
        extents = ((0, 3), (31, 4), (251, 8), (508, 8), (1022, 3), (2046, 5))
        ranges = tuple(accumulate((p + n for p, n in extents), initial=0))
        positions = torch.randperm(ranges[-1], generator=generator, device="cuda", dtype=torch.int64).tolist()
        rows = [SimpleNamespace(prefix=tuple(positions[start:start + p]),
                                writes=tuple(positions[start + p:start + p + n]))
                for start, (p, n) in zip(ranges[:-1], extents, strict=True)]
        native_slots = torch.tensor(
            [slot for row in rows for i in range(len(row.writes)) for slot in (*row.prefix, *row.writes[:i + 1])],
            device="cuda", dtype=torch.int64,
        )
        max_splits = 9
        adapter = NativePackLoop(SimpleNamespace(forward_extend=None, max_kv_splits=max_splits), launch_packed)
        groups, slots, ptr, splits = adapter.prepare(rows, "cuda")
        queries = sum(n for _, n in extents)
        self.assertLess(len(groups), queries)
        for dtype, heads, dim in ((torch.float16, 16, 128), (torch.bfloat16, 55, 96)):
            with self.subTest(dtype=dtype):
                q, k, v = (torch.randn((n, heads, dim), dtype=dtype, device="cuda", generator=generator)
                           for n in (queries, ranges[-1], ranges[-1]))
                scratch = torch.empty((queries, heads, max_splits, dim), device="cuda", dtype=torch.float32)
                lse = torch.empty_like(scratch[..., 0], memory_format=torch.contiguous_format)
                expected, actual = torch.empty_like(q), torch.empty_like(q)
                scale = dim ** -0.5
                decode_attention_fwd_normal(q, k, v, expected, ptr, native_slots, scratch, lse, splits,
                                            max_splits, scale, 1.0)
                launch_packed(q, k, v, groups, slots, ptr, splits, scratch, lse, actual, scale)
                self.assertTrue(torch.equal(actual, expected))

    @skipUnless(CUDA_SGLANG and all(os.getenv(key) for key in
                ("RECURRENT_NATIVE_PACKLOOP_ASSETS", "RECURRENT_NATIVE_PACKLOOP_REFERENCE")),
                "Ouro integration requires pinned A800 assets and the expanded HF reference")
    def test_real_ouro_ragged_batch_matches_native_ar_and_independent_hf(self):
        from bench.common import MODELS, UPSTREAM, read_json
        from bench.recurrent.benchmark import token_difference
        from bench.recurrent.matrix import load_reference, OURO_DEPTH
        from bench.recurrent.packloop import PackLoopFixed
        from bench.recurrent.policies import GreedyPipeline
        from bench.recurrent.runtime import Request, Runtime
        from bench.recurrent.sglang_ouro import load_sglang_ouro

        self.assertEqual(torch.cuda.device_count(), 1)
        model = "ouro-2.6b"
        path = Path(os.environ["RECURRENT_NATIVE_PACKLOOP_ASSETS"]) / "models" / MODELS[model]
        manifest = read_json(path / "benchmark_manifest.json")
        self.assertTrue(manifest["weights_verified"])
        reference = Path(os.environ["RECURRENT_NATIVE_PACKLOOP_REFERENCE"])
        records = load_reference(reference, model, manifest["manifest_sha256"], 128,
                                 job_id="reference_ouro-2.6b_expanded")
        keys = [f"gsm8k:{i}" for i in range(8, 16)]
        requests = [Request(key, records[key][0], 128) for key in keys]
        rows = len(requests) * OURO_DEPTH * 8
        capacity = sum(len(r.prompt) + r.max_new_tokens for r in requests) + rows
        sys.path.insert(0, str(UPSTREAM["loopspec"]))
        try:
            executor = load_sglang_ouro(path, OURO_DEPTH, capacity, rows, deterministic=True, native_packloop=True)
        finally:
            sys.path.pop(0)
        adapter = executor.bridge.runner.attn_backend.native_packloop
        runtime = Runtime(executor, len(requests), rows)
        expected = [records[key][1] for key in keys]
        for width, packed in ((0, False), (3, True), (3, False), (8, True), (8, False)):
            with self.subTest(width=width, packed=packed):
                before = adapter.kernel_calls
                policy = ((lambda r: GreedyPipeline(r, OURO_DEPTH)) if not width else
                          (lambda r: PackLoopFixed(r, OURO_DEPTH, 1, width=width, packed=packed)))
                run = runtime.run(requests, policy)
                actual = [run.requests[key].tokens for key in keys]
                if not width:
                    shared_ar = actual
                self.assertEqual(run.max_forward_requests, len(requests))
                launches = adapter.kernel_calls - before
                self.assertEqual(launches > 0, packed)
                self.assertIsNone(adapter.active)
                for key, got, hf, ar in zip(keys, actual, expected, shared_ar, strict=True):
                    with self.subTest(key=key):
                        self.assertIsNone(token_difference(got, ar))
                        self.assertIsNone(token_difference(got, hf))
                print(f"Ouro-2.6B B=8 width={width} packed={packed}: native kernel calls={launches}", flush=True)
