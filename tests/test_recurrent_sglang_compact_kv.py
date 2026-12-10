import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import TestCase, skipUnless

from bench.recurrent.sglang_compact_kv import HuginnKVLayout, check_kv_budget, layer_kv_bytes


def roles(pre, recurrent, post):
    return {role: tuple(SimpleNamespace(layer_id=i) for i in ids)
            for role, ids in zip(("pre", "recurrent", "post"), (pre, recurrent, post), strict=True)}


class CompactLayoutTests(TestCase):
    def test_each_physical_layer_uses_the_correct_timeline_extent(self):
        layout = HuginnKVLayout(32, 10, (8, 4, 8, 16))
        self.assertEqual(layout.coda_group, {4: 0, 8: 1, 16: 2, 32: 3})
        self.assertEqual(layout.slots, 320)
        physical = roles((2, 3), (4, 5, 6, 7), (8, 9))
        self.assertEqual(layout.layer_slots(physical, iter(range(2, 10))),
                         (10, 10, 320, 320, 320, 320, 40, 40))
        self.assertEqual(layout.layer_slots(physical, reversed(range(2, 10))),
                         (40, 40, 320, 320, 320, 320, 10, 10))

    def test_invalid_roles_and_range_are_rejected(self):
        layout = HuginnKVLayout(4, 20, ())
        with self.assertRaisesRegex(ValueError, "disjoint"):
            layout.layer_slots(roles((0,), (0, 1), (2,)), range(3))
        with self.assertRaisesRegex(ValueError, "do not match"):
            layout.layer_slots(roles((0,), (1,), (2,)), range(4))
        with self.assertRaisesRegex(ValueError, "do not match"):
            layout.layer_slots(roles((0,), (1,), (2,)), (0, 1, 2, 2))
        with self.assertRaisesRegex(ValueError, "three attention roles"):
            layout.layer_slots(roles((), (0, 1), (2,)), range(3))
        with self.assertRaisesRegex(ValueError, "readout depth"):
            HuginnKVLayout(4, 20, (0,))

    def test_budget_includes_reserved_pad_slot_per_layer(self):
        slots = (20, 80, 20)
        dims = dict(heads=2, key_dim=16, value_dim=12, element_bytes=2)
        needed = (21 + 81 + 21) * 2 * (16 + 12) * 2
        self.assertEqual(layer_kv_bytes(slots, **dims), needed)
        self.assertEqual(check_kv_budget(slots, needed, **dims), needed)
        with self.assertRaisesRegex(ValueError, f"needs {needed} bytes"):
            check_kv_budget(slots, needed - 1, **dims)


@skipUnless(os.environ.get("RECURRENT_COMPACT_CPU"), "Set RECURRENT_COMPACT_CPU with SGLang installed")
class CompactNativeCPU(TestCase):
    def test_native_allocator_and_writer_use_per_layer_buffers(self):
        import torch
        from sglang.srt.mem_cache.allocator import TokenToKVPoolAllocator

        from bench.recurrent.sglang_compact_kv import compact_pool_type

        layer_slots = (3, 9, 6)
        pool = compact_pool_type()(
            layer_slots, size=9, page_size=1, dtype=torch.bfloat16, head_num=2, head_dim=4, v_head_dim=4,
            layer_num=3, device="cpu", start_layer=3, end_layer=6, enable_memory_saver=False,
            enable_alt_stream=False,
        )
        allocator = TokenToKVPoolAllocator(9, dtype=torch.bfloat16, device="cpu", kvcache=pool, need_sort=False)
        lease = allocator.alloc(9)
        self.assertEqual(lease.tolist(), list(range(1, 10)))
        self.assertIsNone(allocator.alloc(1))

        for layer_id, n in enumerate(layer_slots, 3):
            layer = SimpleNamespace(layer_id=layer_id)
            k, v = pool.get_kv_buffer(layer_id)
            self.assertEqual(k.shape, (n + 1, 2, 4))
            self.assertEqual(v.shape, (n + 1, 2, 4))
            val = torch.full((1, 2, 4), layer_id, dtype=torch.bfloat16)
            pool.set_kv_buffer(layer, lease[n - 1:n], val, val + 10)
            self.assertTrue(torch.equal(k[n:n + 1], val))
            self.assertTrue(torch.equal(v[n:n + 1], val + 10))
            self.assertFalse(bool(k[:n].any() or v[:n].any()))
        self.assertEqual(sum(pool.get_kv_size_bytes()),
                         layer_kv_bytes(layer_slots, heads=2, key_dim=4, value_dim=4, element_bytes=2))
        allocator.free(lease)
        self.assertEqual(allocator.available_size(), 9)


@skipUnless(os.environ.get("RECURRENT_COMPACT_HUGINN"), "Set RECURRENT_COMPACT_HUGINN for CUDA compact KV")
class CompactHuginnCudaTest(TestCase):
    def test_native_pools_honor_per_layer_extents_and_batch_tokens(self):
        import torch

        from bench.common import ROOT, UPSTREAM, git_revision, write_json
        from bench.recurrent.policies import GreedyPipeline
        from bench.recurrent.runtime import Request, Runtime
        from bench.recurrent.sglang_huginn import load_sglang_huginn, verify_huginn_backend

        backend = Path(os.environ.get("RECURRENT_HUGINN_BACKEND_REPO", ROOT / "local/huginn_backends/loopspec"))
        verify_huginn_backend(backend, loopspec_commit=git_revision(UPSTREAM["loopspec"]),
                              copyloop_commit=git_revision(UPSTREAM["copyloop"]))
        self.assertEqual(torch.cuda.device_count(), 1)
        # Run the same test in fresh processes for rectangular and compact
        # so ModelRunner's process-global distributed state is not reused.
        compact = os.environ.get("RECURRENT_HUGINN_KV", "compact") == "compact"
        sharing = os.environ.get("RECURRENT_HUGINN_SHARE_PROMPT_KV") == "1"
        sys.path.insert(0, str(backend))
        try:
            ex = load_sglang_huginn(os.environ["RECURRENT_COMPACT_HUGINN"], 32, 78, 48,
                                   coda_depths=(4, 8), context=2048, seed=0, deterministic=True,
                                   compact_kv=compact, share_prompt_kv=sharing)
        finally:
            sys.path.pop(0)
        pool = ex.bridge.runner.token_to_kv_pool
        for role, timelines in (("pre", 1), ("recurrent", 32), ("post", 3)):
            for layer in ex.model.attention_layers[role]:
                k, v = pool.get_kv_buffer(layer.layer_id)
                expected = 78 * timelines if compact else pool.size
                self.assertEqual((len(k), len(v)), (expected + 1, expected + 1))

        requests = [Request("short", (101, 202, 303), 8), Request("long", (101, 202, 303), 8),
                    Request("other", (303, 404, 505, 606), 8)]
        runtime = Runtime(ex, 3, 48)
        ar = runtime.run(requests, lambda r: GreedyPipeline(r, 32))
        shallow = runtime.run(requests, lambda r: GreedyPipeline(r, 32, (4, 8)))
        for result in (ar, shallow):
            self.assertEqual(result.max_forward_requests, 3)
        self.assertEqual(ex.reused_prompt_requests, 2 if sharing else None)
        ar_tokens = {k: v.tokens for k, v in ar.requests.items()}
        self.assertEqual(ar_tokens, {k: v.tokens for k, v in shallow.requests.items()})
        self.assertEqual(sorted(ex.free), list(range(ex.capacity)))
        trace = os.environ.get("RECURRENT_HUGINN_KV_TRACE")
        if trace:
            path = Path(trace)
            self.assertFalse(path.exists())
            write_json(path, dict(
                compact=compact, shared_prompt_kv=sharing, reused_requests=ex.reused_prompt_requests,
                gpu_uuid=str(torch.cuda.get_device_properties(0).uuid),
                max_forward_requests=ar.max_forward_requests,
                prompt_ids={r.request_id: r.prompt for r in requests}, output_tokens=ar_tokens,
                cache_bytes=int(sum(pool.get_kv_size_bytes())),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            ))
        print("compact-Huginn-token-parity", ar_tokens)
