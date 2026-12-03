from contextlib import nullcontext
from dataclasses import replace
from importlib.util import find_spec
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import Mock

from bench.recurrent.forest_layout import plan_forest_layout
from bench.recurrent.runtime import Lane

try:
    import torch
except ImportError:
    torch = None


def branched(prefix=(1,), destinations=(8, 9, 10, 11, 12)):
    parents = (None, 0, 0, 1, 2)
    paths, lanes, rows = [], [], []
    for i, parent in enumerate(parents):
        path = (prefix if parent is None else paths[parent]) + (destinations[i],)
        paths.append(path)
        lanes.append(Lane(("a", i), None if parent is None else ("a", parent), len(path)-1, 20+i, 1,
                          tree_pack=True))
        rows.append(SimpleNamespace(request_id="a", token=20+i, position=len(path)-1, kv_path=path))
    return tuple(lanes), tuple(rows)


class ForestLayoutTests(TestCase):
    def test_branch_partition_preserves_every_physical_causal_path(self):
        lanes, rows = branched()
        plan = plan_forest_layout(lanes, rows)
        self.assertEqual(plan.order, (0, 1, 3, 2, 4))
        self.assertEqual(len(plan.rows), 2)
        reconstructed = [row.prefix + row.writes[:i+1] for row in plan.rows for i in range(len(row.writes))]
        self.assertEqual([reconstructed[i] for i in plan.inverse], [r.kv_path for r in rows])
        self.assertEqual(plan.rows[1].prefix, (1, 8))
        self.assertEqual(plan.shared_prefix_reads, 6)

    def test_rejects_cross_request_loop_and_branch_dependencies_and_duplicate_writes(self):
        lanes, rows = branched()
        bad = [
            (lanes, (rows[0], SimpleNamespace(**(vars(rows[1]) | {"kv_path": (2, 8, 9)})), *rows[2:])),
            ((lanes[0], replace(lanes[1], loop=2), *lanes[2:]), rows),
            ((lanes[0], replace(lanes[1], key=("b", 1), parent=None), *lanes[2:]),
             (rows[0], SimpleNamespace(**(vars(rows[1]) | {"request_id": "b"})), *rows[2:])),
            (lanes, (*rows[:2], SimpleNamespace(**(vars(rows[2]) | {"kv_path": (1, 8, 9)})), *rows[3:])),
        ]
        for case in bad:
            with self.subTest(case=case), self.assertRaises(ValueError):
                plan_forest_layout(*case)

    def test_identical_tokens_from_two_requests_remain_distinct(self):
        lanes, rows = branched()
        other = replace(lanes[0], key=("b", 0))
        other_row = SimpleNamespace(**(vars(rows[0]) | {"request_id": "b", "kv_path": (1, 31)}))
        plan = plan_forest_layout((lanes[0], other), (rows[0], other_row))
        self.assertEqual(len(plan.rows), 2)
        self.assertEqual(plan.order, (0, 1))


@skipUnless(torch is not None, "Bridge restoration requires torch")
class ForestBridgeTests(TestCase):
    def test_bridge_restores_hidden_positions_and_injection_to_policy_order(self):
        from test_recurrent_sglang_compat import SGLangCompatTests

        helper = SGLangCompatTests()
        helper.setUp()
        bridge = helper.bridge
        adapter = SimpleNamespace(prepare=Mock(return_value="plan"), scope=Mock(return_value=nullcontext()))
        bridge.runner.attn_backend = SimpleNamespace(native_packloop=adapter)
        bridge.runner.model = SimpleNamespace(attention_layers={"recurrent": [1, 2]})
        seen = []

        def forward(batch):
            seen.append(batch)
            return SimpleNamespace(logits_output=SimpleNamespace(
                hidden=batch.hidden_states + batch.input_ids[:, None], positions=batch.positions,
                injected=batch.injected))

        bridge.runner.forward = forward
        lanes, rows = branched()
        hidden, injected = torch.arange(20).view(5, 4), torch.arange(20, 40).view(5, 4)
        out = bridge.core_lanes(lanes, rows, hidden, injected)
        self.assertTrue(torch.equal(out.hidden, hidden + torch.arange(20, 25)[:, None]))
        self.assertTrue(torch.equal(out.injected, injected))
        self.assertEqual(out.positions.tolist(), [1, 2, 2, 3, 3])
        self.assertEqual(seen[0].input_ids.tolist(), [20, 21, 23, 22, 24])
        self.assertEqual(seen[0].extend_prefix_lens_cpu, [1, 2])
        adapter.scope.assert_called_once_with("plan", expected_calls=2)
        self.assertEqual(bridge.forest_layout_counts, dict(forwards=1, cells=5, chains=2, same_forward_ancestor_reads=6))

    def test_no_fallback_to_ordinary_extend_with_unpublished_prefix(self):
        from test_recurrent_sglang_compat import SGLangCompatTests

        helper = SGLangCompatTests()
        helper.setUp()
        with self.assertRaisesRegex(ValueError, "native attention adapter"):
            helper.bridge.core_lanes(*branched(), torch.zeros((5, 4)))
        self.assertFalse(helper.calls)


CUDA = torch is not None and torch.cuda.is_available() and find_spec("sglang") is not None


@skipUnless(CUDA, "Forest attention oracle requires CUDA and SGLang")
class ForestPackingCUDATests(TestCase):
    def test_same_forward_branch_prefixes_match_native_decode_bit_for_bit(self):
        from sglang.srt.layers.attention.triton_ops.decode_attention import decode_attention_fwd_normal
        from bench.recurrent.sglang_native_packloop import NativePackLoop
        from bench.recurrent.sglang_native_packloop_kernel import launch_packed

        lanes, rows = branched(tuple(range(1, 255)), (300, 301, 302, 303, 304))
        layout = plan_forest_layout(lanes, rows)
        generator = torch.Generator(device="cuda").manual_seed(20261203)
        for dtype, heads, width in ((torch.float16, 16, 128), (torch.bfloat16, 55, 96)):
            with self.subTest(dtype=dtype):
                q, k, v = [torch.randn((5, heads, width), generator=generator, device="cuda", dtype=dtype) for _ in range(3)]
                kb, vb = [torch.randn((320, heads, width), generator=generator, device="cuda", dtype=dtype) for _ in range(2)]
                writes = torch.tensor([r.kv_path[-1] for r in rows], device="cuda")

                def publish(layer, indices, keys, values):
                    kb.index_copy_(0, indices, keys)
                    vb.index_copy_(0, indices, values)

                pool = SimpleNamespace(get_kv_buffer=lambda _: (kb, vb), set_kv_buffer=publish)
                adapter = NativePackLoop(SimpleNamespace(forward_extend=None, token_to_kv_pool=pool, max_kv_splits=2), launch_packed)
                packed = adapter.prepare(layout.rows, "cuda")
                ptr = torch.tensor([0, *torch.tensor([len(r.kv_path) for r in rows]).cumsum(0).tolist()], device="cuda", dtype=torch.int32)
                slots = torch.tensor([s for r in rows for s in r.kv_path], device="cuda", dtype=torch.int64)
                counts = torch.tensor([(len(r.kv_path)+255)//256 for r in rows], device="cuda", dtype=torch.int32)
                scratch = torch.empty((5, heads, 2, width), device="cuda", dtype=torch.float32)
                lse = torch.empty((5, heads, 2), device="cuda", dtype=torch.float32)
                expected = torch.empty_like(q)
                publish(None, writes, k, v)
                decode_attention_fwd_normal(q, kb, vb, expected, ptr, slots, scratch, lse, counts, 2, width**-.5, 1.0)
                # The tree adapter must republish current K/V before a sibling
                # reads its shared ancestor. Uninitialized reads would produce NaNs.
                kb[writes] = float("nan")
                vb[writes] = float("nan")
                order = torch.tensor(layout.order, device="cuda")
                inverse = torch.tensor(layout.inverse, device="cuda")
                layer = SimpleNamespace(layer_id=0, scaling=width**-.5, tp_q_head_num=heads, qk_head_dim=width,
                                        is_cross_attention=False, logit_cap=0, sliding_window_size=None,
                                        xai_temperature_len=0, k_scale=None, v_scale=None)
                batch = SimpleNamespace(forward_mode=SimpleNamespace(is_extend=lambda: True), out_cache_loc=writes[order])
                with adapter.scope(packed, expected_calls=1):
                    actual = adapter.forward(q[order], k[order], v[order], layer, batch).view_as(q)[inverse]
                self.assertTrue(torch.equal(actual, expected))
