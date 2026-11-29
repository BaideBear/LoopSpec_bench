from types import SimpleNamespace
from unittest import TestCase, skipIf

try:
    import torch
except ImportError:
    torch = None

@skipIf(torch is None, "requires torch")
class PackLoopAttentionReplayTests(TestCase):
    def test_replay_uses_same_ragged_causal_paths_in_each_layout(self):
        from bench.recurrent.packloop_attention_replay import replay_rows
        from bench.recurrent.sglang_compat import PackedRow

        packs = (PackedRow((81, 82, 83), (1,), (2, 3, 4)),
                 PackedRow((91, 92), (5, 6), (7, 8)))
        layouts = replay_rows(packs)
        for name, groups in layouts.items():
            seen = {}
            for indices, rows in groups:
                if name.startswith("decode"):
                    items = ((r.token, r.kv_path) for r in rows)
                else:
                    items = ((token, row.prefix + row.writes[:j + 1])
                             for row in rows for j, token in enumerate(row.tokens))
                seen.update(zip(indices, items, strict=True))
                if name == "singleton_extend":
                    self.assertTrue({s for r in rows for s in r.prefix}.isdisjoint(
                        {s for r in rows for s in r.writes}))
            self.assertEqual([seen[i] for i in range(5)],
                             [(81, (1, 2)), (82, (1, 2, 3)), (83, (1, 2, 3, 4)),
                              (91, (5, 6, 7)), (92, (5, 6, 7, 8))])
        self.assertEqual([len(indices) for indices, _ in layouts["decode_by_offset"]], [2, 2, 1])

    def test_keeps_query_order_and_rejects_a_bad_same_layout_control(self):
        from bench.recurrent.packloop_attention_replay import replay_attention
        from bench.recurrent.sglang_compat import PackedRow

        keys = torch.arange(10, dtype=torch.float16).reshape(10, 1, 1)
        values = keys * 2
        packed = (PackedRow((81, 82), (1,), (2, 3)), PackedRow((91,), (5, 6), (7,)))
        q = torch.tensor([[12], [14], [19]], dtype=torch.float16)
        expected = torch.tensor([[18], [26], [55]], dtype=torch.float16)
        layer = SimpleNamespace(layer_id=41, k_scale=None, v_scale=None)
        self_test = self

        def attend(q, k, v, _layer, batch, save_kv_cache):
            self_test.assertFalse(save_kv_cache)
            self_test.assertIs(backend.batch, batch)
            self_test.assertTrue(torch.equal(k, keys[[path[-1] for path in batch.paths]]))
            self_test.assertTrue(torch.equal(v, values[[path[-1] for path in batch.paths]]))
            extra = int(batch.kind == "decode" and len(batch.paths) == 2)
            return q + torch.stack([values[list(path)].sum() for path in batch.paths]).unsqueeze(-1) + extra

        backend = SimpleNamespace(forward_decode=attend, forward_extend=attend)
        backend.init_forward_metadata = lambda batch: setattr(backend, "batch", batch)
        pool = SimpleNamespace(get_kv_buffer=lambda layer_id: (keys, values))
        bridge = SimpleNamespace(mapping=torch.empty(0), runner=SimpleNamespace(attn_backend=backend,
                                                                                 token_to_kv_pool=pool))
        bridge._stage = lambda rows: SimpleNamespace(kind="decode", paths=[row.kv_path for row in rows])
        bridge._stage_extend = lambda rows: SimpleNamespace(
            kind="extend", paths=[row.prefix + row.writes[:i + 1] for row in rows for i in range(len(row.tokens))]
        )
        result = replay_attention(bridge, packed, [(layer, q, expected)], [2, 1, 0])
        self.assertEqual(result[41]["decode_by_offset"], {"changed": [1, 0, 1], "max_abs": [1, 0, 1]})
        for layout in ("decode_flat", "singleton_extend", "packed_extend"):
            self.assertEqual(result[41][layout], {"changed": [0, 0, 0], "max_abs": [0, 0, 0]})
        with self.assertRaisesRegex(RuntimeError, "Same-layout replay"):
            replay_attention(bridge, packed, [(layer, q, expected + 1)], [0])
