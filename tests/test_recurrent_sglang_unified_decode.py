from types import SimpleNamespace
from unittest import TestCase, skipIf
from unittest.mock import Mock

try:
    import torch
except ImportError:
    torch = None


@skipIf(torch is None, "PyTorch is required for unified metadata tests")
class UnifiedDecodeTests(TestCase):
    def test_decode_lowers_one_query_per_full_path_and_writes_before_reading(self):
        from bench.recurrent.sglang_unified_decode import UnifiedDecode

        keys = torch.zeros(10, 1, 2)
        values = torch.zeros_like(keys)
        pool = SimpleNamespace(
            get_key_buffer=lambda layer: keys,
            get_value_buffer=lambda layer: values,
        )
        pool.set_kv_buffer = Mock(side_effect=lambda _, slots, k, v: (
            keys.index_copy_(0, slots, k), values.index_copy_(0, slots, v),
        ))
        batch = SimpleNamespace(forward_mode=SimpleNamespace(is_decode=lambda: True), batch_size=2,
                                spec_info=None, seq_lens_sum=5, seq_lens=torch.tensor([2, 3], dtype=torch.int32),
                                req_pool_indices=torch.tensor([8, 4]), out_cache_loc=torch.tensor([6, 7]))

        def fill(size, lengths, rows, indices):
            self.assertEqual((size, lengths.tolist(), rows.tolist()), (2, [2, 3], [8, 4]))
            self.assertEqual(indices.dtype, torch.int64)
            indices[:] = torch.tensor([1, 6, 1, 6, 7])
            return torch.tensor([0, 2, 5], dtype=torch.int32)

        def attend(q, out, k, v, _, __, qo_ptr, kv_ptr, slots, prefix, width, **kwargs):
            self.assertEqual(tuple(q.shape), (2, 1, 2))
            self.assertEqual((qo_ptr.tolist(), kv_ptr.tolist(), slots.tolist(), prefix.tolist(), width),
                             ([0, 1, 2], [0, 2, 5], [1, 6, 1, 6, 7], [1, 2], 1))
            self.assertEqual(kwargs, dict(sm_scale=0.5, logit_cap=0.0, is_causal=True))
            self.assertEqual(k[6].tolist(), [[11, 12]])
            self.assertEqual(v[6:8].tolist(), [[[21, 22]], [[23, 24]]])
            out.copy_(v[batch.out_cache_loc])

        backend = SimpleNamespace(device="cpu", init_forward_metadata=Mock(), _fill_kv_indptr_and_indices=fill,
                                  token_to_kv_pool=pool, extend_attention_fwd_unified=attend)
        adapter = UnifiedDecode(backend, SimpleNamespace, 4)
        adapter.init_metadata(batch)
        self.assertIsNone(backend.forward_metadata.attn_logits)
        self.assertIsNone(backend.forward_metadata.num_kv_splits)
        layer = SimpleNamespace(layer_id=0, tp_q_head_num=1, qk_head_dim=2, v_head_dim=2, scaling=0.5,
                                logit_cap=0.0, logit_capping_method="tanh", k_scale=None, v_scale=None,
                                sliding_window_size=-1, xai_temperature_len=0, is_cross_attention=False)
        q, k, v = torch.zeros(2, 2), torch.tensor([[[11., 12.]], [[13., 14.]]]), torch.tensor([
            [[21., 22.]], [[23., 24.]],
        ])
        self.assertEqual(adapter.forward(q, k, v, layer, batch).tolist(), [[21, 22], [23, 24]])
        self.assertEqual(adapter.forward(q, None, None, layer, batch, False).tolist(), [[21, 22], [23, 24]])
        pool.set_kv_buffer.assert_called_once()
        other = SimpleNamespace(forward_mode=SimpleNamespace(is_decode=lambda: False))
        adapter.init_metadata(other)
        backend.init_forward_metadata.assert_called_once_with(other)
        with self.assertRaisesRegex(ValueError, "prepared"):
            adapter.forward(q, None, None, layer, batch, False)
        with self.assertRaisesRegex(ValueError, "plain decode"):
            adapter.init_metadata(SimpleNamespace(**(vars(batch) | {"spec_info": object()})))
