"""One-query indexed DECODE using the same Triton reduction as packed EXTEND."""
import torch


class UnifiedDecode:
    def __init__(self, backend, metadata_type, max_rows):
        self.backend = backend
        self.native_metadata = backend.init_forward_metadata
        self.metadata_type = metadata_type
        self.query_ptr = torch.arange(max_rows + 1, device=backend.device, dtype=torch.int32)
        self.prefix_lens = None

    def init_metadata(self, batch):
        if not batch.forward_mode.is_decode():
            self.prefix_lens = None
            return self.native_metadata(batch)
        bs = batch.batch_size
        if batch.spec_info is not None or batch.seq_lens_sum is None or not 0 < bs < len(self.query_ptr):
            raise ValueError("Unified decode requires bounded plain decode rows")
        backend = self.backend
        # DECODE already exposes each query's full causal path, including its
        # own destination. No split-KV scratch is needed by the unified kernel.
        kv_indices = torch.empty(batch.seq_lens_sum, device=backend.device, dtype=torch.int64)
        kv_indptr = backend._fill_kv_indptr_and_indices(bs, batch.seq_lens, batch.req_pool_indices, kv_indices)
        backend.forward_metadata = self.metadata_type(
            attn_logits=None, attn_lse=None, max_extend_len=1, num_kv_splits=None,
            kv_indptr=kv_indptr, kv_indices=kv_indices, qo_indptr=self.query_ptr[:bs + 1],
            custom_mask=None, mask_indptr=None, window_kv_indptr=None, window_kv_indices=None,
            window_num_kv_splits=None, window_kv_offsets=None,
        )
        self.prefix_lens = batch.seq_lens - 1

    def forward(self, q, k, v, layer, batch, save_kv_cache=True, sinks=None):
        if (self.prefix_lens is None or sinks is not None or layer.is_cross_attention
                or (layer.sliding_window_size or -1) > 0 or layer.xai_temperature_len > 0
                or layer.k_scale is not None or layer.v_scale is not None
                or layer.logit_capping_method != "tanh"):
            raise ValueError("Unified decode requires prepared, unquantized full self-attention")
        backend = self.backend
        pool = backend.token_to_kv_pool
        if save_kv_cache:
            pool.set_kv_buffer(layer, batch.out_cache_loc, k, v)
        meta = backend.forward_metadata
        q = q.reshape(batch.batch_size, layer.tp_q_head_num, layer.qk_head_dim)
        output = q.new_empty((len(q), layer.tp_q_head_num, layer.v_head_dim))
        backend.extend_attention_fwd_unified(
            q, output, pool.get_key_buffer(layer.layer_id), pool.get_value_buffer(layer.layer_id), 1.0, 1.0,
            meta.qo_indptr, meta.kv_indptr, meta.kv_indices, self.prefix_lens, 1,
            sm_scale=layer.scaling, logit_cap=layer.logit_cap, is_causal=True,
        )
        return output.flatten(1)


def install_unified_decode(runner, max_rows):
    from sglang.srt.layers.attention.triton_backend import ForwardMetadata, TritonAttnBackend

    backend = runner.attn_backend
    if (type(backend) is not TritonAttnBackend or not backend.enable_deterministic or backend.use_mla
            or (backend.sliding_window_size or -1) > 0 or backend.use_sliding_window_kv_pool
            or runner.decode_cuda_graph_runner is not None or max_rows < 1):
        raise ValueError("Unified decode needs the deterministic eager SGLang Triton MHA backend")
    if hasattr(backend, "unified_decode"):
        raise ValueError("Unified decode is already installed")
    adapter = UnifiedDecode(backend, ForwardMetadata, max_rows)
    backend.unified_decode = adapter
    backend.init_forward_metadata = adapter.init_metadata
    backend.forward_decode = adapter.forward
