"""Per-layer KV storage for the dedicated, eager Huginn ModelRunner."""
from dataclasses import dataclass


@dataclass(frozen=True)
class HuginnKVLayout:
    depth: int
    capacity: int
    coda_depths: tuple[int, ...]

    def __post_init__(self):
        if self.capacity < 1 or self.depth < 1 or any(not 1 <= d <= self.depth for d in self.coda_depths):
            raise ValueError("Invalid Huginn KV capacity or readout depth")
        object.__setattr__(self, "coda_depths", tuple(sorted(set(self.coda_depths) | {self.depth})))

    @property
    def slots(self):
        return self.depth * self.capacity

    @property
    def coda_group(self):
        return {depth: i for i, depth in enumerate(self.coda_depths)}

    def layer_slots(self, role_layers, physical_layers):
        physical_layers = tuple(physical_layers)
        if role_layers.keys() != {"pre", "recurrent", "post"} or not all(role_layers.values()):
            raise ValueError("Compact Huginn KV requires all three attention roles")
        by_layer = {}
        for role, count in (("pre", 1), ("recurrent", self.depth), ("post", len(self.coda_depths))):
            for layer in role_layers[role]:
                layer_id = layer.layer_id
                if layer_id in by_layer:
                    raise ValueError("Compact Huginn KV requires disjoint physical layers")
                by_layer[layer_id] = self.capacity * count
        if len(physical_layers) != len(by_layer) or by_layer.keys() != set(physical_layers):
            raise ValueError("Compact Huginn KV layers do not match the runner's MHA pool")
        return tuple(by_layer[i] for i in physical_layers)


def layer_kv_bytes(layer_slots, *, heads, key_dim, value_dim, element_bytes):
    # Native page-size-one pools preserve slot zero in each physical layer.
    return sum(slots + 1 for slots in layer_slots) * heads * (key_dim + value_dim) * element_bytes


def check_kv_budget(layer_slots, available, **geometry):
    required = layer_kv_bytes(layer_slots, **geometry)
    if required > available:
        raise ValueError(f"Compact Huginn KV pool needs {required} bytes, have {available} profiled bytes")
    return required


def compact_pool_type():
    import torch
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, unwrap_write_loc
    from sglang.srt.utils.async_probe import maybe_detect_oob

    class RoleCompactMHAPool(MHATokenToKVPool):
        def __init__(self, layer_slots, **kwargs):
            self.layer_slots = tuple(layer_slots)
            super().__init__(**kwargs)

        def _create_buffers(self):
            if (self.kv_cache_layout != "nhd" or self.page_size != 1 or self.enable_custom_mem_pool
                    or len(self.layer_slots) != self.layer_num
                    or any(not 1 <= slots <= self.size for slots in self.layer_slots)):
                raise ValueError("Compact Huginn KV requires a dedicated page-size-one MHA pool")

            def buffers(dim):
                return [torch.zeros((slots + 1, self.head_num, dim), dtype=self.store_dtype, device=self.device)
                        for slots in self.layer_slots]

            self.k_buffer = buffers(self.head_dim)
            self.v_buffer = buffers(self.v_head_dim)
            self.k_data_ptrs = torch.tensor([x.data_ptr() for x in self.k_buffer],
                                            dtype=torch.uint64, device=self.device)
            self.v_data_ptrs = torch.tensor([x.data_ptr() for x in self.v_buffer],
                                            dtype=torch.uint64, device=self.device)
            self.data_ptrs = torch.cat((self.k_data_ptrs, self.v_data_ptrs))
            self.data_strides = torch.tensor(
                [x.stride(0) * x.element_size() for x in self.k_buffer + self.v_buffer],
                device=self.device,
            )

        def set_kv_buffer(self, layer, loc_info, cache_k, cache_v, k_scale=None, v_scale=None,
                          layer_id_override=None):
            # The native writer uses the arena-wide bound for debug probes.
            # Check the tighter physical bound as well, without a device sync.
            layer_id = layer.layer_id if layer_id_override is None else layer_id_override
            loc, _ = unwrap_write_loc(loc_info)
            maybe_detect_oob(loc, 0, self.layer_slots[layer_id - self.start_layer] + 1,
                             "set_kv_buffer (Huginn compact)")
            return super().set_kv_buffer(layer, loc_info, cache_k, cache_v, k_scale, v_scale, layer_id_override)

    return RoleCompactMHAPool


def load_compact_huginn_runner(args, ports, layout):
    import torch
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.mem_cache.allocator import TokenToKVPoolAllocator
    from sglang.srt.mem_cache.common import get_req_to_token_extra_context_len
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.model_executor.pool_configurator import MemoryPoolConfig

    pool_type = compact_pool_type()

    class CompactHuginnRunner(ModelRunner):
        def _resolve_memory_pool_config(self, pre_model_load_memory):
            if (self.model.spec.block_layout != "huginn_sandwich" or self.kv_cache_dtype != torch.bfloat16
                    or self.tp_size != 1 or self.pp_size != 1 or self.dp_size != 1
                    or self.page_size != 1 or self.use_mla_backend or self.is_hybrid_swa
                    or self.server_args.attention_backend != "triton" or self.server_args.enable_memory_saver
                    or self.mambaish_config is not None or self.enable_hisparse
                    or self.server_args.disaggregation_mode != "null"
                    or not self.spec_algorithm.is_none() or self.server_args.kv_canary != "none"):
                raise ValueError("Compact Huginn KV is limited to the dedicated BF16/Triton benchmark runner")
            physical = range(self.start_layer, self.start_layer + self.num_effective_layers)
            self.compact_layer_slots = layout.layer_slots(self.model.attention_layers, physical)
            self.compact_pool_geometry = dict(heads=self.model_config.get_num_kv_heads(1),
                                              key_dim=self.model_config.head_dim,
                                              value_dim=self.model_config.v_head_dim,
                                              element_bytes=self.kv_cache_dtype.itemsize)
            rows = self.server_args.max_running_requests
            context = self.model_config.context_len + get_req_to_token_extra_context_len(self.server_args)
            available = self._profile_available_bytes(pre_model_load_memory)
            # Profile both allocations against the same static budget. The
            # scheduler's actual forward workspace still needs a CUDA test.
            check_kv_budget(self.compact_layer_slots, available - (rows + 1) * context * 4,
                            **self.compact_pool_geometry)
            return MemoryPoolConfig(max_total_num_tokens=layout.slots, max_running_requests=rows,
                                    mem_fraction_static=self.mem_fraction_static)

        def _init_pools(self):
            self.req_to_token_pool = ReqToTokenPool(
                size=self.max_running_requests,
                max_context_len=self.model_config.context_len + get_req_to_token_extra_context_len(self.server_args),
                device=self.device, enable_memory_saver=False,
            )
            geometry = self.compact_pool_geometry
            self.token_to_kv_pool = pool_type(
                self.compact_layer_slots, size=self.max_total_num_tokens, page_size=1, dtype=self.kv_cache_dtype,
                head_num=geometry["heads"], head_dim=geometry["key_dim"], v_head_dim=geometry["value_dim"],
                layer_num=self.num_effective_layers, device=self.device, enable_memory_saver=False,
                start_layer=self.start_layer, end_layer=self.end_layer, enable_kv_cache_copy=False,
            )
            self.token_to_kv_pool_allocator = TokenToKVPoolAllocator(
                self.max_total_num_tokens, dtype=self.kv_cache_dtype, device=self.device,
                kvcache=self.token_to_kv_pool, need_sort=False,
            )

    runner = CompactHuginnRunner(
        model_config=ModelConfig.from_server_args(args), mem_fraction_static=args.mem_fraction_static,
        gpu_id=0, tp_rank=0, tp_size=1, moe_ep_rank=0, moe_ep_size=1, pp_rank=0, pp_size=1,
        nccl_port=ports.nccl_port, server_args=args,
    )
    runner.alloc_memory_pool()
    runner.init_attention_backends()
    runner.init_cuda_graphs()
    return runner
