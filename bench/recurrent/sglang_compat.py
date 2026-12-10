"""Batched recurrent decode bridge for LoopSpec's SGLang ModelRunner."""
from contextlib import nullcontext
from copy import copy
from dataclasses import dataclass
from itertools import accumulate, chain, groupby

import torch


@dataclass(frozen=True)
class DecodeRow:
    request_id: str
    token: int
    position: int
    kv_path: tuple[int, ...]  # Full visible path; the last slot is this row's write.


@dataclass(frozen=True)
class PackedRow:
    tokens: tuple[int, ...]
    prefix: tuple[int, ...]
    writes: tuple[int, ...]


def pack_causal_lanes(lanes, rows):
    """One causal chain per request/loop; preserve the caller's cell order."""
    seen = set()
    packed = []
    for key, group in groupby(zip(lanes, rows, strict=True), lambda pair: (pair[0].key[0], pair[0].loop)):
        if key in seen:
            raise ValueError("Each packed request/loop must be one contiguous group")
        seen.add(key)
        members = tuple(group)
        tokens, writes = [], []
        prev_lane = prev = None
        for lane, row in members:
            if (row.request_id != lane.key[0] or row.position != lane.position or row.token != lane.token
                    or len(row.kv_path) != row.position + 1 or not row.kv_path):
                raise ValueError("Packed cell does not match its causal path")
            if prev is not None and (lane.parent != prev_lane.key or row.kv_path[:-1] != prev.kv_path):
                raise ValueError("Packed cells must extend their predecessor, not branch")
            tokens.append(row.token)
            writes.append(row.kv_path[-1])
            prev_lane, prev = lane, row
        packed.append(PackedRow(tuple(tokens), members[0][1].kv_path[:-1], tuple(writes)))
    return packed


class SGLangRecurrentDecode:
    """Stage one cross-request role call into worker-leased SGLang mapping rows.

    Only the scheduler owns branch lifetimes and verifies KV ancestry. This
    adapter owns neither the physical KV slots nor the mapping-row lease. A
    worker must serialize calls on one CUDA stream and keep the lease alive.
    """

    def __init__(self, runner, mapping_rows):
        from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardBatch, ForwardMode
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        if runner.server_args.page_size != 1 or runner.server_args.attention_backend != "triton":
            raise ValueError("Recurrent decode requires the pinned page-size-one Triton backend")
        if runner.decode_cuda_graph_runner is not None:
            raise ValueError("This bridge is eager-only; the single-request graph allocator cannot be reused")
        self.runner, self.batch_type = runner, ForwardBatch
        self.mode, self.extend_mode, self.capture_mode = ForwardMode.DECODE, ForwardMode.EXTEND, CaptureHiddenMode.NULL
        self.spec_algorithm = SpeculativeAlgorithm.NONE
        self.mapping = runner.req_to_token_pool.req_to_token
        rows = tuple(mapping_rows)
        if not rows or len(set(rows)) != len(rows) or min(rows) < 0 or max(rows) >= self.mapping.shape[0]:
            raise ValueError("Mapping rows must be a nonempty, unique, in-bounds worker lease")
        self.row_ids = torch.tensor(rows, dtype=torch.int64, device=self.mapping.device)
        self.kv_capacity = runner.token_to_kv_pool_allocator.size
        self.cyclic_native_verifier = getattr(runner.server_args, "enable_deterministic_inference", False)

    def _stage(self, rows):
        if not 0 < len(rows) <= self.row_ids.numel():
            raise ValueError("Decode rows exceed the mapping lease")
        lengths = [row.position + 1 for row in rows]
        width = max(lengths)
        if width > self.mapping.shape[1]:
            raise ValueError("Decode path exceeds the context capacity")
        if any(not row.request_id or row.position < 0 or len(row.kv_path) != length
               or min(row.kv_path) < 1 or max(row.kv_path) > self.kv_capacity
               for row, length in zip(rows, lengths, strict=True)):
            raise ValueError("Invalid decode path: lengths, sequence positions or physical KV slots")
        writes = [row.kv_path[-1] for row in rows]
        if len(set(writes)) != len(writes):
            raise ValueError("Two lanes write the same physical KV slot")
        producers = dict(zip(writes, rows, strict=True))
        for row in rows:
            for index, slot in enumerate(row.kv_path[:-1]):
                producer = producers.get(slot)
                if producer is None:
                    continue
                if producer.request_id != row.request_id:
                    raise ValueError("A lane reads a slot being written by another request")
                if producer.kv_path != row.kv_path[:index + 1]:
                    raise ValueError("A lane reads a same-forward write outside its causal ancestry")
        live = self.row_ids[:len(rows)]
        padded = [row.kv_path + (0,) * (width - length)
                  for row, length in zip(rows, lengths, strict=True)]
        self.mapping[live, :width] = self._metadata_tensor(padded, self.mapping.dtype)
        # Pack the changing scalar metadata together; no per-lane GPU calls.
        fields = self._metadata_tensor([[row.token for row in rows], lengths, writes], torch.int64)
        tokens, sequence_lengths, write_locations = fields.unbind()
        seq_lens = sequence_lengths.int()
        batch = self.batch_type(
            forward_mode=self.mode, global_forward_mode=self.mode, batch_size=len(rows),
            input_ids=tokens, req_pool_indices=live, seq_lens=seq_lens,
            orig_seq_lens=seq_lens, seq_lens_sum=sum(lengths),
            seq_lens_cpu=torch.tensor(lengths, dtype=torch.int32),
            out_cache_loc=write_locations, positions=sequence_lengths - 1,
            capture_hidden_mode=self.capture_mode, spec_algorithm=self.spec_algorithm,
        )
        prefix = getattr(self, "shared_prefix_decode", None)
        if prefix is not None:
            batch.shared_prefix_decode_plan = prefix.prepare(rows, self._metadata_tensor)
        return batch

    def _metadata_tensor(self, values, dtype):
        uploader = getattr(self, "metadata_uploader", None)
        if uploader is not None:
            return uploader.upload(values, dtype)
        return torch.tensor(values, device=self.mapping.device, dtype=dtype)

    @torch.inference_mode()
    def core(self, rows, hidden, injected=None):
        """Run LoopSpec's native core role once, regardless of external batch size."""
        if hidden.ndim != 2 or hidden.shape[0] != len(rows) or hidden.device != self.mapping.device:
            raise ValueError("Hidden rows must match the decode lanes and runner device")
        if injected is not None and (injected.shape != hidden.shape or injected.device != hidden.device):
            raise ValueError("Injected rows must match hidden rows")
        batch = self._stage(rows)
        return self._core(batch, hidden, injected)

    def _core(self, batch, hidden, injected):
        return self._forward("recurrent", batch, hidden, injected)

    @torch.inference_mode()
    def core_quiet(self, rows, hidden, injected, iterations, slot_stride, *, reuse_metadata):
        """Advance a caller-proven quiet frontier on a contiguous physical lease.

        All valid paths shift by the same positive stride each core iteration.
        There are no callbacks or coda calls inside this method. Row ownership,
        hidden lifetimes and checkpoint boundaries remain the caller's job.
        """
        self.validate_quiet(rows, hidden, injected, iterations, slot_stride, reuse_metadata)
        if not reuse_metadata:
            # Matched tensor-lifetime control: ordinary staging on every call.
            for offset in range(iterations):
                current = rows if offset == 0 else tuple(DecodeRow(row.request_id, row.token, row.position,
                    tuple(slot+offset*slot_stride for slot in row.kv_path)) for row in rows)
                result = self.core(current, hidden, injected)
                hidden = result.hidden.contiguous()
            return result
        base = self._stage(rows)  # Includes the complete causal/ownership checks.
        width = max(row.position+1 for row in rows)
        live = self.row_ids[:len(rows)]
        # Advanced indexing owns this tensor; future mapping writes cannot
        # change the base paths. Preserve zero padding exactly across shifts.
        paths = self.mapping[live, :width]
        increments = paths.ne(0).to(paths.dtype) * slot_stride
        for offset in range(iterations):
            if offset:
                paths.add_(increments)
                self.mapping[live, :width] = paths
            # ModelRunner may attach derived metadata. Do not carry that state
            # across calls; only the immutable input metadata is reused.
            batch = copy(base)
            batch.out_cache_loc = base.out_cache_loc + offset*slot_stride if offset else base.out_cache_loc
            result = self._core(batch, hidden, injected)
            hidden = result.hidden.contiguous()
        return result

    def validate_quiet(self, rows, hidden, injected, iterations, slot_stride, reuse_metadata):
        if (type(iterations) is not int or iterations < 2 or type(slot_stride) is not int
                or slot_stride < 1 or type(reuse_metadata) is not bool or not rows
                or any(not row.kv_path for row in rows)
                or max(max(row.kv_path) for row in rows)+(iterations-1)*slot_stride > self.kv_capacity):
            raise ValueError('Quiet core window exceeds its physical KV bounds')
        if (hidden.ndim != 2 or len(hidden) != len(rows) or hidden.device != self.mapping.device
                or injected is not None and (injected.shape != hidden.shape or injected.device != hidden.device)):
            raise ValueError('Quiet hidden/injected rows do not match the leased decode rows')
    def _forward(self, role, batch, hidden=None, injected=None):
        # The LoopSpec eager state bridge preserves these role-specific fields.
        batch.recurrent_role = role
        batch.hidden_states = hidden
        batch.injected = injected
        prefix = getattr(self, "shared_prefix_decode", None)
        scope = (prefix.scope(getattr(batch, "shared_prefix_decode_plan", None),
                              len(self.runner.model.attention_layers[role]))
                 if prefix is not None else nullcontext())
        with scope:
            return self.runner.forward(batch).logits_output

    @torch.inference_mode()
    def cyclic_role(self, role, tokens, positions, layers, hidden=None, injected=None, *, native_rows=()):
        """Run native model modules with physical-layer-specific cyclic attention."""
        from sglang.srt.layers.attention.triton_ops.extend_attention import extend_attention_fwd_unified
        from sglang.srt.model_executor.forward_context import ForwardContext, forward_context

        from .sglang_cyclic import CyclicTritonAttention, stage_indexed_layer

        model = self.runner.model
        if (role not in ("pre", "recurrent", "post")
                or set(layers) != {layer.layer_id for layer in model.attention_layers[role]}
                or any(len(plan.writes) != len(tokens) for plan in layers.values())
                or any(not 0 <= pos < self.mapping.shape[1] for pos in positions)
                or (role != "pre") != (hidden is not None)
                or any(t.ndim != 2 or len(t) != len(tokens) or t.device != self.mapping.device
                       for t in (hidden, injected) if t is not None)):
            raise ValueError("Cyclic role metadata must match the active model role and rows")
        batch = self.post_only(tokens, positions)
        batch.recurrent_role, batch.hidden_states, batch.injected = role, hidden, injected
        default = self.runner.attn_backend
        staged = {}
        by_plan = {}
        native = None
        if native_rows:
            rows = dict(native_rows)
            ids = sorted(rows)
            if not layers or len(rows) != len(native_rows) or min(ids) < 0 or max(ids) >= len(tokens):
                raise ValueError("Invalid native cyclic verifier rows")
            plans = {id(plan): plan for plan in layers.values()}
            paths_by_plan = [plan.paths(rows.keys()) for plan in plans.values()]
            paths = paths_by_plan[0]
            if paths.keys() != rows.keys() or any(path != paths for path in paths_by_plan):
                raise ValueError("Trusted paths must be identical across physical layers")
            exact = self._stage([DecodeRow(rows[i], tokens[i], positions[i], paths[i]) for i in ids])
            default.init_forward_metadata(exact)
            native = default, exact, torch.tensor(ids, dtype=torch.long, device=self.mapping.device)
        selected = frozenset(i for i, _ in native_rows)
        for layer_id, plan in layers.items():
            # Reuse the metadata across layers sharing the same route object.
            if id(plan) not in by_plan:
                by_plan[id(plan)] = stage_indexed_layer(plan, self.mapping.device, self.kv_capacity, native_rows=selected)
            staged[layer_id] = by_plan[id(plan)]
        backend = CyclicTritonAttention(default.token_to_kv_pool, default.req_to_token_pool,
                                      staged, extend_attention_fwd_unified, native=native)
        # ModelRunner.forward would replace the context and initialize ordinary
        # decode metadata. The native modules need neither for these indexed calls.
        with forward_context(ForwardContext(attn_backend=backend)):
            return model(batch.input_ids, batch.positions, batch)

    def full_prompt(self, prompts, write_paths):
        """Pack an eager EXTEND with empty prefixes, one row per prompt."""
        return self._stage_extend([PackedRow(tokens, (), path)
                                   for tokens, path in zip(prompts, write_paths, strict=True)])

    def _stage_extend(self, rows, *, forest_prefix_writes=False):
        if forest_prefix_writes and not hasattr(getattr(self.runner, "attn_backend", None), "native_packloop"):
            raise ValueError("Forest prefix writes require the native publish-before-attention adapter")
        if not 0 < len(rows) <= self.row_ids.numel():
            raise ValueError("EXTEND rows exceed the mapping lease")
        lengths, prefixes = [len(row.tokens) for row in rows], [len(row.prefix) for row in rows]
        seq = [prefix + length for prefix, length in zip(prefixes, lengths, strict=True)]
        if (not min(lengths) or max(seq) > self.mapping.shape[1]
                or any(len(row.writes) != length for row, length in zip(rows, lengths, strict=True))):
            raise ValueError("Query lengths must match valid causal EXTEND paths")
        total = sum(lengths)
        writes = list(chain.from_iterable(row.writes for row in rows))
        if min(writes) < 1 or max(writes) > self.kv_capacity or len(set(writes)) != total:
            raise ValueError("Invalid or aliased EXTEND write locations")
        live = self.row_ids[:len(rows)]
        prefix_width = max(prefixes)
        if prefix_width:
            targets = set(writes)
            for row in rows:
                if any((slot in targets and not forest_prefix_writes) or not 1 <= slot <= self.kv_capacity
                       for slot in row.prefix):
                    raise ValueError("EXTEND prefix must read only initialized, non-destination slots")
            padded = [row.prefix + (0,) * (prefix_width - len(row.prefix)) for row in rows]
            self.mapping[live, :prefix_width] = torch.tensor(
                padded, device=self.mapping.device, dtype=self.mapping.dtype)
        tensors = torch.tensor(
            [list(chain.from_iterable(row.tokens for row in rows)),
             list(chain.from_iterable(range(start, end) for start, end in zip(prefixes, seq, strict=True))),
             writes],
            device=self.mapping.device, dtype=torch.int64,
        )
        small = torch.tensor(
            [seq, lengths, prefixes, list(accumulate(lengths, initial=0))[:-1]],
            dtype=torch.int32, device=self.mapping.device,
        )
        input_ids, positions, writes = tensors.unbind()
        seq_lens, extend_lens, prefix_lens, starts = small.unbind()
        return self.batch_type(
            forward_mode=self.extend_mode, global_forward_mode=self.extend_mode, batch_size=len(rows),
            input_ids=input_ids, positions=positions, out_cache_loc=writes,
            req_pool_indices=live, seq_lens=seq_lens, orig_seq_lens=seq_lens,
            seq_lens_sum=sum(seq), seq_lens_cpu=torch.tensor(seq, dtype=torch.int32),
            capture_hidden_mode=self.capture_mode, spec_algorithm=self.spec_algorithm,
            is_extend_in_batch=True, all_extend_in_batch=True,
            extend_num_tokens=total, extend_seq_lens=extend_lens, extend_prefix_lens=prefix_lens,
            extend_start_loc=starts, extend_seq_lens_cpu=lengths,
            extend_prefix_lens_cpu=prefixes, extend_logprob_start_lens_cpu=[0] * len(rows),
        )

    @torch.inference_mode()
    def core_lanes(self, lanes, rows, hidden, injected=None):
        if any(lane.tree_pack for lane in lanes):
            return self.core_forest(lanes, rows, hidden, injected)
        if not any(lane.pack for lane in lanes):
            return self.core(rows, hidden, injected)
        if not all(lane.pack for lane in lanes):
            raise ValueError("Mixed packed/unpacked lane policies are unsupported")
        chains = pack_causal_lanes(lanes, rows)
        batch = self._stage_extend(chains)
        adapter = getattr(getattr(self.runner, "attn_backend", None), "native_packloop", None)
        if adapter is None:
            return self.core_prefill(batch, hidden, injected)
        plan = adapter.prepare(chains, self.mapping.device)
        with adapter.scope(plan, expected_calls=len(self.runner.model.attention_layers["recurrent"])):
            return self.core_prefill(batch, hidden, injected)

    def core_forest(self, lanes, rows, hidden, injected):
        from .forest_layout import plan_forest_layout

        adapter = getattr(getattr(self.runner, "attn_backend", None), "native_packloop", None)
        if adapter is None or not all(lane.tree_pack for lane in lanes):
            raise ValueError("Forest packing requires all lanes and the native attention adapter")
        layout = plan_forest_layout(lanes, rows)
        batch = self._stage_extend(layout.rows, forest_prefix_writes=True)
        permuted = layout.order != tuple(range(len(lanes)))
        if permuted:
            indices = torch.tensor((layout.order, layout.inverse), dtype=torch.long, device=hidden.device)
            hidden = hidden.index_select(0, indices[0])
            injected = injected.index_select(0, indices[0]) if injected is not None else None
        plan = adapter.prepare(layout.rows, self.mapping.device)
        with adapter.scope(plan, expected_calls=len(self.runner.model.attention_layers["recurrent"])):
            result = self.core_prefill(batch, hidden, injected)
        if permuted:
            result.hidden = result.hidden.index_select(0, indices[1])
            result.positions = result.positions.index_select(0, indices[1])
            if result.injected is not None:
                result.injected = result.injected.index_select(0, indices[1])
        counts = getattr(self, "forest_layout_counts", None)
        if counts is None:
            counts = self.forest_layout_counts = dict(forwards=0, cells=0, chains=0, same_forward_ancestor_reads=0)
        counts["forwards"] += 1
        counts["cells"] += len(lanes)
        counts["chains"] += len(layout.rows)
        counts["same_forward_ancestor_reads"] += layout.shared_prefix_reads
        return result

    @torch.inference_mode()
    def core_prefill(self, batch, hidden, injected=None):
        if batch.forward_mode != self.extend_mode or hidden.shape[0] != batch.extend_num_tokens:
            raise ValueError("Expected one hidden state per EXTEND cell")
        if hidden.ndim != 2 or hidden.device != self.mapping.device:
            raise ValueError("EXTEND hidden states must be on the runner device")
        if injected is not None and (injected.shape != hidden.shape or injected.device != hidden.device):
            raise ValueError("Injected rows must match hidden rows")
        return self._core(batch, hidden, injected)

    @torch.inference_mode()
    def prelude(self, *, rows=None, batch=None):
        if (rows is None) == (batch is None):
            raise ValueError("Specify one prelude input")
        return self._forward("pre", self._stage(rows) if batch is None else batch)

    @torch.inference_mode()
    def coda(self, hidden, *, rows=None, batch=None, logit_indices=None):
        if (rows is None) == (batch is None):
            raise ValueError("Specify one coda input")
        if logit_indices is not None and (rows is None or not getattr(self, 'selective_logits_installed', False)):
            raise ValueError('Selective logits require an installed decode-only adapter')
        staged = self._stage(rows) if batch is None else batch
        processor = self.runner.model.post_executor.logits_processor if logit_indices is not None else None
        with processor.select_rows(logit_indices) if processor is not None else nullcontext():
            result = self._forward("post", staged, hidden)
        return result.next_token_logits

    def install_selective_logits(self):
        from .sglang_selective_logits import SelectiveDecodeLogits

        if not getattr(self, 'selective_logits_installed', False):
            post = self.runner.model.post_executor
            post.logits_processor = SelectiveDecodeLogits(post.logits_processor)
            self.selective_logits_installed = True

    @torch.inference_mode()
    def readout(self, state, batch):
        # Ouro's coda has no attention; use the native logits processor without
        # building a second attention plan or touching request-to-token rows.
        model = self.runner.model
        if model.attention_layers["post"]:
            raise ValueError("This readout requires an attention-free coda")
        return model.post_executor(state, batch.input_ids, batch).next_token_logits

    def post_only(self, tokens, positions):
        n = len(tokens)
        if not 0 < n <= self.row_ids.numel() or len(positions) != n:
            raise ValueError("Readout row count exceeds the mapping lease")
        ids, pos = torch.tensor([tokens, positions], device=self.mapping.device, dtype=torch.long).unbind()
        return self.batch_type(
            forward_mode=self.mode, global_forward_mode=self.mode, batch_size=n,
            input_ids=ids, positions=pos, req_pool_indices=self.row_ids[:n],
            # These metadata would be required by attention; no attention runs.
            seq_lens=None, out_cache_loc=None, seq_lens_sum=None,
            capture_hidden_mode=self.capture_mode, spec_algorithm=self.spec_algorithm,
        )
