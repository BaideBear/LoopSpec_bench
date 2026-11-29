"""Batched recurrent decode bridge for LoopSpec's SGLang ModelRunner."""
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class DecodeRow:
    request_id: str
    token: int
    position: int
    kv_path: tuple[int, ...]  # Full visible path; the last slot is this row's write.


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
        self.mode, self.capture_mode = ForwardMode.DECODE, CaptureHiddenMode.NULL
        self.spec_algorithm = SpeculativeAlgorithm.NONE
        self.mapping = runner.req_to_token_pool.req_to_token
        rows = tuple(mapping_rows)
        if not rows or len(set(rows)) != len(rows) or min(rows) < 0 or max(rows) >= self.mapping.shape[0]:
            raise ValueError("Mapping rows must be a nonempty, unique, in-bounds worker lease")
        self.row_ids = torch.tensor(rows, dtype=torch.int64, device=self.mapping.device)
        self.kv_capacity = runner.token_to_kv_pool_allocator.size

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
        self.mapping[live, :width] = torch.tensor(padded, device=self.mapping.device, dtype=self.mapping.dtype)
        # Pack the changing scalar metadata together; no per-lane GPU calls.
        fields = torch.tensor([[row.token for row in rows], lengths, writes],
                              device=self.mapping.device, dtype=torch.int64)
        tokens, sequence_lengths, write_locations = fields.unbind()
        seq_lens = sequence_lengths.int()
        return self.batch_type(
            forward_mode=self.mode, global_forward_mode=self.mode, batch_size=len(rows),
            input_ids=tokens, req_pool_indices=live, seq_lens=seq_lens,
            orig_seq_lens=seq_lens, seq_lens_sum=sum(lengths),
            seq_lens_cpu=torch.tensor(lengths, dtype=torch.int32),
            out_cache_loc=write_locations, positions=sequence_lengths - 1,
            capture_hidden_mode=self.capture_mode, spec_algorithm=self.spec_algorithm,
        )

    @torch.inference_mode()
    def core(self, rows, hidden, injected=None):
        """Run LoopSpec's native core role once, regardless of external batch size."""
        if hidden.ndim != 2 or hidden.shape[0] != len(rows) or hidden.device != self.mapping.device:
            raise ValueError("Hidden rows must match the decode lanes and runner device")
        if injected is not None and (injected.shape != hidden.shape or injected.device != hidden.device):
            raise ValueError("Injected rows must match hidden rows")
        batch = self._stage(rows)
        # The LoopSpec eager state bridge preserves these role-specific fields.
        batch.recurrent_role = "recurrent"
        batch.hidden_states = hidden
        batch.injected = injected
        return self.runner.forward(batch).logits_output
