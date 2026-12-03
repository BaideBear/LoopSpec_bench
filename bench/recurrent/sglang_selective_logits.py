"""Select decode rows only after native Huginn coda has written every KV row."""
from contextlib import contextmanager

import torch


class SelectiveDecodeLogits(torch.nn.Module):
    def __init__(self, native):
        super().__init__()
        self.native = native
        self.indices = None
        self.active = False

    @contextmanager
    def select_rows(self, indices):
        # EagerRunner reconstructs ForwardBatch and drops undeclared fields.
        # The bridge serializes role calls, so scope this selector to the
        # actual native post invocation, never to mutable batch attributes.
        if self.active:
            raise ValueError('Selective logits scopes cannot be nested')
        self.active = True
        self.indices = None if indices is None else tuple(indices)
        try:
            yield
        finally:
            self.indices = None
            self.active = False

    def forward(self, input_ids, hidden, head, batch, *args, **kwargs):
        indices = self.indices
        if indices is None:
            return self.native(input_ids, hidden, head, batch, *args, **kwargs)
        from sglang.srt.layers.logits_processor import LogitsMetadata, LogitsProcessorOutput
        from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode

        if (not batch.forward_mode.is_decode() or args or kwargs
                or batch.capture_hidden_mode != CaptureHiddenMode.NULL
                or batch.return_logprob or batch.next_token_logits_buffer is not None
                or batch.global_num_tokens_gpu is not None
                or len(input_ids) != len(hidden)
                or any(type(i) is not int or not 0 <= i < len(hidden) for i in indices)
                or len(set(indices)) != len(indices)):
            raise ValueError('Selective logits require ordinary single-device decode rows')
        if not indices:
            return LogitsProcessorOutput(next_token_logits=None)
        if indices == tuple(range(len(hidden))):
            return self.native(input_ids, hidden, head, batch)
        selected = torch.tensor(indices, dtype=torch.long, device=hidden.device)
        # KV/attention already finished under the original full ForwardBatch.
        # The vocabulary head needs no attention metadata or per-request state.
        metadata = LogitsMetadata(forward_mode=batch.forward_mode)
        return self.native(input_ids.index_select(0, selected), hidden.index_select(0, selected), head, metadata)
