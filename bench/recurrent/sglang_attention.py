"""Direct indexed decode using the pinned SGLang Triton kernel."""
from math import sqrt

import torch


class SGLangIndexedDecode:
    def __init__(self, device, dtype, query_heads, head_dim, max_rows, max_splits=8):
        if device.type != "cuda" or max_rows < 1 or max_splits < 1:
            raise ValueError("indexed decode requires CUDA and positive row/split limits")
        from sglang.srt.layers.attention.triton_ops.decode_attention import decode_attention_fwd

        self.kernel = decode_attention_fwd
        self.device, self.max_rows, self.max_splits = device, max_rows, max_splits
        self.scale = 1 / sqrt(head_dim)
        shape = (max_rows, query_heads, max_splits)
        self.logits = torch.empty((*shape, head_dim), device=device, dtype=torch.float32)
        self.lse = torch.empty(shape, device=device, dtype=torch.float32)
        self.output = torch.empty((max_rows, query_heads, head_dim), device=device, dtype=dtype)

    def prepare(self, keys):
        rows = len(keys)
        if not 0 < rows <= self.max_rows or any(not row for row in keys):
            raise ValueError("indexed decode row limit exceeded or empty causal path")
        offsets, splits, indices = [0], [], []
        for key_row in keys:
            indices.extend(key_row)
            offsets.append(len(indices))
            splits.append(min(self.max_splits, (len(key_row) + 255) // 256))
        # A single transfer of index metadata, shared by all physical layers.
        packed = torch.tensor(offsets + splits + indices, dtype=torch.int32, device=self.device)
        return packed[:rows + 1], packed[2 * rows + 1:], packed[rows + 1:2 * rows + 1]

    def forward(self, q, key_pool, value_pool, metadata):
        offsets, indices, splits = metadata
        out = self.output[:q.shape[0]]
        self.kernel(q[:, 0], key_pool, value_pool, out, offsets, indices, self.logits, self.lse,
                    splits, self.max_splits, self.scale, 1.0, 1.0)
        return out.unsqueeze(1)
