"""Opt-in adapter for the separately qualified complete-vocabulary readout."""
import torch
from bench.readout_probe.fused_chunked import run_kernel


def normalized_top2(logits, indices):
    """Opt-in model adapter; target selection stays in the original executor."""
    ids = torch.empty((indices.numel(), 2), device=logits.device, dtype=torch.int64)
    probs = torch.empty((indices.numel(), 2), device=logits.device, dtype=torch.float32)
    run_kernel(logits, indices, ids, probs)
    return ids, probs
