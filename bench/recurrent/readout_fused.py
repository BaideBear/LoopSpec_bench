"""Development-only adapter; additional probability-tie witnesses fail legacy ABI.

This candidate is not a generally equivalent replacement and is not enabled by
formal runners. See the archived readout-regressions experiment before reuse.
"""
import torch
from bench.readout_probe.fused_chunked import run_kernel


def normalized_top2(logits, indices):
    """Opt-in model adapter; target selection stays in the original executor."""
    ids = torch.empty((indices.numel(), 2), device=logits.device, dtype=torch.int64)
    probs = torch.empty((indices.numel(), 2), device=logits.device, dtype=torch.float32)
    run_kernel(logits, indices, ids, probs)
    return ids, probs
