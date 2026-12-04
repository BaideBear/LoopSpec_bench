"""Experimental complete-vocabulary Top-2, qualified against the legacy ABI.

Two kernels keep chunk reductions rather than materializing gathered FP32 logits
and all softmax probabilities. This module is not used by model inference yet.
The tie convention is provisional until the CUDA legacy adversarial check passes.
"""
import torch
import triton
import triton.language as tl
from bench.readout_probe.baseline import setup


@triton.jit
def _chunks(X, ROWS, PEAK, TOKEN, DENOM, V: tl.constexpr, C: tl.constexpr,
            S0: tl.constexpr, S1: tl.constexpr, BLOCK: tl.constexpr):
    row, chunk = tl.program_id(0), tl.program_id(1)
    src = tl.load(ROWS + row)
    col = chunk * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + src * S0 + col * S1, col < V, other=-float('inf')).to(tl.float32)
    first = tl.max(x, 0)
    one = tl.min(tl.where((col < V) & (x == first), col, 2147483647), 0)
    second = tl.max(tl.where(col != one, x, -float('inf')), 0)
    two = tl.min(tl.where((col < V) & (col != one) & (x == second), col, 2147483647), 0)
    denom = tl.sum(tl.exp(x - first), 0)
    off = row * C + chunk
    tl.store(PEAK + 2 * off, first)
    tl.store(PEAK + 2 * off + 1, second)
    tl.store(TOKEN + 2 * off, one)
    tl.store(TOKEN + 2 * off + 1, two)
    tl.store(DENOM + off, denom)


@triton.jit
def _finish(PEAK, TOKEN, DENOM, IDS, PROBS, C: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    x = tl.load(PEAK + row * C * 2 + i, i < C * 2, other=-float('inf'))
    ids = tl.load(TOKEN + row * C * 2 + i, i < C * 2, other=2147483647)
    first = tl.max(x, 0)
    one = tl.min(tl.where((i < C * 2) & (x == first), ids, 2147483647), 0)
    second = tl.max(tl.where(ids != one, x, -float('inf')), 0)
    two = tl.min(tl.where((i < C * 2) & (ids != one) & (x == second), ids, 2147483647), 0)
    c = tl.arange(0, BLOCK)
    m = tl.load(PEAK + row * C * 2 + c * 2, c < C, other=-float('inf'))
    s = tl.load(DENOM + row * C + c, c < C, other=0.)
    full_sum = tl.sum(s * tl.exp(m - first), 0)
    p1, p2 = 1. / full_sum, tl.exp(second - first) / full_sum
    # CUDA gatherTopK keeps the first two equal indices, then the two-entry
    # descending bitonic sort reverses a tie. Must be verified, not assumed.
    tied = first == second
    tl.store(IDS + row * 2, tl.where(tied, two, one))
    tl.store(IDS + row * 2 + 1, tl.where(tied, one, two))
    tl.store(PROBS + row * 2, p1)
    tl.store(PROBS + row * 2 + 1, p2)


def run_kernel(logits, indices, ids, probs):
    d, v = indices.numel(), logits.shape[1]
    chunks = triton.cdiv(v, 1024)
    peaks = torch.empty((d, chunks, 2), device=logits.device, dtype=torch.float32)
    tokens = torch.empty((d, chunks, 2), device=logits.device, dtype=torch.int64)
    denom = torch.empty((d, chunks), device=logits.device, dtype=torch.float32)
    out_ids, out_probs = torch.empty_like(ids), torch.empty_like(probs)
    _chunks[(d, chunks)](logits, indices, peaks, tokens, denom, v, chunks,
                           logits.stride(0), logits.stride(1), 1024, num_warps=4)
    _finish[(d,)](peaks, tokens, denom, out_ids, out_probs, chunks,
                  triton.next_power_of_2(chunks * 2), num_warps=4)
    # Match the existing baseline adapter's two output-buffer copies.
    ids.copy_(out_ids)
    probs.copy_(out_probs)
