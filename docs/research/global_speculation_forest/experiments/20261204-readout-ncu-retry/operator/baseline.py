"""Existing draft readout operator, extracted for isolated qualification.

No optimized kernel is present here. The two output copies are benchmark
adapter overhead and must be applied equally to future candidate wrappers.
"""
import torch


def setup(R=192, V=49152, D=128, dtype_code=0, seed=7):
    if not (type(R) is int and type(V) is int and type(D) is int and 0 < D <= R and V >= 2):
        raise ValueError('Require 0 < D <= R and V >= 2')
    dtype = {0: torch.float16, 1: torch.bfloat16, 2: torch.float32}[dtype_code]
    generator = torch.Generator(device='cuda').manual_seed(7 if seed is None else seed)
    logits = torch.randn(R, V, dtype=dtype, device='cuda', generator=generator)
    indices = torch.randperm(R, device='cuda', generator=generator)[:D]
    return dict(inputs=dict(logits=logits, indices=indices,
                ids=torch.empty(D, 2, dtype=torch.int64, device='cuda'),
                probs=torch.empty(D, 2, dtype=torch.float32, device='cuda')), outputs=['ids', 'probs'])


def normalized_top2(logits, indices):
    scores = logits.index_select(0, indices).float().softmax(dim=-1)
    values, ids = scores.topk(2, dim=-1)
    return ids, values


def run_kernel(logits, indices, ids, probs):
    selected, probabilities = normalized_top2(logits, indices)
    ids.copy_(selected)
    probs.copy_(probabilities)
