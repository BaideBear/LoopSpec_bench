"""Reference semantics: full-vocabulary FP32 softmax followed by torch Top-2.

Keep the production operation order, including PyTorch's tie selection.
Candidates must additionally demonstrate target argmax preservation in the
real readout path. This isolated reference never authorizes a model speedup.
"""
import torch

atol = 1e-7
rtol = 1e-5


def reference(logits, indices, ids, probs):
    selected = logits[indices].float()
    weights = torch.exp(selected - selected.amax(dim=-1, keepdim=True))
    distributions = weights / weights.sum(dim=-1, keepdim=True)
    probabilities, tokens = torch.topk(distributions, 2, dim=-1)
    # The bundled operator benchmark consumes mutated output arguments; its
    # validation path intentionally ignores this function's return value.
    ids.copy_(tokens)
    probs.copy_(probabilities)
    return dict(ids=tokens, probs=probabilities)
