"""Opt-in two-candidate relative scores; not full-vocabulary probabilities.

Native target/argmax selection is supplied by the existing executor. Only a
new research arm uses these scores; legacy probability Top2 is not replaced.
"""
from contextlib import contextmanager
import torch


class RelativeGapTop2:
    needs_native_argmax = True

    def __init__(self):
        self.calls = self.rows = 0

    def __call__(self, logits, indices, choices):
        if (logits.ndim!=2 or logits.shape[1]<2 or indices.ndim!=1
                or indices.dtype!=torch.long or choices.shape!=(indices.numel(),1)
                or choices.dtype!=torch.long or logits.device!=indices.device or logits.device!=choices.device
                or logits.dtype not in (torch.float16,torch.bfloat16,torch.float32,torch.float64)):
            raise ValueError('Gap Top2 requires floating logits, row indices and native argmax columns')
        selected = logits.index_select(0,indices)
        values,ids = selected.topk(2,dim=-1)
        # Keep the already-computed native argmax as the first candidate. If
        # TopK picks another equal maximum, it is a valid second candidate.
        use_first = ids[:,:1]!=choices
        alternate = torch.where(use_first,ids[:,:1],ids[:,1:2])
        second = torch.where(use_first,values[:,:1],values[:,1:2]).float()
        first = selected.gather(1,choices).float()
        gap = torch.where(first==second,torch.zeros_like(first),first-second)
        score = gap.sigmoid()
        self.calls+=1;self.rows+=indices.numel()
        return torch.cat((choices,alternate),dim=1),torch.cat((score,1-score),dim=1)


@contextmanager
def relative_gap_readout(executor):
    missing = object()
    previous = getattr(executor,'draft_top2',missing)
    adapter = RelativeGapTop2()
    executor.draft_top2 = adapter
    try:
        yield adapter
    finally:
        if previous is missing:del executor.draft_top2
        else:executor.draft_top2=previous
