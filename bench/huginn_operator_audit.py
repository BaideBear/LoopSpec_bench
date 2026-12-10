"""Opt-in instrumentation loaded only by copied diagnostic server packages."""
import functools
import json
import os
from pathlib import Path


def install_server_audit():
    import torch
    from sglang.srt.layers.sampler import Sampler
    from sglang_recurrent.loopspec.decisions import GreedyDecisionPolicy
    from sglang_recurrent.modeling.components import PreExecutor, PostExecutor
    from sglang_recurrent.modeling.raven import RavenRecurrentExecutor
    log = Path(os.environ['BENCH_OPERATOR_LOG'])
    rowwise = os.environ['BENCH_OPERATOR_MODE'] == 'linear'
    decode = False
    linear_orig, matmul_orig = torch.nn.functional.linear, torch.matmul

    def emit(kind, logits, **metadata):
        if torch.cuda.is_current_stream_capturing():
            return
        values = logits.detach().float().cpu()
        rows = []
        for value in values.reshape(-1, values.shape[-1]):
            top, ids = value.topk(10)
            rows.append(dict(argmax=int(value.argmax()), top_ten=[dict(token=int(i), logit=float(v)) for i,v in zip(ids,top)]))
        with log.open('a') as stream:
            stream.write(json.dumps(dict(kind=kind, rows=rows, **metadata))+'\n')

    def wrap_executor(cls, batch_index):
        original = cls.forward
        @functools.wraps(original)
        def forward(self, *args, **kwargs):
            nonlocal decode
            prior = decode
            batch = args[batch_index] if len(args) > batch_index else kwargs['forward_batch']
            decode = batch.forward_mode.is_decode()
            try:
                return original(self, *args, **kwargs)
            finally:
                decode = prior
        cls.forward = forward

    def linear(x, weight, bias=None):
        if decode and rowwise and x.ndim == 2 and x.shape[0] > 1:
            return torch.cat([linear_orig(x[i:i+1], weight, bias) for i in range(x.shape[0])])
        return linear_orig(x, weight, bias)

    def matmul(a, b, *, out=None):
        if decode and rowwise and out is None and a.ndim == b.ndim == 2 and a.shape[0] > 1:
            return torch.cat([matmul_orig(a[i:i+1], b) for i in range(a.shape[0])])
        return matmul_orig(a, b, out=out) if out is not None else matmul_orig(a, b)

    wrap_executor(PreExecutor, 2)
    wrap_executor(PostExecutor, 2)
    wrap_executor(RavenRecurrentExecutor, 1)
    torch.nn.functional.linear = linear
    torch.matmul = matmul
    original_sampler = Sampler.forward
    @functools.wraps(original_sampler)
    def sample(self, *args, **kwargs):
        output = args[0] if args else kwargs['logits_output']
        emit('native_sampler', output.next_token_logits)
        return original_sampler(self, *args, **kwargs)
    Sampler.forward = sample
    original_queue = GreedyDecisionPolicy.queue
    @functools.wraps(original_queue)
    def queue(self, post_output, endpoints, lanes):
        emit('draft_decision', post_output.next_token_logits,
            endpoints=[dict(kind=kind, index=lanes[row].index, token=lanes[row].token,
                            branch=lanes[row].branch, parent=lanes[row].parent_branch)
                       for row,kind in endpoints.items()])
        return original_queue(self, post_output, endpoints, lanes)
    GreedyDecisionPolicy.queue = queue
