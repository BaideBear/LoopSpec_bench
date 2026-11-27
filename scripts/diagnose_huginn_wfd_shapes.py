"""Isolate BF16 GEMM shape and coda attention effects without changing weights."""
import argparse
from contextlib import ExitStack
from dataclasses import replace
import gc
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.common import read_json, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['native', 'linear', 'coda', 'both', 'norm', 'tokenwise'], required=True)
    parser.add_argument('--samples', default='math500:4,gsm8k:4,humaneval:2')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    import torch
    from bench.worker import WfdRuntime
    job = read_json(ROOT / 'configs/latency_huginn.json')
    job.update(model='huginn-3.5b', method='wfd', batch_size=1, mode='greedy',
               draft_depth=8, max_context_tokens=2048, measure_latency=False)
    runtime = WfdRuntime(job, ROOT / 'models/Huginn-3.5B')
    from bench.huginn_wfd import HuginnBlocksCudaGraph
    from src.decoding import fa4_attention as fa
    from src.decoding.acceptance import TokenSampler
    from src.decoding.graph_blocks import HuginnGraphAdapter
    records = [json.loads(s) for s in (ROOT / 'results/huginn_native_ar_20261126/wfd/ar_records.jsonl').read_text().splitlines()]
    if args.samples != 'all':
        records = [r for r in records if r['sample_id'] in args.samples.split(',')]
    out = ROOT / 'results/huginn_operator_diagnosis_20261127/wfd_shapes' / args.mode
    out.mkdir(parents=True, exist_ok=True)
    original_linear = torch.nn.Linear.forward
    original_cutoff = fa.attn_cutoff_multi
    original_advance = HuginnBlocksCudaGraph._advance_core
    original_coda = HuginnBlocksCudaGraph._coda_logits
    native_coda = original_coda
    original_verify, original_choose = TokenSampler.verify, TokenSampler.__call__
    original_r_step = HuginnGraphAdapter.r_step
    examples = []
    observed = set()
    selected_logits = {}
    prompt_length = 0

    def linear(self, x):
        rows = x.numel() // x.shape[-1]
        if 1 < rows <= 8:
            flat = x.reshape(-1, x.shape[-1])
            return torch.cat([original_linear(self, row.reshape(1, 1, -1)) for row in flat], dim=1).reshape(*x.shape[:-1], self.out_features)
        return original_linear(self, x)

    def cutoff(q, k, v, positions):
        return torch.cat([fa.attn_dense(q[:, i:i+1], k[:, :pos+1], v[:, :pos+1], causal=True)
                          for i, pos in enumerate(positions)], dim=1)

    def r_step(self, unit, x, steps, grouped, group_order=None):
        assert not grouped and group_order is None
        if unit.n == 1:
            return original_r_step(self, unit, x, steps, grouped=False)
        outputs=[]
        for i,step in enumerate(steps):
            row=replace(unit,n=1,x=unit.x[:,i:i+1],e=unit.e[:,i:i+1],pos=unit.pos[i:i+1],
                        cu_qn=unit.cu_q1,cu_k_rows=unit.cu_k_rows[i:i+1])
            outputs.append(original_r_step(self,row,x[:,i:i+1],[step],grouped=False))
        return torch.cat(outputs,dim=1)

    def tokenwise_coda(self,state,toks):
        outputs=[None]*len(toks)
        for i in sorted(range(len(toks)),key=lambda j:toks[j].position):
            outputs[i]=native_coda(self,state,[toks[i]])[0]
        return outputs

    def compare_linear(module, x, label, metadata):
        key = (label, x.shape[-2])
        if key in observed:
            return
        observed.add(key)
        batch = original_linear(module, x)
        one = torch.cat([original_linear(module, row.reshape(1, 1, -1)) for row in x.reshape(-1, x.shape[-1])], dim=1)
        delta = (batch.float()-one.float()).abs()
        examples.append(dict(module=label, input_shape=list(x.shape), same_input=True,
            differing_elements=int((delta != 0).sum()), elements=delta.numel(), max_abs_diff=float(delta.max()), **metadata))

    def advance(self, toks, cache):
        if len(toks) > 1:
            x = torch.cat([torch.stack([t.hidden for t in toks]).unsqueeze(0),
                           torch.stack([t.static_state for t in toks]).unsqueeze(0)], dim=-1)
            compare_linear(self.model.transformer.adapter, x, 'recurrent_adapter',
                           dict(positions=[t.position for t in toks], steps=[t.step for t in toks]))
        return original_advance(self, toks, cache)

    def coda(self, state, toks):
        # Hooks compare identical LM-head inputs, independent of earlier drift.
        def inspect(module, inputs, output):
            del output
            if len(toks) > 1:
                compare_linear(module, inputs[0], 'lm_head', dict(positions=[t.position for t in toks]))
        handle = self.model.lm_head.register_forward_hook(inspect)
        try:
            result = original_coda(self, state, toks)
            for t, logits in zip(toks, result):
                if t.step == 32:
                    selected_logits[t.position + 1 - prompt_length] = logits.detach().cpu()
            return result
        finally:
            handle.remove()

    def choose(self, logits, position):
        result = original_choose(self, logits, position)
        assert result == int(logits.argmax())
        return result

    def verify(self, token, probs, logits, position):
        result = original_verify(self, token, probs, logits, position)
        assert result[1] == int(logits.argmax())
        return result

    summaries = []
    if args.resume and (out/'summary.json').exists():
        saved=read_json(out/'summary.json')
        assert saved['mode']==args.mode
        summaries=saved['comparisons']
        examples[:]=saved['identical_input_linear_comparisons']
    completed={(r['sample_id'],r['depth']) for r in summaries}
    with torch.inference_mode(), ExitStack() as stack:
        if args.mode in ('linear', 'both', 'norm'):
            stack.enter_context(patch.object(torch.nn.Linear, 'forward', linear))
        if args.mode in ('coda', 'both', 'norm'):
            stack.enter_context(patch.object(fa, 'attn_cutoff_multi', cutoff))
        if args.mode == 'norm':
            norm_cls=type(runtime.model.transformer.ln_f)
            norm_forward=norm_cls.forward
            def norm(self,x):
                if x.ndim==3 and 1<x.shape[1]<=8:
                    return torch.cat([norm_forward(self,x[:,i:i+1]) for i in range(x.shape[1])],dim=1)
                return norm_forward(self,x)
            stack.enter_context(patch.object(norm_cls,'forward',norm))
        if args.mode == 'tokenwise':
            stack.enter_context(patch.object(HuginnGraphAdapter,'r_step',r_step))
            # coda() below delegates to the chosen callable.
            original_coda=tokenwise_coda
        stack.enter_context(patch.object(HuginnBlocksCudaGraph, '_advance_core', advance))
        stack.enter_context(patch.object(HuginnBlocksCudaGraph, '_coda_logits', coda))
        stack.enter_context(patch.object(TokenSampler, '__call__', choose))
        stack.enter_context(patch.object(TokenSampler, 'verify', verify))
        for record in records:
            prompt_length = len(record['input_ids'])
            observed.clear()
            for depth in (8, 16):
                if (record['sample_id'],depth) in completed:
                    continue
                runtime.job['draft_depth'] = depth
                runtime.blocks = HuginnBlocksCudaGraph(runtime.model, T_total=32, max_seq_len=2048, seed=job['seed'])
                selected_logits.clear()
                # Do not finalize graphs from a previous blocks<->adapter cycle
                # while another graph is being captured.
                gc.collect()
                gc.disable()
                try:
                    generated = runtime.generate(record['input_ids'])
                finally:
                    gc.enable()
                tokens = generated['token_ids'][0]
                target = record['token_ids'][0]
                first = next((i+1 for i, (a, b) in enumerate(zip(tokens, target)) if a != b), None)
                path = ROOT / f'results/huginn_humaneval_20261126/huginn_bank_v2/full/main/wfd_huginn-3.5b_d{depth}_b1_greedy.jsonl'
                original = next(json.loads(s) for s in path.read_text().splitlines() if json.loads(s)['sample_id'] == record['sample_id'] and json.loads(s)['repeat'] == 0)
                row = dict(sample_id=record['sample_id'], depth=depth, mode=args.mode,
                    ar_spec_exact=tokens == target, first_divergence_token=first,
                    original_spec_reproduced=generated['token_ids'] == original['token_ids'],
                    n_drafts_rejected=generated['n_drafts_rejected'], token_ids=tokens)
                if args.mode == 'native':
                    assert row['original_spec_reproduced']
                summaries.append(row)
                write_json(out / 'summary.json', dict(mode=args.mode, comparisons=summaries,
                    identical_input_linear_comparisons=examples, precision='BF16 unchanged',
                    graph_enabled=True, all_decisions_equal_own_argmax=True, diagnostic_only=True))
                print(json.dumps({k:v for k,v in row.items() if k != 'token_ids'}), flush=True)
                runtime.blocks = None
                gc.collect()
                torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
