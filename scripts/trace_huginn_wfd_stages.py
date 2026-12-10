"""Compare actual graph AR/speculation intermediates before the first token split."""
import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.common import read_json, write_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--sample', default='math500:4')
    p.add_argument('--depth', type=int, default=8)
    p.add_argument('--rowlinear', action='store_true')
    args = p.parse_args()
    import torch
    from bench.worker import WfdRuntime
    job = read_json(ROOT / 'configs/latency_huginn.json')
    job.update(model='huginn-3.5b', method='wfd', batch_size=1, mode='greedy',
               draft_depth=args.depth, max_context_tokens=2048, measure_latency=False)
    runtime = WfdRuntime(job, ROOT / 'models/Huginn-3.5B')
    from bench.huginn_wfd import HuginnBlocksCudaGraph
    record = next(json.loads(s) for s in (ROOT / 'results/huginn_native_ar_20261126/wfd/ar_records.jsonl').read_text().splitlines() if json.loads(s)['sample_id'] == args.sample)
    path = ROOT / f'results/huginn_humaneval_20261126/huginn_bank_v2/full/main/wfd_huginn-3.5b_d{args.depth}_b1_greedy.jsonl'
    spec = next(json.loads(s) for s in path.read_text().splitlines() if json.loads(s)['sample_id'] == args.sample and json.loads(s)['repeat'] == 0)
    first = next(i for i, (x,y) in enumerate(zip(record['token_ids'][0], spec['token_ids'][0])) if x != y)
    length = len(record['input_ids'])
    wanted = set(range(length, length + first))
    mode = 'ar'
    traces = dict(ar={}, spec={})
    orig_pre = HuginnBlocksCudaGraph._prelude_forward
    orig_advance = HuginnBlocksCudaGraph._advance_core
    orig_coda = HuginnBlocksCudaGraph._coda_logits
    original_linear = torch.nn.Linear.forward
    def rowlinear(self, x):
        rows = x.numel() // x.shape[-1]
        if 1 < rows <= 8:
            return torch.cat([original_linear(self, row.reshape(1,1,-1)) for row in x.reshape(-1,x.shape[-1])],dim=1)
        return original_linear(self,x)

    def put(position, key, tensor):
        if position in wanted:
            traces[mode].setdefault(position, {})[key] = tensor.detach().cpu().clone()

    def pre(self, cache, token_id, position):
        result = orig_pre(self, cache, token_id, position)
        put(position, 'P/initial', result[0]); put(position, 'P/injected', result[1])
        return result

    def advance(self, toks, cache):
        orig_advance(self, toks, cache)
        for t in toks:
            put(t.position, f'R/{t.step:02}/hidden', t.hidden)
            if t.position in wanted:
                for layer in range(4):
                    slot = 2 + (t.step - 1) * 4 + layer
                    put(t.position, f'R/{t.step:02}/layer{layer}/K', cache.K[slot][0, t.position])
                    put(t.position, f'R/{t.step:02}/layer{layer}/V', cache.V[slot][0, t.position])

    def coda(self, state, toks):
        # Only final readouts, whose inputs share the same full-depth semantics.
        targets = [(i,t.position) for i,t in enumerate(toks) if t.step == 32 and t.position in wanted]
        handles = []
        if targets:
            for name, module in self.model.named_modules():
                if (name.startswith('transformer.coda.') or name in ('transformer.ln_f', 'lm_head')) and not list(module.children()):
                    counter = [0]
                    def hook(mod, inputs, output, name=name, counter=counter):
                        index = counter[0]; counter[0] += 1
                        for row, pos in targets:
                            put(pos, f'C/{name}/{index}/input', inputs[0][0,row])
                            put(pos, f'C/{name}/{index}/output', output[0,row])
                    handles.append(module.register_forward_hook(hook))
        try:
            values = orig_coda(self, state, toks)
            for i, pos in targets:
                put(pos, 'C/logits', values[i])
            return values
        finally:
            for handle in handles: handle.remove()

    with torch.inference_mode(), patch.object(torch.nn.Linear,'forward',rowlinear if args.rowlinear else original_linear), patch.object(HuginnBlocksCudaGraph, '_prelude_forward', pre), patch.object(HuginnBlocksCudaGraph, '_advance_core', advance), patch.object(HuginnBlocksCudaGraph, '_coda_logits', coda):
        ar = runtime.generate(record['input_ids'], baseline=True)
        assert ar['token_ids'] == record['token_ids']
        mode = 'spec'
        runtime.blocks = HuginnBlocksCudaGraph(runtime.model, T_total=32, max_seq_len=2048, seed=job['seed'])
        generated = runtime.generate(record['input_ids'])
        if not args.rowlinear: assert generated['token_ids'] == spec['token_ids']
    output = ROOT / 'results/huginn_operator_diagnosis_20261127/wfd_stages' / (f'{args.sample.replace(":", "_")}_d{args.depth}' + ('_rowlinear' if args.rowlinear else ''))
    output.mkdir(parents=True, exist_ok=True)
    torch.save(traces, output / 'tensors.pt')
    positions = []
    for pos in sorted(wanted):
        a, b = traces['ar'][pos], traces['spec'][pos]
        rows = []
        for key in a:
            assert key in b, (pos, key)
            delta = (a[key].float() - b[key].float()).abs()
            rows.append(dict(stage=key, exact=bool(torch.equal(a[key],b[key])),
                max_abs_diff=float(delta.max()), differing_elements=int((delta!=0).sum()), elements=delta.numel()))
        positions.append(dict(position=pos, predicts_token=pos-length+2, stages=rows,
            first_different_stage=next((r for r in rows if not r['exact']), None)))
    write_json(output / 'summary.json', dict(sample_id=args.sample, depth=args.depth,
        first_divergence_token=first+1, ar_reproduced=True, original_spec_reproduced=generated['token_ids']==spec['token_ids'], rowlinear=args.rowlinear, positions=positions))
    print(json.dumps([dict(position=r['position'],first=r['first_different_stage']) for r in positions]), flush=True)


if __name__ == '__main__': main()
