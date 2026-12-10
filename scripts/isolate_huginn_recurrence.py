"""Replay the first differing WFD recurrence with identical input/prefix KV."""
import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.common import read_json, write_json


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--variant',choices=['first','rowlinear'],default='first');args=parser.parse_args()
    import torch
    from bench.worker import WfdRuntime
    job = read_json(ROOT/'configs/latency_huginn.json')
    job.update(model='huginn-3.5b',method='wfd',batch_size=1,mode='greedy',draft_depth=8,max_context_tokens=2048,measure_latency=False)
    runtime = WfdRuntime(job,ROOT/'models/Huginn-3.5B')
    from src.decoding import graph_blocks
    source = ROOT/'results/huginn_operator_diagnosis_20261127/wfd_stages'/('math500_4_d8_rowlinear' if args.variant=='rowlinear' else 'math500_4_d8')/'tensors.pt'
    traces = torch.load(source, weights_only=True)
    record = next(json.loads(s) for s in (ROOT/'results/huginn_native_ar_20261126/wfd/ar_records.jsonl').read_text().splitlines() if json.loads(s)['sample_id']=='math500:4')
    length = len(record['input_ids'])
    pos = length + (3 if args.variant=='rowlinear' else 0)
    steps = [26,18,10,2] if args.variant=='rowlinear' else [8,0]
    snapshots = {}
    metadata = {}
    with torch.inference_mode():
        state,_ = runtime.blocks.prefill(torch.tensor([record['input_ids']],device='cuda'),32,8)
        cache = state.kv_cache
        for position in traces['ar']:
            for step in range(1,33):
                for layer in range(4):
                    slot = 2+(step-1)*4+layer
                    cache.K[slot][0,position].copy_(traces['ar'][position][f'R/{step:02}/layer{layer}/K'])
                    cache.V[slot][0,position].copy_(traces['ar'][position][f'R/{step:02}/layer{layer}/V'])
        adapter = runtime.blocks.graph_adapter
        original_fa = graph_blocks._fa_varlen
        original_linear = torch.nn.Linear.forward
        def rowlinear(self,x):
            if x.numel() // x.shape[-1] > 1:
                return torch.cat([original_linear(self,row.reshape(1,1,-1)) for row in x.reshape(-1,x.shape[-1])],dim=1)
            return original_linear(self,x)
        for mode in ('batch','single','batch_q_contiguous','rowlinear','fullaccum_batch','fullaccum_single'):
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = not mode.startswith('fullaccum')
            n = 1 if mode in ('single','fullaccum_single') else len(steps)
            unit = adapter.make_unit(n)
            unit.set_positions(list(range(pos,pos+n)))
            for row in range(n):
                key=f'R/{steps[row]:02}/hidden' if steps[row]>0 else 'P/initial'
                unit.x[0,row].copy_(traces['ar'][pos+row][key])
                unit.e[0,row].copy_(traces['ar'][pos+row]['P/injected'])
            rows = {}
            meta = []
            handles = []
            for name,module in runtime.model.named_modules():
                if (name.startswith('transformer.core_block.') or name=='transformer.adapter') and not list(module.children()):
                    def hook(mod, inputs, output, name=name):
                        rows[name+'/input'] = inputs[0][0,0].detach().cpu().clone()
                        rows[name+'/output'] = output[0,0].detach().cpu().clone()
                    handles.append(module.register_forward_hook(hook))
            calls = [0]
            def fa(q,k,v,cu_q,cu_k,max_q,max_k,causal):
                call = calls[0]; calls[0] += 1
                layer,row = divmod(call,n)
                if row==0:
                    rows[f'attention{layer}/Q'] = q.detach().cpu().clone()
                    rows[f'attention{layer}/K'] = k[:pos+1].detach().cpu().clone()
                    rows[f'attention{layer}/V'] = v[:pos+1].detach().cpu().clone()
                    meta.append(dict(layer=layer,q_shape=list(q.shape),q_stride=list(q.stride()),q_contiguous=q.is_contiguous(),
                                     k_stride=list(k.stride()),max_q=max_q,max_k=max_k,cu_q=cu_q.tolist(),cu_k=cu_k.tolist()))
                result = original_fa(q.contiguous() if mode=='batch_q_contiguous' else q,k,v,cu_q,cu_k,max_q,max_k,causal)
                if row==0: rows[f'attention{layer}/output'] = result.detach().cpu().clone()
                return result
            try:
                with patch.object(graph_blocks,'_fa_varlen',fa), patch.object(torch.nn.Linear,'forward',rowlinear if mode=='rowlinear' or args.variant=='rowlinear' else original_linear):
                    result = adapter.r_step(unit,unit.x,steps[:n],grouped=False)
                rows['final'] = result[0,0].cpu().clone()
            finally:
                for handle in handles:handle.remove()
            snapshots[mode] = rows
            metadata[mode] = meta
        final_key=f'R/{steps[0]+1:02}/hidden'
        assert torch.equal(snapshots['batch']['final'],traces['spec'][pos][final_key]), 'Batch isolated replay did not reproduce'
        assert torch.equal(snapshots['single']['final'],traces['ar'][pos][final_key]), 'Single isolated replay did not reproduce'
        comparisons = {}
        for mode in ('batch','batch_q_contiguous','rowlinear','fullaccum_batch'):
            rows=[]
            for key,b in snapshots[mode].items():
                a=snapshots['fullaccum_single' if mode=='fullaccum_batch' else 'single'][key];delta=(a.float()-b.float()).abs()
                rows.append(dict(operator=key,exact=bool(torch.equal(a,b)),max_abs_diff=float(delta.max()),differing_elements=int((delta!=0).sum()),elements=delta.numel()))
            comparisons[mode]=rows
    out=ROOT/'results/huginn_operator_diagnosis_20261127'/('wfd_recurrence_rowlinear' if args.variant=='rowlinear' else 'wfd_recurrence')
    out.mkdir(parents=True,exist_ok=True)
    torch.save(snapshots,out/'tensors.pt')
    write_json(out/'summary.json',dict(sample_id='math500:4',position=pos,recurrence=steps[0]+1,
        identical_starting_hidden=True,identical_prompt_kv=True,actual_graph_outputs_reproduced=True,comparisons=comparisons,attention_metadata=metadata))
    print(json.dumps(read_json(out/'summary.json'),indent=2),flush=True)


if __name__=='__main__':main()
