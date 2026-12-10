"""A KV-free, identical-input reproduction of WFD RMSNorm shape sensitivity."""
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from bench.common import read_json,write_json


def main():
    import torch
    from bench.worker import WfdRuntime
    job=read_json(ROOT/'configs/latency_huginn.json')
    job.update(model='huginn-3.5b',method='wfd',batch_size=1,mode='greedy',draft_depth=8,max_context_tokens=2048,measure_latency=False)
    runtime=WfdRuntime(job,ROOT/'models/Huginn-3.5B')
    source=ROOT/'results/huginn_operator_diagnosis_20261127/wfd_recurrence_rowlinear/tensors.pt'
    trace=torch.load(source,weights_only=True)
    key='transformer.core_block.1.norm_1/input'
    assert torch.equal(trace['batch'][key],trace['single'][key])
    x=trace['single'][key].cuda().reshape(1,1,-1)
    batch=x.repeat(1,4,1)
    norm=runtime.model.transformer.core_block[1].norm_1
    with torch.inference_mode():
        a=norm(x)[0,0];b=norm(batch)[0,0]
        mean_a=x.float().pow(2).mean(-1,keepdim=True)
        mean_b=batch.float().pow(2).mean(-1,keepdim=True)[:,:1]
        norm_a=norm._norm(x.float())[0,0]
        norm_b=norm._norm(batch.float())[0,0]
        delta=(a.float()-b.float()).abs()
        assert torch.equal(a.cpu(),trace['single']['transformer.core_block.1.norm_1/output'])
        assert torch.equal(b.cpu(),trace['batch']['transformer.core_block.1.norm_1/output'])
        result=dict(operator=key.rsplit('/',1)[0],identical_input_repeated_four_times=True,
            single_shape=list(x.shape),batch_shape=list(batch.shape),
            single_mean_square=float(mean_a.item()),batch_mean_square=float(mean_b.item()),
            mean_square_abs_diff=float((mean_a-mean_b).abs().max()),
            fp32_normalized_max_abs_diff=float((norm_a-norm_b).abs().max()),
            bf16_differing_elements=int((delta!=0).sum()),elements=delta.numel(),
            bf16_max_abs_diff=float(delta.max()),actual_outputs_reproduced=True,
            no_attention_or_kv_in_this_control=True)
    out=ROOT/'results/huginn_operator_diagnosis_20261127/wfd_norm'
    out.mkdir(parents=True,exist_ok=True);write_json(out/'summary.json',result)
    print(result,flush=True)


if __name__=='__main__':main()
