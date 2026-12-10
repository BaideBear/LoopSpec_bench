"""Untimed witnesses for logit-rank versus FP32-probability-rank differences."""
import argparse,importlib.util,json,math
from hashlib import sha256
from pathlib import Path
import torch
from bench.readout_probe.baseline import normalized_top2


def fixtures(device, vocabularies=(49152,65536)):
    for v in vocabularies:
        for dtype in (torch.float16,torch.bfloat16,torch.float32):
            for scenario in ('zero_second','rounded_peaks','masked_chunk'):
                x=torch.full((4,v),-201.,device=device,dtype=dtype)
                if scenario=='zero_second':
                    x[:,0]=0.
                    for row in range(4):x[row,v//4+17*row]=-200.
                elif scenario=='rounded_peaks':
                    x.fill_(-5.);x[:,0]=1e-10;x[:,v//2]=0.;x[:,-1]=-1e-10
                else:
                    g=torch.Generator(device=device).manual_seed(19)
                    x=torch.randn(4,v,device=device,dtype=dtype,generator=g)
                    x[:,:1024]=-float('inf')
                indices=torch.tensor([3,1,3,0,2],device=device,dtype=torch.int64)
                yield dict(scenario=scenario,vocabulary=v,dtype=str(dtype),
                           finite_input_contract=scenario!='masked_chunk'),x,indices


def safe_values(x):
    return [[float(v) if math.isfinite(float(v)) else str(float(v)) for v in row] for row in x.tolist()]


def examine(operator,device):
    reports=[]
    for metadata,logits,indices in fixtures(device):
        snapshot=logits.clone();target=logits.argmax(-1)
        expected_ids,expected_probs=normalized_top2(logits,indices)
        ids=torch.empty_like(expected_ids);probs=torch.empty_like(expected_probs)
        operator(logits,indices,ids,probs)
        reports.append(dict(**metadata,ids_equal=torch.equal(ids,expected_ids),
            probabilities_close=torch.allclose(probs,expected_probs,rtol=1e-5,atol=1e-7),
            finite_outputs=bool(torch.isfinite(probs).all()),
            inputs_unchanged=torch.equal(snapshot,logits),target_argmax_unchanged=torch.equal(target,logits.argmax(-1)),
            expected_ids=expected_ids.tolist(),actual_ids=ids.tolist(),
            expected_probs=safe_values(expected_probs),actual_probs=safe_values(probs)))
    return dict(scope='Synthetic correctness witnesses only; no inference or event timing',cases=reports,
        count=len(reports),finite_contract_failures=sum(r['finite_input_contract'] and not (r['ids_equal'] and r['probabilities_close']) for r in reports),
        masked_chunk_failures=sum(not r['finite_input_contract'] and not (r['ids_equal'] and r['probabilities_close']) for r in reports),
        all_inputs_and_target_argmax_unchanged=all(r['inputs_unchanged'] and r['target_argmax_unchanged'] for r in reports))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--solution',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cuda',choices=('cuda','cpu'));a=p.parse_args()
    if a.output.exists():p.error('Preserve prior witness output')
    spec=importlib.util.spec_from_file_location('readout_regression_candidate',a.solution)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    report=examine(module.run_kernel,a.device);report.update(solution_sha256=sha256(a.solution.read_bytes()).hexdigest(),
        witness_source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),device=a.device,
        gpu_uuid=str(torch.cuda.get_device_properties(0).uuid) if a.device=='cuda' else None)
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='cases'}))


if __name__=='__main__':main()
