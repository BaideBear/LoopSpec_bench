"""Native server AR/draft logits and a decode-only GEMM-shape intervention."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.common import read_json, write_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--method', choices=['loopspec', 'copyloop'], required=True)
    p.add_argument('--mode', choices=['native', 'linear'], required=True)
    p.add_argument('--sample', default='gsm8k:0')
    args = p.parse_args()
    os.environ['NO_PROXY'] = '127.0.0.1,localhost'
    os.environ['no_proxy'] = '127.0.0.1,localhost'
    from bench.worker import ServerRuntime
    out = ROOT / 'results/huginn_operator_diagnosis_20261127' / args.method / args.mode
    out.mkdir(parents=True, exist_ok=True)
    backend = ROOT / 'local/huginn_operator_backends' / args.method / args.mode
    original = ROOT / 'local/huginn_backends' / args.method
    if not backend.exists():
        shutil.copytree(original / 'sglang_recurrent', backend / 'sglang_recurrent', ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    init = backend / 'sglang_recurrent/__init__.py'
    expected_init = (original / 'sglang_recurrent/__init__.py').read_text()+'\nfrom bench.huginn_operator_audit import install_server_audit\ninstall_server_audit()\n'
    if init.read_text() != expected_init:
        assert init.read_text() == (original / 'sglang_recurrent/__init__.py').read_text()
        init.write_text(expected_init)
    write_json(backend / 'audit_manifest.json', dict(changes='Project helper adds CPU logits traces and optional decode-only rowwise linear/matmul; native scheduler, attention and cache unchanged',
        original_init_sha256=hashlib.sha256((original/'sglang_recurrent/__init__.py').read_bytes()).hexdigest(),
        traced_init_sha256=hashlib.sha256(init.read_bytes()).hexdigest()))
    job = read_json(ROOT / 'configs/latency_huginn.json')
    job.update(model='huginn-3.5b', method=args.method, batch_size=1, mode='greedy', draft_depth=8,
        max_context_tokens=2048, measure_latency=False, server_log=str(out/'server.log'),
        port=34500+int(os.environ.get('CUDA_VISIBLE_DEVICES','0')), diagnostic_counters=True,
        counter_backend_root=str(backend))
    source = ROOT / 'results/huginn_native_ar_20261126' / args.method / 'ar_records.jsonl'
    record = next(json.loads(s) for s in source.read_text().splitlines() if json.loads(s)['sample_id'] == args.sample)
    os.environ['BENCH_OPERATOR_MODE'] = args.mode
    comparisons = []
    baseline_logits = []
    for baseline, depth in ((True,8),(False,8),(False,16)):
        job['draft_depth'] = depth
        logfile = out / ('ar_logits.jsonl' if baseline else f'd{depth}_logits.jsonl')
        os.environ['BENCH_OPERATOR_LOG'] = str(logfile)
        runtime = ServerRuntime(job, ROOT/'models/Huginn-3.5B', baseline=baseline)
        try:
            offset = logfile.stat().st_size if logfile.exists() else 0
            generated = runtime.generate(record['input_ids'])
            with logfile.open() as stream:
                stream.seek(offset)
                captured = [json.loads(s) for s in stream if s.strip()]
            if baseline:
                assert generated['token_ids'] == record['token_ids'], 'AR changed under tracing'
                baseline_logits = [r['rows'][0] for r in captured if r['kind']=='native_sampler']
                assert len(baseline_logits) == 128, len(baseline_logits)
                assert [r['argmax'] for r in baseline_logits] == record['token_ids'][0]
                continue
            path = ROOT / f'results/huginn_humaneval_20261126/huginn_bank_v2/full/main/{args.method}_huginn-3.5b_d{depth}_b1_greedy.jsonl'
            spec = next(json.loads(s) for s in path.read_text().splitlines() if json.loads(s)['sample_id']==args.sample and json.loads(s)['repeat']==0)
            if args.mode=='native':
                assert generated['token_ids']==spec['token_ids'], 'Spec changed under tracing'
            tokens = generated['token_ids'][0]
            first = next((i for i,(a,b) in enumerate(zip(tokens, record['token_ids'][0])) if a!=b), None)
            final_events = [dict(**row, **endpoint) for event in captured if event['kind']=='draft_decision'
                            for row,endpoint in zip(event['rows'],event['endpoints']) if endpoint['kind']=='final']
            candidates = [r for r in final_events if r['index']==first and r['argmax']==tokens[first]] if first is not None else []
            row = dict(method=args.method, mode=args.mode, sample_id=args.sample, depth=depth,
                ar_spec_exact=tokens==record['token_ids'][0], original_spec_reproduced=generated['token_ids']==spec['token_ids'],
                first_divergence_token=first+1 if first is not None else None,
                ar_at_divergence=baseline_logits[first] if first is not None else None,
                draft_at_divergence=candidates, token_ids=tokens)
            comparisons.append(row)
            write_json(out/'summary.json', dict(comparisons=comparisons, ar_reproduced=True,
                protocol='Same BF16 weights/statebank, native CUDA graphs, sampler and scheduler; optional rowwise decode GEMMs only', diagnostic_only=True))
            print(json.dumps({k:v for k,v in row.items() if k!='token_ids'}), flush=True)
        finally:
            runtime.close()


if __name__=='__main__': main()
