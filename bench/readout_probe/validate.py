"""Adversarial readout validation, outside all timing and without model inputs.

Require exact token indices, including the legacy torch Top-2 tie behavior.
This may reject an otherwise mathematically valid tie policy; changing that
policy requires an explicit algorithm comparison rather than a silent kernel swap.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import torch

from .reference import reference, atol, rtol
from .baseline import normalized_top2


def fixtures(device, *, full=False):
    vocabularies = (257, 49152, 65536) if full else (257,)
    for vocabulary in vocabularies:
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            for scenario in ('random', 'uniform', 'tied_peaks', 'underflow', 'near_tie', 'strided'):
                generator = torch.Generator(device=device).manual_seed(19)
                base = torch.randn(4, vocabulary * (2 if scenario == 'strided' else 1),
                                   generator=generator, device=device, dtype=dtype)
                logits = base[:, ::2] if scenario == 'strided' else base
                if scenario == 'uniform': logits.zero_()
                elif scenario == 'tied_peaks':
                    logits.fill_(-10)
                    logits[:, [0, vocabulary//2, vocabulary-1]] = 10
                elif scenario == 'underflow':
                    logits.fill_(-10000)
                    logits[:, 0] = 10000
                    logits[:, -1] = 9992
                elif scenario == 'near_tie':
                    logits.fill_(-5)
                    logits[:, 0] = 1
                    logits[:, -1] = 1.00001
                # Non-monotone, repeated indexing must not be replaced by a
                # contiguous slice or a different set of request rows.
                indices = torch.tensor([3, 1, 3, 0, 2], device=device, dtype=torch.int64)
                yield dict(scenario=scenario, vocabulary=vocabulary, dtype=str(dtype)), logits, indices


def validate(operator, *, device='cpu', full=False):
    reports = []
    for dimensions, logits, indices in fixtures(device, full=full):
        original, original_indices = logits.clone(), indices.clone()
        expected_choices = logits.argmax(dim=-1)
        ids = torch.full((len(indices), 2), -1, device=device, dtype=torch.int64)
        probs = torch.full((len(indices), 2), float('nan'), device=device, dtype=torch.float32)
        mathematical = reference(logits, indices, torch.empty_like(ids), torch.empty_like(probs))
        legacy_ids, legacy_probs = normalized_top2(logits, indices)
        high_precision = logits[indices].double().softmax(dim=-1)
        oracle_probs = high_precision.gather(1, legacy_ids)
        operator(logits=logits, indices=indices, ids=ids, probs=probs)
        if not torch.equal(logits, original) or not torch.equal(indices, original_indices):
            raise ValueError(f'Input mutation: {dimensions}')
        if not torch.equal(expected_choices, logits.argmax(dim=-1)):
            raise ValueError(f'Target argmax changed: {dimensions}')
        if not torch.equal(ids, legacy_ids):
            raise ValueError(f'Draft token IDs or tie policy differ: {dimensions}')
        torch.testing.assert_close(probs, legacy_probs, rtol=rtol, atol=atol)
        reports.append(dict(dimensions, indices_exact=True, inputs_unchanged=True,
            target_argmax_unchanged=True, probabilities_close=True,
            max_absolute_probability_error=float((probs-legacy_probs).abs().max()),
            mathematical_ids_exact=torch.equal(ids, mathematical['ids']),
            mathematical_probabilities_close=torch.allclose(probs, mathematical['probs'], rtol=rtol, atol=atol),
            mathematical_max_absolute_error=float((probs-mathematical['probs']).abs().max()),
            legacy_mathematical_max_absolute_error=float((legacy_probs-mathematical['probs']).abs().max()),
            legacy_fp64_probability_error=float((legacy_probs-oracle_probs).abs().max()),
            formula_fp64_probability_error=float((mathematical['probs']-oracle_probs).abs().max())))
    return dict(kind='draft-readout-adversarial-validation-v1', status='legacy_contract_pass', device=str(device),
                full_model_vocabularies=full, cases=reports, count=len(reports),
                contract='Compatibility with existing torch FP32 softmax/top2; independent formula differences reported separately',
                mathematical_difference_cases=sum(not r['mathematical_probabilities_close'] for r in reports),
                scope='Synthetic operator correctness only; mathematical identity and model speed are not certified')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--solution', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--full', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists(): parser.error('Preserve prior validation; choose a new output')
    spec = importlib.util.spec_from_file_location('readout_to_validate', args.solution)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    result = validate(module.run_kernel, device=args.device, full=args.full)
    from hashlib import sha256
    result['solution_sha256'] = sha256(args.solution.read_bytes()).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(dict(status=result['status'], cases=result['count'], solution_sha256=result['solution_sha256'])))


if __name__ == '__main__': main()
