"""Summarize original Nsight SQLite exports without treating profiles as timings."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sqlite3


def union_ns(intervals):
    total = 0
    stop = -1
    for start, end in sorted(intervals):
        total += max(0, end - max(start, stop))
        stop = max(stop, end)
    return total


def analyze(path):
    con = sqlite3.connect(path)
    strings = dict(con.execute('SELECT id,value FROM StringIds'))
    nvtx = [(s, e, text or strings.get(tid, '')) for s, e, text, tid in con.execute(
        'SELECT start,end,text,textId FROM NVTX_EVENTS WHERE eventType=59 AND end IS NOT NULL')]
    names = {'core_pass', 'recurrent_model', 'coda_model', 'prelude_model', 'decode_metadata',
             'readout_select', 'routes', 'forest_plan', 'policy_plan'}
    scopes = [(s, e, name) for s, e, name in nvtx if name in names]
    bounds = [(s, e) for s, e, n in scopes if n == 'core_pass']
    assert len(bounds) == 128
    kernels = list(con.execute('SELECT start,end,correlationId,demangledName FROM CUPTI_ACTIVITY_KIND_KERNEL'))
    api = {c: (s, e, strings[n]) for s, e, c, n in con.execute(
        'SELECT start,end,correlationId,nameId FROM CUPTI_ACTIVITY_KIND_RUNTIME')}
    by_scope, by_kernel, api_time = Counter(), Counter(), Counter()
    for s, e, corr, name in kernels:
        by_kernel[strings[name]] += e - s
        launched = api.get(corr)
        if launched is None:
            scope = 'unattributed'
        else:
            nested = [(a, b, n) for a, b, n in scopes if a <= launched[0] < b]
            scope = max(nested, default=(0, 0, 'outside_named_ranges'))[2]
        by_scope[scope] += e - s
    for start, end, name in api.values(): api_time[name] += end - start
    start = min(s for s, _ in bounds)
    end = max(max(e for _, e in bounds), max(e for _, e, _, _ in kernels))
    clipped = [(max(s, start), min(e, end)) for s, e, _, _ in kernels if e > start and s < end]
    inclusive = {name: sum(e - s for s, e, n in scopes if n == name) / 1e6 for name in names}
    con.close()
    return dict(window_ms=(end-start)/1e6, kernel_union_ms=union_ns(clipped)/1e6,
        kernel_active_fraction=union_ns(clipped)/(end-start),
        nvtx_inclusive_ms=inclusive, gpu_kernel_ms_by_launch_scope={k:v/1e6 for k,v in by_scope.items()},
        top_gpu_kernels_ms={k:v/1e6 for k,v in by_kernel.most_common(8)},
        top_cuda_api_ms={k:v/1e6 for k,v in api_time.most_common(12)},
        kernels=len(kernels), capture_forwards=len(bounds))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = dict(role='diagnostic_only_not_timing',
        limits=['Nsight injection changes runtime; these durations are not speedup measurements',
                'NVTX inclusive durations are nested and must not be summed',
                'GPU launch-scope attribution uses CUDA API correlation, not GPU start containment',
                'No assertion that an isolated long CPU interval is JIT compilation'], arms={})
    for arm in ('wavefront', 'feedback4r816raw', 'conditional4r81608'):
        folder = args.directory/arm
        p = folder/'profile.json.gz'
        receipt = json.loads(gzip.decompress(p.read_bytes()))
        assert receipt['kind'] == 'forest-development-profile-v1' and receipt['status'] == 'complete'
        assert len(receipt['profile']['captured']) == 128
        assert all(a['speedup'] is None and a['tokens_per_second'] is None for a in receipt['arms'].values())
        for a in receipt['arms'].values():
            assert a['status'] == 'ok' and a['first_differences'] == [None]*64
            assert [r['output_sha256'] for r in a['timing']['requests']] == [
                r['output_sha256'] for r in receipt['arms']['ar']['timing']['requests']]
        histogram = Counter(r['cells'] for r in receipt['profile']['captured'])
        result['arms'][arm] = dict(analyze(folder/(arm+'.sqlite')),
            captured_rows=dict(total=sum(k*v for k,v in histogram.items()), max=max(histogram),
                               histogram=sorted(histogram.items())), gpu_uuid=receipt['gpu_uuid'],
            source_commit=receipt['code_commit'], inputs_sha256=receipt['inputs_sha256'],
            receipt_sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    assert len({r['gpu_uuid'] for r in result['arms'].values()}) == 1
    args.output.write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__': main()
