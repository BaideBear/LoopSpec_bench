"""CUDA qualification against native DECODE and an independent dense oracle."""
from itertools import accumulate


def qualify_shared_prefix(*, dimensions=(64, 80, 128, 256), heads=2, launch=None):
    import torch
    from sglang.srt.layers.attention.triton_ops.decode_attention import decode_attention_fwd
    from .sglang_compat import DecodeRow
    from .shared_prefix_decode import pair_plan
    from .shared_prefix_decode_kernel import launch_shared
    launch = launch or launch_shared

    torch.manual_seed(81723)
    reports = []
    for dimension in dimensions:
        paths, owners, cursor = [], [], 1
        for length, common in ((99, 97), (194, 129), (256, 193), (258, 193), (514, 449)):
            prefix = tuple(range(cursor, cursor + common))
            cursor += common
            for offset in (0, 1):
                tail = tuple(range(cursor, cursor + length - common + offset))
                cursor += len(tail)
                paths.append(prefix + tail)
                owners.append(str(length))
        paths.append((cursor,))
        owners.append("singleton")
        cursor += 1
        rows = [DecodeRow(owner, 1, len(path)-1, path) for owner, path in zip(owners, paths)]
        plan = pair_plan(rows)
        if plan is None or not any(v[1] >= 0 for v in plan):
            raise ValueError("Witness did not exercise prefix reuse")
        lengths = [len(p) for p in paths]
        splits = max((length + 255) // 256 for length in lengths)
        ptr = torch.tensor(list(accumulate(lengths, initial=0)), device="cuda", dtype=torch.int32)
        indices = torch.tensor([s for p in paths for s in p], device="cuda", dtype=torch.int64)
        counts = torch.tensor([(n + 255)//256 for n in lengths], device="cuda", dtype=torch.int32)
        groups = torch.tensor(plan, device="cuda", dtype=torch.int32)
        q = torch.randn(len(rows), heads, dimension, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(cursor, heads, dimension, device="cuda", dtype=torch.bfloat16)
        v = torch.randn_like(k)
        # Distinct values in the divergent tails make a bad shared-tail load observable.
        for i, path in enumerate(paths):
            v[list(path[-min(8, len(path)):])] += (i + 1) * .5
        original_k, original_v = k.clone(), v.clone()
        scratch = torch.full((len(rows), heads, splits, dimension), float("nan"),
                             device="cuda", dtype=torch.float32)
        lse = torch.full(scratch.shape[:-1], float("nan"), device="cuda", dtype=torch.float32)
        native, actual = torch.empty_like(q), torch.empty_like(q)
        scale = dimension ** -.5
        decode_attention_fwd(q, k, v, native, ptr, indices, scratch, lse, counts,
                             splits, scale, 1.0, 1.0)
        scratch.fill_(float("nan"))
        lse.fill_(float("nan"))
        launch(q, k, v, groups, ptr, indices, counts, scratch, lse, actual, scale, splits)
        oracle = []
        for qi, path in enumerate(paths):
            keys, values = k[list(path)].double(), v[list(path)].double()
            scores = torch.einsum("hd,nhd->hn", q[qi].double(), keys) * scale
            oracle.append(torch.einsum("hn,nhd->hd", scores.softmax(-1), values))
        oracle = torch.stack(oracle)
        if not torch.equal(k, original_k) or not torch.equal(v, original_v):
            raise ValueError("Read-only prefix kernel modified KV")
        torch.testing.assert_close(actual, native, rtol=.02, atol=.02)
        torch.testing.assert_close(actual.double(), oracle, rtol=.02, atol=.02)
        reports.append(dict(dimension=dimension, heads=heads, lengths=lengths, plan=plan,
            paired_queries=sum(p[1] >= 0 for p in plan) * 2,
            all_queries_compared=True, kv_unchanged=True,
            finite=bool(torch.isfinite(actual).all().item()),
            exact_native=bool(torch.equal(actual, native)),
            native_max_abs=(actual.float()-native.float()).abs().max().item(),
            oracle_max_abs=(actual.double()-oracle).abs().max().item(),
            tolerance=dict(atol=.02, rtol=.02)))
    return dict(seed=81723, cases=reports, qualified=True, no_performance_measurement=True)
