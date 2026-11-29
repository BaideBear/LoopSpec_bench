"""Paired fixed-batch timing for the shared Ouro runtime."""
import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import socket
import sys

from bench.common import MODELS, ROOT, UPSTREAM, digest, git_revision, project_path, read_json, write_json
from bench.latency import latency_fields

from .copyloop import CopyLoop
from .loopcache import LoopCacheDynamic
from .loopspec import LoopSpec
from .policies import GreedyPipeline, LoopFill
from .runtime import Request, Runtime
from .wavefront import WaveFront


def load_reference(path, model, manifest, budget):
    records = {}
    with path.open() as stream:
        for line in stream:
            item = json.loads(line)
            if (item["model"] != model or item["model_manifest_sha256"] != manifest
                    or item["method"] != "reference" or item["mode"] != "greedy"
                    or not item["reference_only"] or item["batch_size"] != 1):
                raise ValueError(f"Reference metadata differs for {item['sample_id']}")
            ids, output = item["input_ids"], item["token_ids"]
            if digest(ids) != item["input_sha256"] or len(output) != 1 or len(output[0]) < budget:
                raise ValueError(f"Reference input or output is invalid for {item['sample_id']}")
            key = item["sample_id"]
            if key in records:
                raise ValueError(f"Duplicate reference sample {key}")
            records[key] = (tuple(ids), tuple(output[0][:budget]))
    if not records:
        raise ValueError("Reference includes no samples")
    return records


def fixed_batches(records, batch, workload):
    keys = list(records)
    if workload == "historical":
        return [(key,) * batch for key in keys]
    if batch > len(keys):
        raise ValueError("Heterogeneous batch size exceeds the number of reference samples")
    batches = [tuple(keys[i:i + batch]) for i in range(0, len(keys) - batch + 1, batch)]
    if batch > 1 and any(len({len(records[key][0]) for key in case}) < 2 for case in batches):
        raise ValueError("Heterogeneous cases must include more than one prompt length")
    return batches


def first_difference(actual, expected):
    for index, (a, b) in enumerate(zip(actual, expected)):
        if a != b:
            return index
    return min(len(actual), len(expected)) if len(actual) != len(expected) else None


def policy_for(method, draft):
    return {
        "ar": lambda r: GreedyPipeline(r, 4),
        "wavefront": lambda r: WaveFront(r, 4, draft),
        "loopspec": lambda r: LoopSpec(r, 4, draft),
        "loopspec_dual": lambda r: LoopSpec(r, 4, 1, 2),
        "copyloop": lambda r: CopyLoop(r, 4, draft),
        "loopcache1": lambda r: LoopCacheDynamic(r, 4, draft),
        "loopfill": lambda r: LoopFill(r, 4, (1, 2)),
    }[method]


METHODS = ("wavefront", "loopspec", "copyloop", "loopcache1", "loopfill", "loopspec_dual")


def run_pair(runtime, requests, targets, method, draft, repeat, synchronize, peak_memory, reset_peak):
    packets, sequences = {}, {}
    order = ("ar", method) if repeat % 2 == 0 else (method, "ar")
    for arm in order:
        synchronize()
        reset_peak()
        result = runtime.run(requests, policy_for(arm, draft))
        synchronize()
        decoded = 0
        decode = 0.0
        rows = []
        for request, expected in zip(requests, targets, strict=True):
            r = result.requests[request.request_id]
            if len(r.tokens) != request.max_new_tokens:
                raise RuntimeError("Unexpected fixed-budget output length")
            decoded += len(r.tokens) - 1
            decode = max(decode, r.request_seconds - r.ttft_seconds)
            rows.append(dict(request_id=request.request_id, input_tokens=len(request.prompt),
                             input_sha256=digest(request.prompt), token_ids=r.tokens,
                             loop_steps=r.loop_steps, loop_rows=r.loop_rows,
                             first_hf_ar_difference=first_difference(r.tokens, expected),
                             **latency_fields(r.request_seconds, r.ttft_seconds, len(r.tokens), "shared_engine")))
        if len(requests) > 1 and decoded and not result.mixed_forwards:
            raise RuntimeError("No real mixed-request forwards in the fixed batch")
        sequences[arm] = [r["token_ids"] for r in rows]
        packets[arm] = dict(batch_seconds=result.elapsed_seconds, decode_seconds=decode,
                            decoded_tokens=decoded, output_tokens=decoded + len(rows),
                            peak_allocated_bytes=peak_memory(), recurrent_forwards=result.forwards,
                            mixed_forwards=result.mixed_forwards, max_width=result.max_width, requests=rows)
    first_ar = [first_difference(actual, ar)
                for actual, ar in zip(sequences[method], sequences["ar"], strict=True)]
    exact = all(d is None for d in first_ar) and all(
        r["first_hf_ar_difference"] is None for packet in packets.values() for r in packet["requests"])
    return dict(method=method, repeat=repeat, order=order, arms=packets, strict_match=exact,
                first_shared_ar_difference=first_ar, strict_batch_speedup=(
                    packets["ar"]["batch_seconds"] / packets[method]["batch_seconds"] if exact else None
                ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("ouro-1.4b", "ouro-2.6b"), required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=project_path, required=True)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS[:-1])
    parser.add_argument("--workload", choices=("historical", "heterogeneous"), required=True)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--draft", type=int, choices=(1, 2), default=1)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--cases", type=int)
    parser.add_argument("--attention", choices=("sdpa", "sglang_triton"), default="sglang_triton")
    args = parser.parse_args()
    if min(args.batch, args.tokens, args.repeats, args.cases if args.cases is not None else 1) < 1:
        parser.error("Batch, tokens, cases, and repeats must be positive")
    if len(set(args.methods)) != len(args.methods):
        parser.error("Methods must not be repeated")
    if args.output.exists():
        parser.error("Choose a new output path")
    path = args.model_root.resolve() / MODELS[args.model]
    manifest = read_json(path / "benchmark_manifest.json")
    if not manifest["weights_verified"]:
        raise ValueError("Weights must have a verified manifest")
    records = load_reference(args.reference, args.model, manifest["manifest_sha256"], args.tokens)
    cases = fixed_batches(records, args.batch, args.workload)[:args.cases]
    if any(len(records[key][0]) + args.tokens > 2048 for case in cases for key in case):
        raise ValueError("Input exceeds the fixed benchmark context configuration")

    import torch
    from .ouro import OuroExecutor

    if torch.cuda.device_count() != 1:
        raise ValueError("Pin a single GPU for each pair before running")
    sys.path.insert(0, str(UPSTREAM["wfd"]))
    try:
        from src.recursive_models.ouro_wrapper import OuroWrapper

        wrapper = OuroWrapper.from_pretrained(str(path), dtype=torch.float16, attn_implementation="eager")
    finally:
        sys.path.pop(0)
    model = wrapper.model
    max_rows = args.batch * 49  # (S,K,X)=(4,1,2), 6 copied tokens is a conservative lane bound.
    capacity = max(sum(len(records[key][0]) + args.tokens for key in case) for case in cases) + max_rows
    executor = OuroExecutor(model, 4, capacity, attention=args.attention, max_rows=max_rows)
    runtime = Runtime(executor, args.batch, max_rows)
    all_pairs = []
    device = torch.cuda.get_device_properties(0)
    setup = dict(model=args.model, model_manifest_sha256=manifest["manifest_sha256"],
                 backend=f"shared_eager_{args.attention}", dtype="float16", workload=args.workload,
                 batch=args.batch, draft=args.draft, tokens=args.tokens, repeats=args.repeats,
                 host=socket.gethostname(), gpu=device.name, gpu_uuid=str(getattr(device, "uuid", None)),
                 cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                 git_commit=git_revision(ROOT), reference_sha256=hashlib.sha256(args.reference.read_bytes()).hexdigest(),
                 runtime={pkg: version(pkg) for pkg in ("torch", "triton", "transformers", "sglang")},
                 code_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in sorted(Path(__file__).parent.glob("*.py"))})
    for case in cases:
        reqs = [Request(f"{key}/{i}", records[key][0], args.tokens) for i, key in enumerate(case)]
        targets = [records[key][1] for key in case]
        for method in args.methods:
            run_pair(runtime, reqs, targets, method, args.draft, 0, torch.cuda.synchronize,
                     torch.cuda.max_memory_allocated, torch.cuda.reset_peak_memory_stats)
        for repeat in range(args.repeats):
            for method in args.methods:
                record = run_pair(runtime, reqs, targets, method, args.draft, repeat, torch.cuda.synchronize,
                                  torch.cuda.max_memory_allocated, torch.cuda.reset_peak_memory_stats)
                all_pairs.append(dict(samples=case, **record))
                write_json(args.output, dict(schema_version=1, status="running", setup=setup, pairs=all_pairs))
                print(method, case, repeat, "strict=" + str(record["strict_match"]), flush=True)
    write_json(args.output, dict(schema_version=1, status="ok", setup=setup, pairs=all_pairs))


if __name__ == "__main__":
    main()
