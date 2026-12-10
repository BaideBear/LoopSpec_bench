"""Check shared BF16 AR and continuous queue occupancy on frozen PackLoop inputs."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.common import MODELS, ROOT, UPSTREAM, decode_json_bytes, digest, git_revision, project_path, read_json, write_json
from bench.recurrent.benchmark import token_difference
from bench.recurrent.matrix import OURO_DEPTH, sha256_file
from bench.recurrent.policies import GreedyPipeline
from bench.recurrent.runtime import Runtime
from scripts.freeze_packloop_gsm8k import CONCURRENCIES, CONTEXTS, MODEL_KEYS, OUTPUT_TOKENS, SET_SIZE
from scripts.run_packloop_gsm8k_hf import load_workload, reference_setup, verify_reference


KIND = "packloop-gsm8k-shared-ar-preflight-v1"


class QueueAudit:
    """Observe real prefill/decode calls without instrumenting timed runs."""

    def __init__(self, executor, requests, concurrency):
        self.executor = executor
        self.queue = tuple(r.request_id for r in requests)
        self.concurrency = concurrency
        self.admitted = 0
        self.live = set()
        self.decoded = set()
        self.admissions = []
        self.forwards = Counter()
        self.backlogged_forwards = Counter()

    def prefill(self, batch):
        ids = tuple(item.request.request_id for item in batch)
        count = min(self.concurrency - len(self.live), len(self.queue) - self.admitted)
        if not count or ids != self.queue[self.admitted:self.admitted + count]:
            raise ValueError("Prefill skipped an available slot or changed FIFO order")
        self.admissions.append(dict(request_ids=ids, already_live=len(self.live)))
        self.admitted += count
        self.live.update(ids)
        return self.executor.prefill(batch)

    def advance(self, batch):
        ids = {lane.key[0] for lane in batch}
        if not ids or not ids <= self.live:
            raise ValueError("Decode used an unadmitted request or an empty batch")
        self.forwards[len(ids)] += 1
        if self.admitted < len(self.queue):
            if len(self.live) != self.concurrency:
                raise ValueError("Decode left a slot idle while requests were waiting")
            self.backlogged_forwards[len(ids)] += 1
        self.decoded.update(ids)
        return self.executor.advance(batch)

    def retain(self, retention):
        return self.executor.retain(retention)

    def close(self, request_id):
        self.live.remove(request_id)
        return self.executor.close(request_id)

    def finish(self, result):
        n = self.concurrency
        if (self.live or self.admitted != len(self.queue) or self.decoded != set(self.queue)
                or result.requests.keys() != self.decoded or result.max_forward_requests != n
                or result.forwards != sum(self.forwards.values())
                or result.mixed_forwards != sum(v for k, v in self.forwards.items() if k > 1)
                or (len(self.queue) > n and (len(self.admissions) < 2 or not self.backlogged_forwards[n]))):
            raise ValueError("Run did not decode the whole queue or use its claimed concurrency")
        return dict(prefill_admissions=self.admissions, max_decode_requests=n,
                    decode_forwards_by_requests=dict(self.forwards),
                    backlogged_decode_forwards_by_requests=dict(self.backlogged_forwards))


def preflight(executor, requests, expected, concurrency, *, depth=OURO_DEPTH):
    ids = [r.request_id for r in requests]
    if (not 1 <= concurrency <= len(requests) or len(set(ids)) != len(ids) or set(expected) != set(ids)
            or any(r.arrival_tick or r.sampling is not None or r.eos_ids or r.max_new_tokens < 2
                   or len(expected[r.request_id]) != r.max_new_tokens for r in requests)):
        raise ValueError("Expected a resident FIFO queue of fixed-budget greedy requests and complete HF references")
    run, queue = audited_queue_run(executor, requests, concurrency, concurrency, lambda r: GreedyPipeline(r, depth))
    comparisons = []
    for r in requests:
        row = run.requests[r.request_id]
        if row.stop != "length" or len(row.tokens) != r.max_new_tokens:
            raise ValueError(f"Shared AR did not return its fixed token budget for {r.request_id}")
        comparisons.append(dict(request_id=r.request_id, input_sha256=digest(r.prompt),
                                output_sha256=digest(row.tokens), output_tokens=len(row.tokens),
                                hf_output_sha256=digest(expected[r.request_id]),
                                first_hf_difference=token_difference(row.tokens, expected[r.request_id])))
    match = sum(row["first_hf_difference"] is None for row in comparisons)
    return dict(status="ok" if match == len(comparisons) else "mismatch",
                request_count=len(comparisons), hf_exact_requests=match, queue=queue, requests=comparisons)


def audited_queue_run(executor, requests, concurrency, rows, make_policy, *, batch_policy=None):
    tracked = QueueAudit(executor, requests, concurrency)
    run = Runtime(tracked, concurrency, rows).run(requests, make_policy, continuous=True, batch_policy=batch_policy)
    return run, tracked.finish(run)


def load_shared_executor(model_path, context, concurrency, *, memory_fraction=None, wavefront_tail=0):
    from bench.recurrent.sglang_ouro import SGLangOuroExecutor, load_recurrent_runner

    context += OUTPUT_TOKENS + wavefront_tail
    capacity = concurrency * context
    rows = concurrency * min(OURO_DEPTH * 8, OUTPUT_TOKENS - 1)
    sys.path.insert(0, str(UPSTREAM["loopspec"]))
    try:
        runner, state = load_recurrent_runner(model_path, OURO_DEPTH * capacity, rows, context=context,
                                              dtype="bfloat16", deterministic=True, native_packloop=True,
                                              mem_fraction_static=memory_fraction)
    finally:
        sys.path.pop(0)
    executor = SGLangOuroExecutor(runner, OURO_DEPTH, capacity, rows, state)
    arena = dict(mapping_rows=rows, logical_kv_slots=capacity)
    if memory_fraction is not None:
        arena["sglang_memory_fraction"] = memory_fraction
    if wavefront_tail:
        arena["wavefront_tail_slots_per_request"] = wavefront_tail
    return executor, arena


def verify_preflight(report, setup, requests, expected, concurrency, reference_sha256):
    """Recheck terminal fixed-budget, resident FIFO evidence without CUDA."""
    full = len(requests) == SET_SIZE
    if ((report.get("schema_version"), report.get("kind"), report.get("diagnostic_only"),
         report.get("setup"), report.get("full_reference"), report.get("concurrency"),
         report.get("reference_sha256"), report.get("request_count")) !=
            (1, KIND, True, setup, full, concurrency, reference_sha256, len(requests))
            or not 1 <= concurrency <= len(requests)):
        raise ValueError("PackLoop AR preflight does not match the frozen request and reference identity")
    identity = report["identity"]
    arena = dict(mapping_rows=concurrency * min(OURO_DEPTH * 8, OUTPUT_TOKENS - 1),
                 logical_kv_slots=concurrency * (setup["context"] + OUTPUT_TOKENS))
    if ((identity["model"], identity["model_manifest_sha256"], identity["dtype"], identity["attention_backend"],
         identity["page_size"], identity["deterministic"], identity.get("loopspec_commit")) !=
            (setup["model"], setup["model_manifest_sha256"], "torch.bfloat16", "triton", 1, True,
             report["loopspec_commit"]) or not identity.get("native_packloop_sha256") or report["arena"] != arena):
        raise ValueError("PackLoop AR preflight engine or arena differs from the queue protocol")

    if (len(report["requests"]) != len(requests) or expected.keys() != {r.request_id for r in requests}
            or any(r.max_new_tokens != OUTPUT_TOKENS or r.eos_ids or r.sampling is not None
                   or r.arrival_tick for r in requests)):
        raise ValueError("PackLoop AR preflight does not cover the full fixed-budget queue")
    matched = 0
    for request, row in zip(requests, report["requests"], strict=True):
        target = expected[request.request_id]
        target_sha = digest(target)
        actual_sha = row["output_sha256"]
        first = row["first_hf_difference"]
        if ((row["request_id"], row["input_sha256"], row["hf_output_sha256"], row["output_tokens"]) !=
                (request.request_id, digest(request.prompt), target_sha, OUTPUT_TOKENS)
                or not _digest(actual_sha) or len(target) != OUTPUT_TOKENS or (first is None) != (actual_sha == target_sha)):
            raise ValueError(f"Invalid preflight output evidence for {request.request_id}")
        if first is None:
            matched += 1
            continue
        index, actual, hf = (first[k] for k in ("index", "actual", "expected"))
        if (type(index) is not int or not 0 <= index < len(target)
                or type(actual) is not int or actual < 0 or type(hf) is not int
                or hf != target[index] or actual == hf):
            raise ValueError(f"Invalid preflight first token difference for {request.request_id}")
    if (report["status"], report["hf_exact_requests"]) != ("ok" if matched == len(requests) else "mismatch", matched):
        raise ValueError("Preflight verdict contradicts request evidence")

    queue = report["queue"]
    groups = [requests[i:i + concurrency] for i in range(0, len(requests), concurrency)]
    admissions = [dict(request_ids=[r.request_id for r in group], already_live=0) for group in groups]
    per_group = OURO_DEPTH * (OUTPUT_TOKENS - 1)
    forwards = Counter(len(group) for group in groups)
    backlogged = Counter(len(group) for group in groups[:-1])
    if (digest(queue["prefill_admissions"]) != digest(admissions)
            or queue["max_decode_requests"] != concurrency
            or {str(k): n * per_group for k, n in forwards.items()}
            != {str(k): n for k, n in queue["decode_forwards_by_requests"].items()}
            or {str(k): n * per_group for k, n in backlogged.items()}
            != {str(k): n for k, n in queue["backlogged_decode_forwards_by_requests"].items()}):
        raise ValueError("PackLoop AR preflight FIFO sequence or actual batch forward counts differ")
    return matched == len(requests)


def _digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--cohort-sha256", required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--reference-sha256", required=True)
    parser.add_argument("--model", choices=MODEL_KEYS, required=True)
    parser.add_argument("--context", type=int, choices=CONTEXTS, required=True)
    parser.add_argument("--sample-set", type=int, required=True)
    parser.add_argument("--concurrency", type=int, choices=CONCURRENCIES, required=True)
    parser.add_argument("--limit", type=int, choices=range(1, SET_SIZE), help="Match a diagnostic HF prefix only")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=project_path)
    mode.add_argument("--verify-only", type=Path, help="Verify saved preflight evidence without loading CUDA")
    args = parser.parse_args()
    if (args.output is not None and args.output.exists()) or args.concurrency > (args.limit or SET_SIZE):
        parser.error("Choose a new output and a concurrency that fits the reference queue")
    payload = args.reference.read_bytes()
    if sha256(payload).hexdigest() != args.reference_sha256:
        raise ValueError("Independent reference file hash differs")
    manifest, requests = load_workload(args.assets, args.cohort, args.cohort_sha256, args.model,
                                       args.context, args.sample_set)
    requests = requests[:args.limit]
    setup = reference_setup(args.model, manifest, args.context, args.sample_set, args.cohort_sha256, requests)
    reference = decode_json_bytes(args.reference, payload)
    expected = verify_reference(reference, setup, requests, allow_diagnostic=args.limit is not None)

    if args.verify_only is not None:
        result = read_json(args.verify_only)
        passed = verify_preflight(result, setup, requests, expected, args.concurrency, args.reference_sha256)
        print(f"verified {result['status']}: shared AR matches {result['hf_exact_requests']}/{len(requests)} requests")
        return 0 if passed else 1

    import torch

    from bench.recurrent.packloop_calibrate import engine_identity

    if torch.cuda.device_count() != 1:
        raise ValueError("Pin exactly one physical GPU")
    # Use the same row and slot bounds for the future AR and packed arms.
    path = args.assets / "models" / MODELS[args.model]
    executor, arena = load_shared_executor(path, args.context, args.concurrency)
    identity = engine_identity(executor, args.model, manifest["manifest_sha256"], None)
    with torch.inference_mode():
        result = preflight(executor, requests, expected, args.concurrency)
    report = dict(schema_version=1, kind=KIND, diagnostic_only=True, setup=setup, concurrency=args.concurrency,
                  full_reference=args.limit is None, reference_sha256=args.reference_sha256, identity=identity,
                  git_commit=git_revision(ROOT), driver_sha256=sha256_file(Path(__file__)),
                  loopspec_commit=git_revision(UPSTREAM["loopspec"]), arena=arena, **result)
    passed = verify_preflight(report, setup, requests, expected, args.concurrency, args.reference_sha256)
    write_json(args.output, report)
    print(f"{result['status']} shared AR matches {result['hf_exact_requests']}/{len(requests)} requests", flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
