"""Locate the first same-prefix difference between archived Huginn AR backends."""
import argparse
from contextlib import nullcontext
from importlib.metadata import version
from pathlib import Path
import socket
import sys

from bench.common import MODELS, ROOT, UPSTREAM, digest, git_revision, project_path, read_json, write_json

from .benchmark import token_difference
from .huginn_stage_trace import QKVReplay, StageTrace, compare_stage_traces
from .matrix import CONFIG, HUGINN_DEPTH, HUGINN_INITIAL_STATE, historical_records, sha256_file
from .policies import GreedyPipeline
from .runtime import Request, Runtime

MODEL = "huginn-3.5b"
SCHEMA = "huginn-ar-probe-v1"


def validate_trace(events, prompt, output):
    prefix = list(prompt)
    for event, token in zip(events, output, strict=True):
        if (event["prefix_tokens"], event["prefix_sha256"], event["argmax"]) != (
            len(prefix), digest(prefix), token,
        ):
            raise ValueError("An AR readout differs from its actual token or causal prefix")
        prefix.append(token)


def compare_traces(hf, shared):
    """Stop at the first disagreement, before the inputs to the models can diverge."""
    if len(hf) != len(shared):
        raise ValueError("AR traces have different token budgets")
    for index, (expected, actual) in enumerate(zip(hf, shared, strict=True)):
        if any(actual[key] != expected[key] for key in ("prefix_tokens", "prefix_sha256")):
            raise ValueError(f"Different causal prefixes before first argmax disagreement at index {index}")
        if expected["argmax"] != actual["argmax"]:
            return dict(index=index, hf=expected, shared=actual)
    return None


def shared_probe(args, path, prompt, seed, context, *, qkv_reference=None):
    from .sglang_huginn import TargetLogitAudit, load_sglang_huginn, verify_huginn_backend

    backend = args.huginn_backend_root or args.assets / "local/huginn_backends/loopspec"
    manifest = verify_huginn_backend(backend, loopspec_commit=git_revision(UPSTREAM["loopspec"]),
                                     copyloop_commit=git_revision(UPSTREAM["copyloop"]))
    sys.path.insert(0, str(backend.resolve()))
    try:
        executor = load_sglang_huginn(
            path, HUGINN_DEPTH, args.batch * (len(prompt) + args.tokens + 1), args.batch,
            coda_depths=(HUGINN_DEPTH,), context=context, seed=seed, deterministic=args.deterministic,
        )
    finally:
        sys.path.pop(0)
    audit = executor.audit = TargetLogitAudit()
    audit.begin()
    requests = [Request(f"{args.sample}/{i}", prompt, args.tokens) for i in range(args.batch)]
    runtime = Runtime(executor, args.batch, args.batch)
    stage_type = QKVReplay if qkv_reference is not None else StageTrace
    stage = stage_type(args.stage_index) if args.stage_index is not None else None
    with stage.install(executor.model, executor=executor, request=requests[0]) if stage else nullcontext():
        result = runtime.run(requests, lambda request: GreedyPipeline(request, HUGINN_DEPTH))
    if result.max_forward_requests != args.batch:
        raise ValueError("Shared AR did not actually decode the requested batch")
    output = [result.requests[r.request_id].tokens for r in requests]
    by_request = {r.request_id: [] for r in requests}
    for event in audit.events:
        by_request[event["request_id"]].append(event)
    details = dict(
        deterministic=args.deterministic, backend_manifest_sha256=manifest,
        sglang_version=version("sglang"), max_forward_requests=result.max_forward_requests,
    )
    if stage:
        details["stage_trace"] = stage.report(HUGINN_DEPTH)
    if qkv_reference is not None:
        i = args.stage_index
        expected = qkv_reference["requests"][0]["trace"][i]
        actual = by_request[requests[0].request_id][i]
        details["qkv_replay"] = stage.replay(
            path, qkv_reference["details"]["stage_trace"], expected["prefix_sha256"] == actual["prefix_sha256"],
        )
    return output, list(by_request.values()), details


def hf_probe(args, path, prompt, seed, context):
    import torch

    from bench.worker import ReferenceRuntime

    from .sglang_huginn import TargetLogitAudit

    reference = ReferenceRuntime(dict(model=MODEL, dtype="bfloat16", seed=seed,
                                      max_context_tokens=context, total_depth=HUGINN_DEPTH), path)
    audit = TargetLogitAudit()
    audit.begin()
    prefix = list(prompt)
    request_id = f"{args.sample}/0"

    def on_logits(logits):
        audit.record_prefixes((request_id,), (prefix,), logits)
        prefix.append(audit.events[-1]["argmax"])

    stage = StageTrace(args.stage_index) if args.stage_index is not None else None
    with torch.inference_mode(), stage.install(reference.model) if stage else nullcontext():
        result = reference.generate(prompt, budget=args.tokens, on_logits=on_logits)
    return result["token_ids"], [audit.events], {"stage_trace": stage.report(HUGINN_DEPTH)} if stage else {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--sample", required=True, help="Frozen historic ID, e.g. gsm8k:0")
    parser.add_argument("--backend", choices=("hf", "sglang"), required=True)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--tokens", type=int, required=True)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--huginn-backend-root", type=Path)
    parser.add_argument("--compare-hf", type=Path, help="Compare the shared trace with an existing HF probe")
    parser.add_argument("--stage-index", type=int, help="Capture operator fingerprints for replica 0 at this output index")
    parser.add_argument("--qkv-replay", action="store_true",
                        help="Diagnostic: match the HF norm cast, then replay the first prelude QKV projection")
    parser.add_argument("--output", type=project_path, required=True)
    args = parser.parse_args()
    if args.backend == "hf" and (args.batch != 1 or args.deterministic or args.huginn_backend_root
                                 or args.compare_hf):
        parser.error("HF replays the archived B=1 reference; shared-only flags are not supported")
    if args.output.exists():
        parser.error("Choose a new output path")
    config = read_json(CONFIG)
    if args.batch not in config["batch_sizes"] or not 2 <= args.tokens <= config["tokens"]:
        parser.error("Use a matrix batch size and between 2 and 128 output tokens")
    if args.stage_index is not None and not 0 <= args.stage_index < args.tokens:
        parser.error("--stage-index is a zero-based index within the output budget")
    if args.qkv_replay and (args.backend != "sglang" or args.batch != 1 or not args.deterministic
                            or not args.compare_hf or not args.stage_index):
        parser.error("--qkv-replay requires deterministic SGLang B=1, --compare-hf and a decode --stage-index")
    path = args.assets / "models" / MODELS[MODEL]
    manifest = read_json(path / "benchmark_manifest.json")
    if not manifest["weights_verified"]:
        raise ValueError("Huginn needs a verified checkpoint")
    records, (context, seed) = historical_records(config, args.assets, MODEL, manifest["manifest_sha256"])
    if args.sample not in records:
        parser.error(f"Unknown historical sample: {args.sample}")
    prompt, historical = records[args.sample]
    historical = historical[:args.tokens]
    setup = dict(
        model=MODEL, sample=args.sample, tokens=args.tokens, context=context, seed=seed, depth=HUGINN_DEPTH,
        initial_state=HUGINN_INITIAL_STATE, input_sha256=digest(prompt), historical_sha256=digest(historical),
        model_manifest_sha256=manifest["manifest_sha256"], matrix_sha256=sha256_file(CONFIG),
    )
    if args.stage_index is not None:
        setup["stage_index"] = args.stage_index
    hf_trace = None
    hf_sha = None
    if args.compare_hf:
        hf = read_json(args.compare_hf)
        if (hf["schema"], hf["backend"], hf["batch"], hf["setup"]) != (SCHEMA, "hf", 1, setup):
            raise ValueError("HF probe protocol or provenance differs from the shared probe")
        [hf_request] = hf["requests"]
        hf_trace = hf_request["trace"]
        if tuple(hf_request["output"]) != historical:
            raise ValueError("HF probe did not reproduce archived reference tokens")
        validate_trace(hf_trace, prompt, historical)
        hf_sha = sha256_file(args.compare_hf)

    import torch

    if torch.cuda.device_count() != 1:
        raise ValueError("Pin one physical GPU for the Huginn AR probe")
    device = torch.cuda.get_device_properties(0)
    if args.compare_hf and hf["gpu_uuid"] != str(device.uuid):
        raise ValueError("Replay HF and shared AR on the same physical GPU")
    probe = hf_probe if args.backend == "hf" else shared_probe
    options = {"qkv_reference": hf} if args.qkv_replay else {}
    output, traces, details = probe(args, path, prompt, seed, context, **options)
    if len(output) != args.batch:
        raise ValueError("AR probe did not produce a trace for every request")
    requests = []
    for tokens, trace in zip(output, traces, strict=True):
        if len(tokens) != args.tokens:
            raise ValueError("AR probe did not generate the fixed output budget")
        validate_trace(trace, prompt, tokens)
        requests.append(dict(output=tokens, trace=trace, first_historical_difference=token_difference(tokens, historical),
                             first_same_prefix_divergence=compare_traces(hf_trace, trace) if hf_trace is not None else None))
    if args.stage_index is not None and hf_trace is not None:
        i = args.stage_index
        details["stage_comparison"] = compare_stage_traces(
            hf["details"]["stage_trace"], details["stage_trace"],
            hf_trace[i]["prefix_sha256"], traces[0][i]["prefix_sha256"],
        )
    write_json(args.output, dict(
        schema=SCHEMA, diagnostic_only=True, setup=setup, backend=args.backend, batch=args.batch, details=details,
        host=socket.gethostname(), gpu_uuid=str(device.uuid), gpu=device.name, torch_version=version("torch"),
        transformers_version=version("transformers"), git_commit=git_revision(ROOT), requests=requests,
        compared_hf_sha256=hf_sha,
    ))


if __name__ == "__main__":
    main()
