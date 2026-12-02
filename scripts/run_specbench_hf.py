"""Make a position-coupled SpecBench reference with independent checkpoint HF AR."""
import argparse
from contextlib import nullcontext
from importlib.metadata import version
from pathlib import Path
import sys
from types import SimpleNamespace

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.common import MODELS, ROOT, digest, git_revision, read_json, write_json, project_path
from bench.recurrent.cell_checkpoint import CellCheckpoint
from bench.recurrent.matrix import HUGINN_DEPTH, OURO_DEPTH, sha256_file
from bench.recurrent.sampling import SAMPLING_PROTOCOL
from scripts import specbench_tokenizer
from scripts.freeze_specbench_inputs import SpecBenchTurns, load_questions


KIND = "specbench_independent_hf_ar"
FULL_COUNTS = (480, 560)
PAPER_THROUGHPUT = "loopfill-paper-throughput"
PAPER_TOKENS = 1024
PAPER_CONTEXT = 4096


def load_inputs(args, *, tokenizer_session=None, sampling_protocol=SAMPLING_PROTOCOL):
    if sha256_file(args.cohort) != args.cohort_sha256:
        raise ValueError("Frozen cohort file digest differs")
    model = args.model_root.resolve() / MODELS[args.model]
    manifest = read_json(model / "benchmark_manifest.json")
    if not manifest["weights_verified"]:
        raise ValueError("Expected a verified checkpoint")
    panel = read_json(args.cohort)
    tokenizer, tokenizer_identity = (
        specbench_tokenizer.load_tokenizer(model) if tokenizer_session is None else tokenizer_session
    )
    eos_id = tokenizer.eos_token_id
    if (tokenizer_identity != panel["tokenizer_runtime"] or type(eos_id) is not int
            or eos_id != panel["models"][args.model]["eos_token_id"]):
        raise ValueError("Use the same tokenizer runtime as the frozen panel and a known EOS ID")
    turns = SpecBenchTurns(
        load_questions(args.source), panel, args.model, manifest["manifest_sha256"], tokenizer,
        max_new_tokens=args.max_new_tokens, context=args.context, eos_ids=(eos_id,),
        temperature=args.temperature, seed=args.seed, sampling_protocol=sampling_protocol,
    )
    requests = turns.requests[:args.limit]
    setup = dict(
        profile=args.profile, model=args.model, model_manifest_sha256=manifest["manifest_sha256"], dtype=args.dtype,
        context=args.context, max_new_tokens=args.max_new_tokens, eos_id=eos_id,
        target_depth=HUGINN_DEPTH if args.model == "huginn-3.5b" else OURO_DEPTH,
        temperature=args.temperature, seed=args.seed, conversations=len(requests),
        cohort_sha256=args.cohort_sha256, source_sha256=panel["source"]["sha256"],
        tokenizer_runtime=tokenizer_identity, sampling_protocol=sampling_protocol if args.temperature else "greedy",
    )
    return model, turns, requests, setup


def sample_one(logits, draw):
    """Same FP32 inverse CDF contract, independent of the shared serving sampler."""
    import torch

    scores = logits[0].float()
    cdf = ((scores - scores.max()) / draw.temperature).exp().cumsum(0)
    total = cdf[-1]
    cut = torch.minimum(total * draw.uniform, torch.nextafter(total, torch.zeros_like(total)))
    return torch.count_nonzero(cdf <= cut).reshape(1)


def stop_reason(request, output):
    if (not output or len(output) > request.max_new_tokens
            or any(type(token) is not int or token < 0 for token in output)
            or not set(output[:-1]).isdisjoint(request.eos_ids)):
        raise ValueError(f"Invalid HF token sequence: {request.request_id}")
    if output[-1] in request.eos_ids:
        return "eos"
    if len(output) == request.max_new_tokens:
        return "length"
    raise ValueError(f"HF output ended before EOS or budget: {request.request_id}")


def collect_conversation(runtime, turns, request):
    rows = {}
    while request is not None:
        if request.request_id in rows:
            raise ValueError(f"Repeated HF turn: {request.request_id}")
        sampling = request.sampling
        choose = None if sampling is None else lambda logits, pos: sample_one(logits, sampling.draw(pos))
        output = tuple(runtime.generate(request.prompt, budget=request.max_new_tokens,
                                        choose_token=choose, eos_ids=request.eos_ids)["token_ids"][0])
        rows[request.request_id] = dict(
            prompt_sha256=digest(request.prompt), token_ids=output, output_sha256=digest(output),
            stop=stop_reason(request, output),
        )
        request = turns.followup(request, SimpleNamespace(tokens=output))
    return rows


def verify_turns(rows, turns, requests):
    observed = set()
    for first in requests:
        request = first
        while request is not None:
            rid = request.request_id
            if rid in observed or rid not in rows:
                raise ValueError(f"Unexpected HF reference coverage: {rid}")
            row = rows[rid]
            output = row["token_ids"]
            if (row["prompt_sha256"] != digest(request.prompt) or row["output_sha256"] != digest(output)
                    or row["stop"] != stop_reason(request, output)):
                raise ValueError(f"HF reference turn evidence differs: {rid}")
            observed.add(rid)
            request = turns.followup(request, SimpleNamespace(tokens=output))
    if observed != rows.keys():
        raise ValueError("Unexpected extra HF turns")
    return rows


def verify_reference(report, setup, turns, requests):
    if (report.get("schema_version"), report.get("kind"), report.get("status")) != (1, KIND, "ok"):
        raise ValueError("Expected a completed standalone HF reference")
    if (report["execution"]["batch"], report["execution"]["attention"]) != (1, "hf_checkpoint_eager"):
        raise ValueError("Unexpected HF execution protocol")
    if report["setup"] != setup:
        raise ValueError("HF reference setup differs from the paired replay")
    rows = report["turns"]
    if digest(rows) != report["turns_sha256"]:
        raise ValueError("HF reference turn digest differs")
    return verify_turns(rows, turns, requests)


def checkpoint_reference(path, header, turns, requests, make_runtime, *, resume):
    cases = [(first.request_id,) for first in requests]
    if not cases or len(cases) != len(set(cases)):
        raise ValueError("Expected unique ordered SpecBench conversations")
    rows = {}
    with CellCheckpoint(path, header, cases, timing=False, resume=resume).open() as checkpoint:
        start = checkpoint.completed_cases
        for first, case in zip(requests[:start], checkpoint.rows, strict=True):
            recorded = verify_turns(case["turns"], turns, (first,))
            if not rows.keys().isdisjoint(recorded):
                raise ValueError("SpecBench checkpoint contains duplicate turns")
            rows.update(recorded)
        if start < len(requests):
            runtime = make_runtime()
            for first in requests[start:]:
                generated = collect_conversation(runtime, turns, first)
                if not rows.keys().isdisjoint(generated):
                    raise ValueError("SpecBench conversations contain duplicate turns")
                checkpoint.append([dict(samples=[first.request_id], turns=generated)])
                rows.update(generated)
                count = checkpoint.completed_cases
                if count % 8 == 0 or count == len(requests):
                    print(f"HF conversations {count}/{len(requests)}", flush=True)
        if len(requests) == FULL_COUNTS[0] and len(rows) != FULL_COUNTS[1]:
            raise ValueError("Full SpecBench reference must contain all 560 turns")
        report = dict(header, status="ok", turns=rows, turns_sha256=digest(rows))
        verify_reference(report, header["setup"], turns, requests)
        # Publish the existing standalone reference format under the checkpoint lock.
        write_json(path, report)
    return report


def add_input_arguments(parser):
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--cohort-sha256", required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--profile", choices=("engineering", PAPER_THROUGHPUT), default="engineering")
    parser.add_argument("--temperature", type=float, choices=(0, 1), default=1)
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--context", type=int)
    parser.add_argument("--seed", type=int, default=20261125)
    parser.add_argument("--dtype", choices=("bfloat16", "float16"), default="bfloat16")
    parser.add_argument("--limit", type=int, help="Only run this many conversations")


def resolve_input_profile(args):
    paper = args.profile == PAPER_THROUGHPUT
    if args.max_new_tokens is None:
        args.max_new_tokens = PAPER_TOKENS if paper else 128
    if args.context is None:
        args.context = PAPER_CONTEXT if paper else 2048
    if paper and (args.max_new_tokens != PAPER_TOKENS or args.context < PAPER_CONTEXT
                  or args.temperature != 1 or args.dtype != "bfloat16"):
        raise ValueError("LoopFill paper throughput needs BF16, temperature 1, 1024 output tokens and context >=4096")
    if not 0 < args.max_new_tokens < args.context:
        raise ValueError("Invalid SpecBench output or context token budget")


def run_reference(args, tokenizer_session):
    import torch
    from bench import worker

    if torch.cuda.device_count() != 1:
        raise ValueError("Pin exactly one physical GPU")
    model, turns, requests, setup = load_inputs(args, tokenizer_session=tokenizer_session)
    def make_runtime():
        return worker.ReferenceRuntime(
            dict(model=args.model, dtype=args.dtype, max_context_tokens=args.context, seed=args.seed,
                 total_depth=setup["target_depth"], max_new_tokens=args.max_new_tokens), model,
        )

    device = torch.cuda.get_device_properties(0)
    header = dict(
        schema_version=1, kind=KIND, setup=setup,
        execution=dict(batch=1, attention="hf_checkpoint_eager", gpu=device.name, gpu_uuid=str(device.uuid),
                       git_commit=git_revision(ROOT), driver_sha256=sha256_file(Path(__file__)),
                       model_loader_sha256=sha256_file(Path(worker.__file__)),
                       tokenizer_transport="subprocess" if tokenizer_session is not None else "in_process",
                       tokenizer_driver_sha256=sha256_file(Path(specbench_tokenizer.__file__)),
                       runtime={pkg: version(pkg) for pkg in ("torch", "transformers", "tokenizers")}),
    )
    with torch.inference_mode():
        report = checkpoint_reference(args.output, header, turns, requests, make_runtime, resume=args.resume)
    print(f"HF reference: {len(report['turns'])} turns, sha256={sha256_file(args.output)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_input_arguments(parser)
    parser.add_argument("--output", type=project_path, required=True)
    parser.add_argument("--resume", action="store_true", help="Resume with the original options and GPU")
    parser.add_argument("--tokenizer-python", type=Path,
                        help="Run canonical chat tokenization with this frozen Python environment")
    args = parser.parse_args()
    try:
        resolve_input_profile(args)
    except ValueError as error:
        parser.error(str(error))
    if (args.resume != args.output.is_file() or args.limit is not None and not 1 <= args.limit < FULL_COUNTS[0]
            or args.model == "huginn-3.5b" and args.dtype != "bfloat16"):
        parser.error("Invalid reference options; use a new output or --resume on its checkpoint")

    model = args.model_root.resolve() / MODELS[args.model]
    session = (specbench_tokenizer.tokenizer_process(args.tokenizer_python.absolute(), model)
               if args.tokenizer_python else nullcontext())
    with session as canonical:
        run_reference(args, canonical)


if __name__ == "__main__":
    main()
