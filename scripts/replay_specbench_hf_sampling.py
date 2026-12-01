"""Replay verified same-prefix SpecBench sampling disagreements in independent HF."""
import argparse
from importlib.metadata import version
from pathlib import Path
import sys
from types import SimpleNamespace

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.common import MODELS, decode_json_bytes, digest, project_path, write_json
from bench.recurrent.matrix import sha256_file
from bench.recurrent.sampling import select_tokens
from scripts import specbench_tokenizer
from scripts.audit_specbench_drift import audit_first_ar, audit_pair
from scripts.run_specbench_hf import add_input_arguments, load_inputs, resolve_input_profile, sample_one, verify_reference
from scripts.run_specbench_shared import DRIFT_KIND, FIRST_AR_KIND


def pinned_artifact(path, checksum):
    from hashlib import sha256

    payload = path.read_bytes()
    if sha256(payload).hexdigest() != checksum:
        raise ValueError(f"Artifact digest differs: {path}")
    return decode_json_bytes(path, payload)


def replay_cases(shared, reference, reference_sha, turns, requests, repeat):
    setup = reference["setup"]
    raw = shared.get("kind") == DRIFT_KIND
    unpaired = shared.get("kind") == FIRST_AR_KIND
    if raw:
        expected_status = ("collected", "running", "method_disagreement", "insufficient_batch")
    elif unpaired:
        expected_status = ("unpaired",)
    else:
        expected_status = ("mismatch",)
    if (shared.get("schema_version") != 1 or shared.get("status") not in expected_status
            or shared["independent_reference_sha256"] != reference_sha
            or any(shared["setup"].get(k) != v for k, v in setup.items())
            or type(shared["setup"]["batch"]) is not int or not 1 <= shared["setup"]["batch"] <= len(requests)):
        raise ValueError("Shared and independent reports must use the same frozen replay")
    if shared["kind"] == "specbench_shared_ar_preflight":
        if repeat != 0 or not shared["full_concurrency_observed"]:
            raise ValueError("Expected one fully batched shared AR preflight")
        differences = shared["hf_differences"]
        captured = shared["first_sample_disagreements"]
    elif unpaired:
        if type(repeat) is not int or repeat != 0:
            raise ValueError("A standalone AR transcript has only the first AR execution")
        inspected = audit_first_ar(shared, setup, turns, requests, reference["turns"], reference_sha)
        if not inspected["full_concurrency_observed"]:
            raise ValueError("Expected a fully batched standalone shared AR transcript")
        differences = {row["request_id"]: dict(input_differs=False, first_token_difference=row)
                       for row in inspected["witnesses"]}
        captured = None
    elif shared["kind"] == "specbench_shared_continuous_pair" or raw:
        if not 0 <= repeat < len(shared["pairs"]):
            raise ValueError("Missing requested pair")
        pair = shared["pairs"][repeat]
        if raw:
            if shared.get("diagnostic_only") is not True or "output_token_ids" not in pair:
                raise ValueError("Raw SpecBench replay requires the sealed output transcripts")
            inspected = audit_pair(pair, repeat, turns, requests, reference["turns"], shared["setup"]["batch"],
                                   history_mode=shared["setup"]["history"])
            if not inspected["complete_corpus"]:
                raise ValueError("Raw SpecBench replay requires the full corpus")
        if not pair["full_concurrency_observed"] or pair["independent_hf_match"] is not False:
            raise ValueError("Expected a fully batched pair with a verified HF disagreement")
        differences = pair["hf_differences"]["ar"]
        if raw:
            # A missing token is a terminal difference, not a sampler witness.
            witnessed = {row["request_id"] for row in inspected["witnesses"] if row["comparison"] == "shared_ar_vs_hf"}
            differences = {rid: row for rid, row in differences.items() if rid in witnessed}
        captured = None
    else:
        raise ValueError("Unsupported shared report kind")

    by_id = {}
    for first in requests:
        request = first
        while request is not None:
            rid = request.request_id
            by_id[rid] = request
            request = turns.followup(request, SimpleNamespace(tokens=reference["turns"][rid]["token_ids"]))
    if differences.keys() - by_id.keys():
        raise ValueError("Shared report contains an unverified turn")

    cases = []
    for rid, row in differences.items():
        diff = row["first_token_difference"]
        if row["input_differs"] or diff is None:
            continue
        request = by_id[rid]
        expected = reference["turns"][rid]["token_ids"]
        index, actual = diff["index"], diff["actual"]
        if (type(index) is not int or not 0 <= index < len(expected)
                or type(actual) is not int or actual < 0 or actual == expected[index]
                or diff["expected"] != expected[index] or request.sampling is None):
            raise ValueError(f"Invalid same-prefix discrepancy: {rid}")
        prefix_sha = digest((*request.prompt, *expected[:index]))
        sample = captured[rid] if captured is not None else None
        if sample is not None:
            draw = request.sampling.draw(index)
            if (sample["index"], sample["prefix_sha256"], sample["hf_token"], sample["sample"]["token"],
                    sample["sample"]["temperature"], sample["sample"]["uniform"]) != (
                index, prefix_sha, expected[index], actual, draw.temperature, draw.uniform,
            ):
                raise ValueError(f"Shared sampling evidence differs from the verified prefix or draw: {rid}")
        cases.append((request, tuple(expected[:index + 1]), actual, prefix_sha, sample))
    if not cases or (captured is not None and captured.keys() != {c[0].request_id for c in cases}):
        raise ValueError("No verified same-prefix sampling disagreements")
    return cases


def select_case_ids(cases, ids):
    if ids is None:
        return cases
    by_id = {case[0].request_id: case for case in cases}
    if len(set(ids)) != len(ids) or not set(ids) <= by_id.keys():
        raise ValueError("Select unique request IDs with verified same-prefix disagreements")
    return [by_id[rid] for rid in ids]


def replay_turn(runtime, case, batch):
    request, expected, shared_token, prefix_sha, shared_evidence = case
    evidence = None

    def choose(logits, pos):
        nonlocal evidence
        draw = request.sampling.draw(pos)
        token = sample_one(logits, draw)
        if int(token) != expected[pos]:
            raise ValueError(f"HF reference did not replay for {request.request_id} at output {pos}")
        if pos == len(expected) - 1:
            scores = logits[0].float()
            observed = int(token)
            if shared_token >= len(scores):
                raise ValueError("Shared token is outside the HF vocabulary")
            sampler_rows = {}
            for width in sorted({1, batch}):
                intervals = {}
                select_tokens(logits.repeat((width, 1)), [draw] * width, intervals=intervals)
                selections = {sample["token"] for sample in intervals.values()}
                if len(selections) != 1:
                    raise ValueError("The shared sampler gave different tokens on identical replayed logits")
                sampler_rows[str(width)] = intervals[0]
            # Replay the independent scalar CDF order from sample_one on the same unmodified logits.
            cdf = ((scores - scores.max()) / draw.temperature).exp().cumsum(0)
            total = cdf[-1]
            import torch

            cut = torch.minimum(total * draw.uniform, torch.nextafter(total, torch.zeros_like(total))).item()
            bounds = {}
            for label, tid in (("hf_token", observed), ("shared_token", shared_token)):
                bounds[label] = dict(token=tid, logit=scores[tid].item(),
                                     lower_mass=cdf[tid - 1].item() if tid else 0.0, upper_mass=cdf[tid].item())
            if not bounds["hf_token"]["lower_mass"] <= cut < bounds["hf_token"]["upper_mass"]:
                raise ValueError("HF sample does not own its inverse-CDF interval")
            evidence = dict(index=pos, prefix_sha256=prefix_sha, temperature=draw.temperature, uniform=draw.uniform,
                            hf_target_mass=cut, hf_total_mass=total.item(), hf_logits_intervals=bounds,
                            shared_sampler_on_replicated_hf_logits=sampler_rows, original_shared=shared_evidence)
        return token

    actual, = runtime.generate(request.prompt, budget=len(expected), choose_token=choose,
                               eos_ids=request.eos_ids)["token_ids"]
    if tuple(actual) != expected or evidence is None:
        raise ValueError(f"HF replay did not reach the archived disagreement for {request.request_id}")
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_input_arguments(parser)
    parser.add_argument("--tokenizer-python", type=Path, required=True)
    parser.add_argument("--hf-reference", type=Path, required=True)
    parser.add_argument("--hf-reference-sha256", required=True)
    parser.add_argument("--shared-report", type=Path, required=True)
    parser.add_argument("--shared-report-sha256", required=True)
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--request-id", nargs="+", help="Only replay these verified same-prefix disagreements")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan-only", action="store_true", help="Validate the replay inputs without CUDA")
    mode.add_argument("--output", type=project_path)
    args = parser.parse_args()
    resolve_input_profile(args)
    if not args.temperature or args.output is not None and args.output.exists():
        parser.error("Expected sampled replay and a new output path")
    model = args.model_root.resolve() / MODELS[args.model]
    with specbench_tokenizer.tokenizer_process(args.tokenizer_python.absolute(), model) as canonical:
        _, turns, requests, setup = load_inputs(args, tokenizer_session=canonical)
        reference = pinned_artifact(args.hf_reference, args.hf_reference_sha256)
        verify_reference(reference, setup, turns, requests)
        shared = pinned_artifact(args.shared_report, args.shared_report_sha256)
        cases = select_case_ids(
            replay_cases(shared, reference, args.hf_reference_sha256, turns, requests, args.repeat), args.request_id,
        )
    execution = reference["execution"]
    from bench import worker

    if (execution["runtime"] != {pkg: version(pkg) for pkg in ("torch", "transformers", "tokenizers")}
            or execution.get("model_loader_sha256") != sha256_file(Path(worker.__file__))
            or execution.get("tokenizer_driver_sha256") != sha256_file(Path(specbench_tokenizer.__file__))):
        raise ValueError("Use the archived HF model loader, tokenizer driver and package versions")
    for request, expected, other, sha, _ in cases:
        print(f"{request.request_id}: index={len(expected)-1} HF={expected[-1]} shared={other} prefix={sha}",
              flush=True)
    if args.plan_only:
        return

    import torch

    if torch.cuda.device_count() != 1 or str(torch.cuda.get_device_properties(0).uuid) != execution["gpu_uuid"]:
        raise ValueError("Pin the original independent HF reference GPU")
    with torch.inference_mode():
        runtime = worker.ReferenceRuntime(
            dict(model=args.model, dtype=args.dtype, max_context_tokens=args.context, seed=args.seed,
                 total_depth=setup["target_depth"], max_new_tokens=args.max_new_tokens), model,
        )
        traces = {case[0].request_id: replay_turn(runtime, case, shared["setup"]["batch"]) for case in cases}
    write_json(args.output, dict(
        schema_version=1, kind="specbench_hf_sampling_replay", status="ok", diagnostic_only=True,
        setup=setup, hf_execution=execution, hf_reference_sha256=args.hf_reference_sha256,
        shared_report_sha256=args.shared_report_sha256, shared_repeat=args.repeat,
        driver_sha256=sha256_file(Path(__file__)), traces=traces,
    ))


if __name__ == "__main__":
    main()
