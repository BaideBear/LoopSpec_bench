"""Select a device's PackLoop width cutoff on held-out, fixed-batch Ouro prompts."""
import argparse
from hashlib import sha256
from itertools import product
import json
from math import isfinite
from pathlib import Path
from statistics import median
import sys

from bench.common import MODELS, ROOT, UPSTREAM, digest, git_revision, project_path, read_json, write_json

from .matrix import CONFIG, DATASET_FILES, OURO_DEPTH, matrix_sha_matches, sha256_file
from .packloop_calibration import _axis, layout_costs


SCHEMA = "packloop-shared-a800-width-v1"
GSM8K_SCHEMA = "packloop-gsm8k-bf16-width-v1"
GSM8K_CONTEXTS = (256, 1024, 4096)
CALIBRATION_MODEL = "ouro-1.4b"
WIDTHS = (3, 8)
BUDGET = 32
CONTEXTS = (256, 1024)
HARDWARE_FIELDS = ("gpu_uuid", "capability", "cuda", "torch", "triton", "sglang",
                   "backend_sha256", "attention_backend", "page_size", "loopspec_commit")
ATTENTION_PROFILE_FIELDS = ("unified_decode_sha256", "native_packloop_sha256")


class WidthSweepMismatch(ValueError):
    def __init__(self, failure, matched_measurements):
        phase = "warmup" if failure["repeat"] is None else f"repeat {failure['repeat']}"
        super().__init__(f"Width {failure['width']} {phase} differs from shared AR "
                         f"at B={failure['batch']}, context={failure['context']}")
        self.failure = failure
        self.matched_measurements = matched_measurements


def select_cutoff(batches, contexts, repeats, rows):
    batches, contexts = _axis(batches, "Batches"), _axis(contexts, "Contexts")
    if batches[0] != 1 or type(repeats) is not int or repeats < 3:
        raise ValueError("Width sweep requires batch 1 and at least three repeats")
    grid = {}
    for row in rows:
        key = row["batch"], row["context"], row["repeat"]
        if key in grid or row["shared_ar_match"] is not True or row["max_forward_requests"] != row["batch"]:
            raise ValueError("Width sweep has duplicate, token-divergent or split samples")
        if any(not isfinite(row[f"width_{width}_seconds"]) or row[f"width_{width}_seconds"] <= 0
               for width in WIDTHS):
            raise ValueError("Width sweep times must be positive and finite")
        grid[key] = row
    if grid.keys() != set(product(batches, contexts, range(repeats))):
        raise ValueError("Width sweep is missing a batch, context or repeat")
    wins = {batch: all(
        median(grid[batch, context, i]["width_3_seconds"] / grid[batch, context, i]["width_8_seconds"]
               for i in range(repeats)) < 1.0
        for context in contexts
    ) for batch in batches}
    return next((batch for i, batch in enumerate(batches) if all(wins[b] for b in batches[i:])),
                batches[-1] + 1)


def heldout_prompts(assets, config, encode, count, *, contexts=CONTEXTS):
    path = assets / DATASET_FILES["math500"]
    canonical = assets / config["canonical"]["path"]
    if sha256_file(canonical) != config["canonical"]["sha256"]:
        raise ValueError("Canonical matrix file differs")
    source = sha256_file(path)
    if source != read_json(canonical)["sources"]["math500"]["file_sha256"]:
        raise ValueError("MATH-500 source differs from the frozen matrix")
    problems = [json.loads(line)["problem"].strip() for line in path.read_text().splitlines() if line.strip()]
    start = config["independent_samples_per_dataset"]
    evaluation = set(problems[:start])
    padding, candidates = problems[start:start + 16], problems[start + 16:]
    if len(padding) != 16 or evaluation.intersection(padding):
        raise ValueError("Development context filler overlaps the matrix")
    filler = tuple(encode("\n\n".join(padding) + "\n\n", False))
    seen, suffixes = set(), []
    for index, q in enumerate(candidates, start + 16):
        if q in evaluation or q in padding:
            continue
        ids = tuple(encode(f"Solve the following math problem step by step.\n\nQuestion: {q}\nAnswer:", False))
        if 0 < len(ids) < min(contexts) and ids not in seen:
            suffixes.append((f"math500-dev:{index}", ids))
            seen.add(ids)
        if len(suffixes) == count:
            break
    if not filler or len(suffixes) != count:
        raise ValueError("Not enough disjoint development prompts fit the requested context lengths")
    return start, source, {
        context: [(key, (filler * (context // len(filler) + 1))[-(context - len(q)):] + q) for key, q in suffixes]
        for context in contexts
    }


def verify_width_artifact(artifact, identity, required_batch, config):
    if (artifact.get("schema"), artifact.get("status"), artifact.get("model"),
            tuple(artifact.get("contexts", ())), artifact.get("tokens")) != (
                SCHEMA, "ok", CALIBRATION_MODEL, CONTEXTS, BUDGET,
            ) or not matrix_sha_matches(artifact.get("matrix_sha256"), CALIBRATION_MODEL, 1):
        raise ValueError("Expected a complete held-out PackLoop width sweep for this matrix")
    if (any(identity[field] != artifact["identity"][field] for field in HARDWARE_FIELDS)
            or any(identity.get(field) != artifact["identity"].get(field) for field in ATTENTION_PROFILE_FIELDS)):
        raise ValueError("PackLoop width sweep was measured on a different GPU or engine")
    batches = artifact["batches"]
    if (not batches or batches != [batch for batch in config["batch_sizes"] if batch <= batches[-1]]
            or required_batch > batches[-1] or artifact["heldout_start"] != config["independent_samples_per_dataset"]):
        raise ValueError("PackLoop width sweep does not cover this batch or held-out panel")
    selected = select_cutoff(batches, CONTEXTS, artifact["repeats"], artifact["measurements"])
    if (artifact["narrow_at"], artifact["crossover_observed"]) != (selected, selected <= batches[-1]):
        raise ValueError("PackLoop width cutoff does not match the held-out measurements")
    return selected


def verify_gsm8k_width(artifact, identity, required_batch, context, config, *, calibration_sha):
    if (context not in GSM8K_CONTEXTS or identity.get("dtype") != "torch.bfloat16"
            or identity.get("model") not in ("ouro-1.4b", "ouro-2.6b")
            or identity.get("deterministic") is not True or not identity.get("native_packloop_sha256")
            or (artifact.get("schema"), artifact.get("status"), artifact.get("model"),
                tuple(artifact.get("contexts", ())), artifact.get("tokens"), artifact.get("matrix_sha256"),
                artifact.get("calibration_sha256"), artifact.get("identity"), artifact.get("heldout_start")) != (
                    GSM8K_SCHEMA, "ok", identity["model"], (context,), BUDGET, sha256_file(CONFIG),
                    calibration_sha, identity, config["independent_samples_per_dataset"],
                )):
        raise ValueError("Expected a matching held-out BF16 width sweep for the exact context and engine")
    batches = artifact["batches"]
    if (not batches or batches != [b for b in config["batch_sizes"] if b <= batches[-1]]
            or required_batch not in batches):
        raise ValueError("BF16 width sweep does not cover this concurrency")
    selected = select_cutoff(batches, (context,), artifact["repeats"], artifact["measurements"])
    if (artifact["narrow_at"], artifact["crossover_observed"]) != (selected, selected <= batches[-1]):
        raise ValueError("BF16 width cutoff does not match the held-out measurements")
    return selected


def run_sweep(runtime, prompts, batches, costs, repeats, synchronize, run_arm, *, contexts=CONTEXTS):
    from .runtime import Request

    rows = []
    for batch, context in product(batches, contexts):
        requests = [Request(key, ids, BUDGET) for key, ids in prompts[context][:batch]]
        if len(requests) != batch or any(len(r.prompt) != context for r in requests):
            raise ValueError(f"Development panel cannot form batch {batch} at context {context}")

        def run(arm, width=None):
            options = None if width is None else dict(costs=costs, narrow_at=1 if width == 3 else batch + 1)
            synchronize()
            result, _ = run_arm(runtime, requests, arm, 1, packloop=options, trace_admissions=False)
            synchronize()
            if result.max_forward_requests != batch:
                raise ValueError("Width sweep requires a full fixed-batch forward")
            tokens = [result.requests[r.request_id].tokens for r in requests]
            if any(len(seq) != BUDGET for seq in tokens):
                raise ValueError("Width sweep used a different output budget")
            return result.elapsed_seconds, tokens

        _, target = run("ar")

        def check(width, repeat=None):
            elapsed, tokens = run("packloop_adaptive_packed", width)
            if tokens != target:
                mismatches = []
                for request, actual, expected in zip(requests, tokens, target, strict=True):
                    if actual == expected:
                        continue
                    index = next(i for i, (a, b) in enumerate(zip(actual, expected, strict=True)) if a != b)
                    mismatches.append(dict(request_id=request.request_id, input_sha256=digest(request.prompt),
                                           index=index, shared_ar=expected[index], packloop=actual[index]))
                raise WidthSweepMismatch(
                    dict(batch=batch, context=context, width=width, repeat=repeat,
                         layout="packed", mismatches=mismatches),
                    len(rows),
                )
            return elapsed

        for width in WIDTHS:
            check(width)
        for repeat in range(repeats):
            timings = {}
            for width in WIDTHS[::1 if repeat % 2 == 0 else -1]:
                timings[f"width_{width}_seconds"] = check(width, repeat)
            rows.append(dict(batch=batch, context=context, repeat=repeat, shared_ar_match=True,
                             max_forward_requests=batch, **timings))
        print(f"PackLoop width sweep B={batch} context={context} checked", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True, help="Matching Ouro depth-1 two-layout costs")
    parser.add_argument("--gsm8k-context", type=int, choices=GSM8K_CONTEXTS,
                        help="Run held-out MATH-500 development inputs at this exact BF16 GSM8K evaluation context")
    parser.add_argument("--model", choices=("ouro-1.4b", "ouro-2.6b"), default=CALIBRATION_MODEL)
    parser.add_argument("--max-batch", type=int, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--sglang-memory-fraction", type=float)
    attention = parser.add_mutually_exclusive_group()
    attention.add_argument("--unified-decode-attention", action="store_true",
                           help="Use the calibrated deterministic common reduction for both AR and PackLoop")
    attention.add_argument("--native-packloop-attention", action="store_true",
                           help="Pack with deterministic native DECODE arithmetic and leave AR unchanged")
    parser.add_argument("--output", type=project_path, required=True)
    args = parser.parse_args()
    config = read_json(CONFIG)
    if (args.output.exists() or args.max_batch not in config["batch_sizes"] or args.repeats < 3):
        parser.error("Choose a new output, a matrix batch size, and at least three repeats")
    gsm8k = args.gsm8k_context is not None
    if args.sglang_memory_fraction is not None and (not gsm8k or not 0 < args.sglang_memory_fraction < 1):
        parser.error("--sglang-memory-fraction requires BF16 GSM8K mode and a fraction in (0, 1)")
    if gsm8k and not args.native_packloop_attention:
        parser.error("BF16 GSM8K width tuning needs the deterministic native PackLoop adapter")
    if not gsm8k and args.model != CALIBRATION_MODEL:
        parser.error("The historical matrix width sweep uses only its pinned Ouro-1.4B calibration model")
    contexts = (args.gsm8k_context,) if gsm8k else CONTEXTS
    batches = [batch for batch in config["batch_sizes"] if batch <= args.max_batch]
    artifact_bytes = args.calibration.read_bytes()
    artifact = json.loads(artifact_bytes)
    model_path = args.assets / "models" / MODELS[args.model]
    manifest = read_json(model_path / "benchmark_manifest.json")
    if not manifest["weights_verified"]:
        raise ValueError("Width sweep requires a verified model manifest")

    import torch
    from transformers import AutoTokenizer

    from .benchmark import run_arm
    from .packloop_calibrate import engine_identity
    from .runtime import Runtime
    from .sglang_ouro import SGLangOuroExecutor, load_recurrent_runner, load_sglang_ouro

    if torch.cuda.device_count() != 1:
        raise ValueError("Pin one physical GPU for width sweep")
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=True)
    start, dataset_hash, prompts = heldout_prompts(
        args.assets, config, lambda text, special: tokenizer.encode(text, add_special_tokens=special), args.max_batch,
        contexts=contexts,
    )
    rows = args.max_batch * OURO_DEPTH * max(WIDTHS)
    capacity = args.max_batch * (max(contexts) + BUDGET) + (0 if gsm8k else rows)
    sys.path.insert(0, str(UPSTREAM["loopspec"]))
    try:
        if gsm8k:
            runner, state = load_recurrent_runner(model_path, OURO_DEPTH * capacity, rows, dtype="bfloat16",
                                                  context=max(contexts) + 128, deterministic=True,
                                                  mem_fraction_static=args.sglang_memory_fraction,
                                                  native_packloop=True)
            executor = SGLangOuroExecutor(runner, OURO_DEPTH, capacity, rows, state)
        else:
            executor = load_sglang_ouro(model_path, OURO_DEPTH, capacity, rows,
                                        deterministic=args.unified_decode_attention or args.native_packloop_attention,
                                        unified_decode=args.unified_decode_attention,
                                        native_packloop=args.native_packloop_attention)
    finally:
        sys.path.pop(0)
    identity = engine_identity(executor, args.model, manifest["manifest_sha256"], None)
    costs = layout_costs(artifact, identity=identity, depth=OURO_DEPTH, draft_depth=1, block=8,
                         require_measured_layouts=True)
    costs["packed"].require_coverage(args.max_batch, min(contexts), max(contexts) + BUDGET - 1, WIDTHS)
    report = dict(
        schema=GSM8K_SCHEMA if gsm8k else SCHEMA, model=args.model, identity=identity, batches=batches,
        contexts=contexts,
        tokens=BUDGET, repeats=args.repeats,
        matrix_sha256=sha256_file(CONFIG), calibration_sha256=sha256(artifact_bytes).hexdigest(),
        dataset_sha256=dataset_hash, heldout_start=start, heldout_inputs_sha256=digest(prompts),
        git_commit=git_revision(ROOT),
    )
    try:
        results = run_sweep(Runtime(executor, args.max_batch, rows), prompts, batches, costs, args.repeats,
                            torch.cuda.synchronize, run_arm, contexts=contexts)
    except WidthSweepMismatch as error:
        write_json(args.output, dict(report, status="mismatch", failure=error.failure,
                                     matched_measurements=error.matched_measurements))
        print(f"{error}; wrote diagnostic report to {args.output}", file=sys.stderr)
        return 1
    selected = select_cutoff(batches, contexts, args.repeats, results)
    write_json(args.output, dict(report, status="ok", measurements=results,
                                 narrow_at=selected, crossover_observed=selected <= batches[-1]))


if __name__ == "__main__":
    raise SystemExit(main())
