"""Generate a resumable independent BF16 Hugging Face AR reference for one queue."""
import argparse
from importlib.metadata import version
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.common import MODELS, ROOT, digest, git_revision, project_path, read_json
from bench.recurrent.cell_checkpoint import CellCheckpoint
from bench.recurrent.matrix import CONFIG, DATASET_FILES, OURO_DEPTH, sha256_file
from scripts.freeze_packloop_gsm8k import CONTEXTS, MODEL_KEYS, OUTPUT_TOKENS, SET_SIZE, materialize, verify


KIND = "packloop-gsm8k-hf-ar-v1"


def reference_case(runtime, request):
    actual, = runtime.generate(request.prompt, budget=request.max_new_tokens)["token_ids"]
    if len(actual) != request.max_new_tokens or any(type(token) is not int or token < 0 for token in actual):
        raise ValueError(f"HF did not return the fixed token budget for {request.request_id}")
    return dict(samples=[request.request_id], input_sha256=digest(request.prompt),
                output_ids=actual, output_sha256=digest(actual))


def verify_reference(report, setup, requests, *, allow_diagnostic=False):
    if ((report.get("schema_version"), report.get("kind"), report.get("status")) != (1, KIND, "ok")
            or report["setup"] != setup or report["execution"]["attention"] != "hf_checkpoint_eager"
            or report["execution"]["batch"] != 1 or len(report["cases"]) != len(requests)
            or report["diagnostic_only"] is not (len(requests) != SET_SIZE)
            or (report["diagnostic_only"] and not allow_diagnostic)
            or report["rows_sha256"] != digest(report["cases"])):
        raise ValueError("Expected a complete independent HF reference for the frozen queue")
    outputs = {}
    for row, request in zip(report["cases"], requests, strict=True):
        actual = row["output_ids"]
        if (row["samples"] != [request.request_id] or row["input_sha256"] != digest(request.prompt)
                or row["output_sha256"] != digest(actual) or len(actual) != request.max_new_tokens
                or any(type(token) is not int or token < 0 for token in actual)
                or request.request_id in outputs):
            raise ValueError(f"Independent HF reference differs for {request.request_id}")
        outputs[request.request_id] = tuple(actual)
    return outputs


def load_workload(assets, cohort, cohort_sha, model, context, sample_set):
    if sha256_file(cohort) != cohort_sha:
        raise ValueError("Frozen cohort file hash differs")
    config = read_json(CONFIG)
    canonical = assets / config["canonical"]["path"]
    if sha256_file(canonical) != config["canonical"]["sha256"]:
        raise ValueError("Canonical matrix inputs differ")
    source = dict(path=DATASET_FILES["gsm8k"], canonical_sha256=config["canonical"]["sha256"],
                  sha256=read_json(canonical)["sources"]["gsm8k"]["file_sha256"])
    manifests = {}
    for key in MODEL_KEYS:
        path = assets / "models" / MODELS[key]
        manifest = read_json(path / "benchmark_manifest.json")
        if not manifest["weights_verified"]:
            raise ValueError(f"Unverified checkpoint: {key}")
        manifests[key] = dict(manifest_sha256=manifest["manifest_sha256"],
                              tokenizer_sha256=sha256_file(path / "tokenizer.json"),
                              tokenizer_config_sha256=sha256_file(path / "tokenizer_config.json"))
    panel = read_json(cohort)
    verify(panel, manifests, source=source, first_excluded=config["independent_samples_per_dataset"])
    return manifests[model], materialize(panel, model, context, sample_set)


def reference_setup(model, manifest, context, sample_set, cohort_sha, requests):
    return dict(model=model, model_manifest_sha256=manifest["manifest_sha256"],
                dtype="bfloat16", context=context, output_tokens=OUTPUT_TOKENS, target_depth=OURO_DEPTH,
                sample_set=sample_set, cohort_sha256=cohort_sha, request_count=len(requests),
                input_sha256=digest([(r.request_id, r.prompt) for r in requests]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--cohort-sha256", required=True)
    parser.add_argument("--model", choices=MODEL_KEYS, required=True)
    parser.add_argument("--context", type=int, choices=CONTEXTS, required=True)
    parser.add_argument("--sample-set", type=int, required=True)
    parser.add_argument("--limit", type=int, choices=range(1, SET_SIZE), help="Diagnostic prefix, never a full reference")
    parser.add_argument("--output", type=project_path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.resume != args.output.is_file():
        parser.error("Choose a new output or resume its existing checkpoint")

    import torch
    from bench import worker

    if torch.cuda.device_count() != 1:
        raise ValueError("Pin exactly one physical GPU")
    manifest, requests = load_workload(args.assets, args.cohort, args.cohort_sha256, args.model,
                                       args.context, args.sample_set)
    requests = requests[:args.limit]
    device = torch.cuda.get_device_properties(0)
    setup = reference_setup(args.model, manifest, args.context, args.sample_set, args.cohort_sha256, requests)
    header = dict(schema_version=1, kind=KIND, setup=setup, diagnostic_only=args.limit is not None,
                  execution=dict(batch=1, attention="hf_checkpoint_eager", gpu=device.name, gpu_uuid=str(device.uuid),
                                 git_commit=git_revision(ROOT), driver_sha256=sha256_file(Path(__file__)),
                                 loader_sha256=sha256_file(Path(worker.__file__)),
                                 runtime={pkg: version(pkg) for pkg in ("torch", "transformers")}))
    cases = [(r.request_id,) for r in requests]
    with CellCheckpoint(args.output, header, cases, timing=False, resume=args.resume).open() as checkpoint:
        runtime = worker.ReferenceRuntime(
            dict(model=args.model, dtype="bfloat16", total_depth=OURO_DEPTH, max_new_tokens=OUTPUT_TOKENS,
                 max_context_tokens=args.context + OUTPUT_TOKENS), args.assets / "models" / MODELS[args.model],
        )
        with torch.inference_mode():
            for request in requests[checkpoint.completed_cases:]:
                checkpoint.append([reference_case(runtime, request)])
                print(f"HF {checkpoint.completed_cases}/{len(cases)} {request.request_id}", flush=True)
        rows_sha = digest(checkpoint.rows)
        verify_reference(dict(header, status="ok", cases=checkpoint.rows, rows_sha256=rows_sha),
                         setup, requests, allow_diagnostic=args.limit is not None)
        checkpoint.finish("ok", rows_sha256=rows_sha)
    print(f"sha256={sha256_file(args.output)}", flush=True)


if __name__ == "__main__":
    main()
