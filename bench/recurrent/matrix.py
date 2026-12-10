"""Validate A800 reference assets and plan the common batch comparison without CUDA."""
import argparse
import hashlib
import json
from pathlib import Path

from bench.common import MODELS, ROOT, digest, job_digest, project_path, read_json, write_json

CONFIG = ROOT / "configs/shared_a800_matrix.json"
_MATRIX_BEFORE_HUGINN_D4 = "d2e2efbe03d9ef3c8134688134db2186f781ca4d26b31a07cbdce8e34c18d0e8"
_MATRIX_WITH_HUGINN_D4 = "2451303b23145c26b6edaa7e52728381d3086ee06f9853c3c87358b51cbc2930"
OURO_DEPTH = 4
HUGINN_DEPTH = 32
HUGINN_INITIAL_STATE = "position_bank_fp32_truncated_then_cast"
EXPANDED_REFERENCE_PROTOCOL = "shared-a800-expanded-reference-v1"
DATASET_FILES = {
    "gsm8k": "data/gsm8k/main/test-00000-of-00001.parquet",
    "math500": "data/math500/test.jsonl",
    "humaneval": "data/humaneval/test.jsonl",
}


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def matrix_sha_matches(recorded, model, draft):
    current = sha256_file(CONFIG)
    if recorded == current:
        return True
    # This revision only replaced Huginn draft 16 with draft 4.
    return (current == _MATRIX_WITH_HUGINN_D4 and recorded == _MATRIX_BEFORE_HUGINN_D4
            and ((model in ("ouro-1.4b", "ouro-2.6b") and draft in (1, 2))
                 or (model == "huginn-3.5b" and draft == 8)))


def load_reference(path, model, manifest, budget, *, initial_state=None, job_id=None):
    records = {}
    with path.open() as stream:
        for line in stream:
            item = json.loads(line)
            if (item["model"] != model or item["model_manifest_sha256"] != manifest
                    or item["method"] != "reference" or item["mode"] != "greedy"
                    or not item["reference_only"] or item["batch_size"] != 1
                    or (job_id is not None and item.get("job_id") != job_id)
                    or (initial_state is not None and item.get("initial_state") != initial_state)):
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


def _check_hash(path, expected):
    if sha256_file(path) != expected:
        raise ValueError(f"A800 asset hash differs: {path}")


def verify_reference_job(path, model, dtype, tokens, *, job_sha=None):
    path = path.with_suffix(".job.json")
    if job_sha is not None:
        _check_hash(path, job_sha)
    job = read_json(path)
    huginn = model == "huginn-3.5b"
    depth = job.get("total_depth")
    if (job_digest(job) != job["config_hash"]
            or (job["model"], job["method"], job["mode"], job["dtype"], job["batch_size"],
                job["fixed_tokens"], job["max_new_tokens"])
            != (model, "reference", "greedy", dtype, 1, True, tokens)
            or (depth != HUGINN_DEPTH if huginn else depth not in (None, OURO_DEPTH))
            or (huginn and job.get("initial_state") != HUGINN_INITIAL_STATE)):
        raise ValueError(f"Reference job does not match the A800 protocol: {path}")
    return job


def historical_records(config, assets, model, manifest):
    spec = config["models"][model]
    canonical = assets / config["canonical"]["path"]
    _check_hash(canonical, config["canonical"]["sha256"])
    canonical_records = read_json(canonical)["records"]
    combined, metadata = {}, []
    for source in spec["references"]:
        path = assets / source["path"]
        _check_hash(path, source["sha256"])
        job = verify_reference_job(path, model, spec["dtype"], config["tokens"],
                                   job_sha=source["job_sha256"])
        records = load_reference(
            path, model, manifest, config["tokens"], job_id=job["id"],
            initial_state=HUGINN_INITIAL_STATE if model == "huginn-3.5b" else None,
        )
        if combined.keys() & records.keys():
            raise ValueError("Historical reference sources overlap")
        combined.update(records)
        metadata.append((job["max_context_tokens"], job["seed"]))
    if len(set(metadata)) != 1:
        raise ValueError("Historical reference jobs disagree on context or seed")
    keys = [row["id"] for row in canonical_records]
    if len(set(keys)) != len(keys) or set(keys) != combined.keys():
        raise ValueError("Historical references do not cover the canonical sample panel")
    for row in canonical_records:
        ids = combined[row["id"]][0]
        if (ids != tuple(row["input_ids_by_model"][model])
                or digest(ids) != row["input_sha256_by_model"][model]):
            raise ValueError(f"Canonical input differs for {row['id']}")
    return {key: combined[key] for key in keys}, metadata[0]


def build_expanded_panel(config, assets, encode, contexts):
    canonical = assets / config["canonical"]["path"]
    _check_hash(canonical, config["canonical"]["sha256"])
    panel = read_json(canonical)
    historical = {row["id"]: row for row in panel["records"]}
    count = config["independent_samples_per_dataset"]
    records = []
    for dataset in config["datasets"]:
        path = assets / DATASET_FILES[dataset]
        _check_hash(path, panel["sources"][dataset]["file_sha256"])
        if path.suffix == ".parquet":
            import pyarrow.parquet as parquet

            rows = parquet.read_table(path, columns=["question"]).slice(0, count).to_pylist()
        else:
            rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()][:count]
        if len(rows) != count:
            raise ValueError(f"{dataset} does not have {count} source prompts")
        for index, row in enumerate(rows):
            key = f"{dataset}:{index}"
            question = row[{"gsm8k": "question", "math500": "problem", "humaneval": "prompt"}[dataset]]
            prompt = (question if dataset == "humaneval" else
                      f"Solve the following math problem step by step.\n\nQuestion: {question}\nAnswer:")
            if key in historical:
                item = historical[key]
                if item["prompt"] != prompt:
                    raise ValueError(f"Historic prompt differs from the source dataset for {key}")
            else:
                inputs = {model: encode(model, prompt) for model in config["models"]}
                item = dict(id=key, dataset=dataset, index=index, prompt=prompt, input_ids_by_model=inputs,
                            input_sha256_by_model={model: digest(ids) for model, ids in inputs.items()})
            if any(not ids or len(ids) + config["tokens"] > contexts[model]
                   for model, ids in item["input_ids_by_model"].items()):
                raise ValueError(f"Expanded prompt exceeds the context budget for {key}")
            records.append(item)
        panel["sources"][dataset]["selected_indices"] = list(range(count))
    for model in config["models"]:
        inputs = {item["id"]: (tuple(item["input_ids_by_model"][model]), ()) for item in records}
        independent_batches(inputs, {key: inputs[key] for key in historical}, config["datasets"], count,
                            max(config["batch_sizes"]))
    panel.update(records=records, input_tokenization="Historic canonical IDs and locally pinned HF tokenizers.",
                 historical_canonical_sha256=config["canonical"]["sha256"])
    return panel


def independent_batches(records, historical, datasets, samples_per_dataset, batch):
    """Use one fixed, disjoint cohort per dataset; never drop a remainder."""
    if not 0 < batch <= samples_per_dataset or samples_per_dataset % batch:
        raise ValueError("Batch must divide the fixed sample cohort")
    for key, (ids, _) in historical.items():
        if key not in records or records[key][0] != ids:
            raise ValueError(f"Expanded input differs from historical input for {key}")
    cases = []
    for dataset in datasets:
        keys = [f"{dataset}:{i}" for i in range(samples_per_dataset)]
        if any(key not in records for key in keys):
            raise ValueError(f"{dataset} needs {samples_per_dataset} distinct reference prompts")
        if len({records[key][0] for key in keys}) != samples_per_dataset:
            raise ValueError(f"{dataset} has duplicate reference prompts")
        cases.extend(tuple(keys[start:start + batch]) for start in range(0, len(keys), batch))
    return cases


def verify_expanded_inputs(config, job, records, model):
    if not job.get("canonical_input_ids"):
        raise ValueError("Expanded reference job must use canonical input IDs")
    path = Path(job["samples"])
    _check_hash(path, config["independent_cohort_sha256"])
    samples = read_json(path)["records"]
    if {sample["id"] for sample in samples} != records.keys():
        raise ValueError("Expanded references must cover exactly the frozen cohort")
    for sample in samples:
        key = sample["id"]
        ids = records[key][0]
        if (ids != tuple(sample["input_ids_by_model"][model])
                or digest(ids) != sample["input_sha256_by_model"][model]):
            raise ValueError(f"Frozen expanded input differs for {key}")


def planned_cells(config):
    return [
        dict(workload=workload, model=model, draft=draft, batch=batch, baseline=config["comparison"],
             methods=config["speculative_methods"])
        for workload in ("historical", "independent")
        for model, spec in config["models"].items()
        for draft in spec["draft_depths"]
        for batch in config["batch_sizes"]
    ]


def expanded_reference_jobs(config, assets, cohort, output, validated):
    """Build resumable HF AR jobs against the exact frozen prompt cohort."""
    cohort, output = cohort.resolve(), project_path(output)
    _check_hash(cohort, config["independent_cohort_sha256"])
    jobs = {}
    for model, spec in config["models"].items():
        matched = validated[model]
        name = f"reference_{model}_expanded"
        job = dict(schema_version=1, reference_protocol=EXPANDED_REFERENCE_PROTOCOL,
                   id=name, method="reference", model=model, dtype=spec["dtype"], mode="greedy",
                   draft_depth=spec["draft_depths"][0], batch_size=1, fixed_tokens=True,
                   max_new_tokens=config["tokens"], total_depth=HUGINN_DEPTH if model == "huginn-3.5b" else OURO_DEPTH,
                   max_context_tokens=matched["context"], seed=matched["seed"], repeats=1, warmup=1,
                   datasets=config["datasets"], samples_per_dataset=config["independent_samples_per_dataset"],
                   canonical_input_ids=True, samples=str(cohort), model_root=str((assets / "models").resolve()),
                   expected_samples_sha256=config["independent_cohort_sha256"],
                   expected_model_manifest_sha256=matched["manifest_sha256"],
                   output=str(output / f"{name}.jsonl"), server_log=str(output / f"{name}.server.log"))
        if model == "huginn-3.5b":
            job["initial_state"] = HUGINN_INITIAL_STATE
        job["config_hash"] = job_digest(job)
        jobs[output / f"{name}.job.json"] = job
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--write-cohort", type=project_path, help="Prepare new canonical inputs with no GPU work")
    parser.add_argument("--cohort", type=Path, help="Frozen cohort used to prepare independent reference jobs")
    parser.add_argument("--write-reference-jobs", type=project_path, help="Write resumable jobs, without running them")
    args = parser.parse_args()
    if args.cohort is not None and args.write_cohort is not None:
        parser.error("Supply only one cohort path")
    if args.cohort is not None and args.write_reference_jobs is None:
        parser.error("--cohort requires --write-reference-jobs")
    if args.write_reference_jobs is not None and not (args.cohort or args.write_cohort):
        parser.error("--write-reference-jobs requires --cohort or --write-cohort")
    config = read_json(CONFIG)
    validated = {}
    for model in config["models"]:
        manifest = read_json(args.assets / "models" / MODELS[model] / "benchmark_manifest.json")
        if not manifest["weights_verified"]:
            raise ValueError(f"Unverified model weights: {model}")
        records, (context, seed) = historical_records(config, args.assets, model, manifest["manifest_sha256"])
        validated[model] = dict(samples=list(records), context=context, seed=seed,
                                manifest_sha256=manifest["manifest_sha256"])
    report = dict(matrix_sha256=sha256_file(CONFIG), historical_validated=validated, cells=planned_cells(config))
    if args.write_cohort is not None:
        if args.write_cohort.exists():
            parser.error("Choose a new cohort file")
        from transformers import AutoTokenizer

        tokenizers = {model: AutoTokenizer.from_pretrained(args.assets / "models" / MODELS[model],
                                                          trust_remote_code=True, local_files_only=True)
                      for model in config["models"]}
        panel = build_expanded_panel(config, args.assets,
                                     lambda model, prompt: tokenizers[model].encode(prompt, add_special_tokens=True),
                                     {model: item["context"] for model, item in validated.items()})
        write_json(args.write_cohort, panel)
        _check_hash(args.write_cohort, config["independent_cohort_sha256"])
        report["expanded_cohort"] = dict(path=str(args.write_cohort), samples=len(panel["records"]),
                                         sha256=sha256_file(args.write_cohort))
    if args.write_reference_jobs is not None:
        jobs = expanded_reference_jobs(config, args.assets, args.cohort or args.write_cohort,
                                       args.write_reference_jobs, validated)
        if any(path.exists() and read_json(path) != job for path, job in jobs.items()):
            raise ValueError("Choose a new directory for changed reference jobs")
        for path, job in jobs.items():
            if not path.exists():
                write_json(path, job)
        report["expanded_reference_jobs"] = [str(path) for path in jobs]
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
