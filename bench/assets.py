import argparse
import hashlib
import json
import os
from pathlib import Path
from urllib.request import urlopen

from .common import MODELS, ROOT, digest, project_path, read_json, write_json


def hub_info(repo, kind="models"):
    revision = read_json(ROOT / "configs/assets.json")[kind][repo]
    with urlopen(f"https://huggingface.co/api/{kind}/{repo}/revision/{revision}", timeout=60) as response:
        return json.load(response)


def record_model_sources(names, output):
    from huggingface_hub import HfApi
    pins = read_json(ROOT / "configs/assets.json")["models"]
    models = []
    for name in names:
        repo = "ByteDance/" + MODELS[name]
        info = HfApi().model_info(repo, revision=pins[repo], files_metadata=True)
        files = [{"path": entry.rfilename, "size": entry.size,
                  "sha256": entry.lfs.sha256 if entry.lfs else None}
                 for entry in info.siblings if entry.rfilename.endswith((".safetensors", ".json", ".py", ".txt"))]
        models.append({"repo": repo, "revision": info.sha, "files": files,
                       "weights_bytes": sum(entry["size"] for entry in files if entry["path"].endswith(".safetensors"))})
    write_json(output, {"models": models})


def download_models(model_root, names):
    from huggingface_hub import snapshot_download

    for name in names:
        repo = "ByteDance/" + MODELS[name]
        target = model_root / MODELS[name]
        index = target / "model.safetensors.index.json"
        if index.exists():
            shards = set(json.loads(index.read_text())["weight_map"].values())
            if all((target / shard).is_file() for shard in shards):
                print(f"Reuse complete local checkpoint: {target}", flush=True)
                continue
        info = hub_info(repo)
        snapshot_download(repo, revision=info["sha"], local_dir=target,
                          allow_patterns=["*.json", "*.py", "*.safetensors", "*.txt"])
        write_json(target / "benchmark_source.json", {"repo": repo, "revision": info["sha"]})


def verify_models(model_root, names, sources):
    expected_models = {entry["repo"]: entry for entry in read_json(sources)["models"]}
    revisions = read_json(ROOT / "configs/assets.json")["models"]
    for name in names:
        repo = "ByteDance/" + MODELS[name]
        expected = expected_models[repo]
        if expected["revision"] != revisions[repo]:
            raise ValueError(f"Source revision differs from pinned configuration: {repo}")
        target = project_path(model_root / MODELS[name])
        files = []
        weights = 0
        for entry in expected["files"]:
            path = project_path(target / entry["path"])
            if path.stat().st_size != entry["size"]:
                raise ValueError(f"File size mismatch: {path}")
            checksum = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                    checksum.update(chunk)
            checksum = checksum.hexdigest()
            if path.suffix == ".safetensors":
                if not entry.get("sha256") or checksum != entry["sha256"]:
                    raise ValueError(f"Weight SHA-256 mismatch: {path}")
                weights += 1
            files.append({"path": entry["path"], "bytes": entry["size"], "sha256": checksum})
        if not weights:
            raise ValueError(f"No verified weights: {repo}")
        manifest = {"repo": repo, "revision": expected["revision"], "files": files,
                    "manifest_sha256": digest(files), "weights_verified": True}
        write_json(target / "benchmark_manifest.json", manifest)
        print(f"Verified {repo}: {weights} weight file(s), manifest={manifest['manifest_sha256']}", flush=True)


def canonical_local_view(model_root, name):
    from huggingface_hub import snapshot_download

    source = model_root / MODELS[name]
    target = model_root / (MODELS[name] + "-bench")
    index = json.loads((source / "model.safetensors.index.json").read_text())
    for shard in set(index["weight_map"].values()):
        if not (source / shard).is_file():
            raise FileNotFoundError(source / shard)
    info = hub_info("ByteDance/" + MODELS[name])
    snapshot_download("ByteDance/" + MODELS[name], revision=info["sha"], local_dir=target,
                      allow_patterns=["*.json", "*.py", "*.txt"])
    for filename in ["model.safetensors.index.json", *sorted(set(index["weight_map"].values()))]:
        destination = target / filename
        if not destination.exists():
            destination.symlink_to((source / filename).resolve())
    write_json(target / "benchmark_source.json", {"config_repo": "ByteDance/" + MODELS[name],
               "config_revision": info["sha"], "weights": "reused_local_checkpoint", "weights_revision": "unknown"})


def prepare_data(data_root, output):
    import pyarrow.parquet as parquet
    from huggingface_hub import hf_hub_download

    gsm_path = data_root / "gsm8k/main/test-00000-of-00001.parquet"
    gsm_revision = "unknown_local"
    if gsm_path.exists() and output.exists():
        previous = read_json(output).get("sources", {}).get("gsm8k", {})
        if previous.get("file_sha256") == hashlib.sha256(gsm_path.read_bytes()).hexdigest():
            gsm_revision = previous.get("revision", gsm_revision)
    if not gsm_path.exists():
        info = hub_info("openai/gsm8k", "datasets")
        gsm_revision = info["sha"]
        gsm_path = Path(hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet",
                                      repo_type="dataset", revision=info["sha"], local_dir=data_root / "gsm8k"))
    math_info = hub_info("HuggingFaceH4/MATH-500", "datasets")
    candidates = [entry["rfilename"] for entry in math_info["siblings"]
                  if "test" in entry["rfilename"] and entry["rfilename"].endswith((".parquet", ".jsonl"))]
    if len(candidates) != 1:
        raise ValueError(f"Expected one MATH-500 test shard, got {candidates}")
    math_path = Path(hf_hub_download("HuggingFaceH4/MATH-500", candidates[0], repo_type="dataset",
                                   revision=math_info["sha"], local_dir=data_root / "math500"))
    records = []
    sources = {}
    for dataset, path in (("gsm8k", gsm_path), ("math500", math_path)):
        sources[dataset] = {"file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                            "revision": math_info["sha"] if dataset == "math500" else gsm_revision}
        rows = (parquet.read_table(path).slice(0, 5).to_pylist() if path.suffix == ".parquet"
                else [json.loads(line) for line in path.read_text().splitlines() if line.strip()][:5])
        if len(rows) != 5:
            raise ValueError(f"{dataset} needs five fixed rows")
        for index, row in enumerate(rows):
            question = row["question" if dataset == "gsm8k" else "problem"]
            answer = row["answer"]
            prompt = "Solve the following math problem step by step.\n\nQuestion: " + question + "\nAnswer:"
            records.append({"id": f"{dataset}:{index}", "dataset": dataset, "index": index,
                            "question": question, "answer": answer, "prompt": prompt,
                            "question_sha256": hashlib.sha256(question.encode()).hexdigest()})
    write_json(output, {"schema_version": 1, "sources": sources, "records": records})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=project_path, required=True)
    parser.add_argument("--model-root", type=project_path, required=True)
    parser.add_argument("--output", type=project_path, required=True)
    parser.add_argument("--models", nargs="*", default=[])
    parser.add_argument("--record-model-sources", action="store_true")
    parser.add_argument("--verify-models", nargs="*", default=[])
    parser.add_argument("--sources", type=project_path, default=ROOT / "local/preparation/model_sources.json")
    parser.add_argument("--canonical-local", nargs="*", default=[])
    args = parser.parse_args()
    os.environ.setdefault("HF_HOME", str(args.model_root / "hf-cache"))
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    if args.record_model_sources:
        record_model_sources(args.models or list(MODELS), args.sources)
    if args.models:
        download_models(args.model_root, args.models)
    if args.verify_models:
        verify_models(args.model_root, args.verify_models, args.sources)
    for name in args.canonical_local:
        canonical_local_view(args.model_root, name)
    prepare_data(args.data_root, args.output)


if __name__ == "__main__":
    main()
