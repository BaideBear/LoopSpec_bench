"""Freeze exact reference input IDs across tokenizer library versions."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.common import ROOT, digest, read_json, write_json


def main():
    directories = [ROOT / "results/a800_20261125/full/reference",
        ROOT / "results/huginn_humaneval_20261126/ouro_humaneval/full/reference",
        ROOT / "results/huginn_humaneval_20261126/huginn_bank_v2/full/reference"]
    records = {}
    for directory in directories:
        for path in directory.glob("*.jsonl"):
            for line in path.read_text().splitlines():
                row = json.loads(line)
                assert digest(row["input_ids"]) == row["input_sha256"]
                key = row["sample_id"], row["model"]
                if key in records:
                    assert records[key] == row["input_ids"]
                records[key] = row["input_ids"]
    panel = read_json(ROOT / "data/loopspec_bench/fixed_samples_with_humaneval.json")
    for sample in panel["records"]:
        sample["input_ids_by_model"] = {model:records[sample["id"], model] for model in
            ("ouro-1.4b", "ouro-2.6b", "huginn-3.5b")}
        sample["input_sha256_by_model"] = {model:digest(ids) for model,ids in sample["input_ids_by_model"].items()}
    panel["input_tokenization"] = "Canonical IDs from verified HF reference environments; bypass method-local tokenizer version differences."
    write_json(ROOT / "data/loopspec_bench/fixed_samples_with_humaneval_canonical.json", panel)
    config = read_json(ROOT / "configs/latency_ouro_humaneval.json")
    config.update(methods=["loopspec", "copyloop"], canonical_input_ids=True)
    write_json(ROOT / "configs/latency_ouro_humaneval_servers.json", config)
    print("Froze 15 samples x 3 model input tokenizations")


if __name__ == "__main__":
    main()
