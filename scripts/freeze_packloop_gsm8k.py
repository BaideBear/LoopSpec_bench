"""Freeze disjoint, exact-context GSM8K inputs for a PackLoop closed-loop replay."""
import argparse
from importlib.metadata import version
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.common import MODELS, digest, project_path, read_json, write_json
from bench.recurrent.matrix import CONFIG, DATASET_FILES, sha256_file
from bench.recurrent.runtime import Request


PROTOCOL = "packloop-gsm8k-exact-context-v1"
MODEL_KEYS = ("ouro-1.4b", "ouro-2.6b")
CONTEXTS = (256, 1024, 4096)
CONCURRENCIES = (1, 2, 4, 8, 16, 32, 64)
OUTPUT_TOKENS = 128
FILLER_ROWS = 128
SET_SIZE = max(CONCURRENCIES)
PROMPT = "\n\nSolve the final math problem step by step.\n\nQuestion: {question}\nAnswer:"


def _tokens(value):
    if not isinstance(value, (list, tuple)) or not value or any(type(v) is not int or v < 0 for v in value):
        raise ValueError("Expected a nonempty sequence of integer token IDs")
    return tuple(value)


def materialize(panel, model, context, sample_set):
    if (model not in MODEL_KEYS or context not in CONTEXTS or type(sample_set) is not int
            or not 0 <= sample_set < panel["sample_sets"]):
        raise ValueError("Unknown model, context or sample set")
    filler = tuple(panel["models"][model]["filler_ids"])
    offset = sample_set * SET_SIZE
    rows = panel["records"][offset:offset + SET_SIZE]
    batch = []
    for row in rows:
        suffix = tuple(row["suffix_ids"][model])
        pad = context - len(suffix)
        if not 0 < pad <= len(filler):
            raise ValueError("Frozen suffix or filler does not fit the requested context")
        batch.append(Request(f"gsm8k:{row['index']}", filler[-pad:] + suffix, OUTPUT_TOKENS))
    return batch


def _grid(panel, model):
    return {
        str(context): [
            digest([(r.request_id, r.prompt) for r in materialize(panel, model, context, i)])
            for i in range(panel["sample_sets"])
        ]
        for context in CONTEXTS
    }


def freeze(questions, encode, manifests, *, first_excluded, sample_sets, source, versions):
    if (type(first_excluded) is not int or first_excluded < 1 or type(sample_sets) is not int
            or not 4 <= sample_sets <= 8 or set(encode) != set(MODEL_KEYS) or set(manifests) != set(MODEL_KEYS)):
        raise ValueError("Expected both pinned Ouro tokenizers and four to eight disjoint sample sets")
    questions = tuple(question.strip() for question in questions)
    if any(not question for question in questions):
        raise ValueError("GSM8K contains an empty question")
    first = first_excluded + FILLER_ROWS
    if first + sample_sets * SET_SIZE > len(questions):
        raise ValueError("Not enough disjoint source rows")
    filler_rows = tuple(range(first_excluded, first))
    filler_text = "\n\n".join(f"Question: {questions[i]}" for i in filler_rows)
    models = {key: dict(manifests[key], filler_ids=_tokens(encode[key](filler_text))) for key in MODEL_KEYS}
    if any(len(item["filler_ids"]) < max(CONTEXTS) for item in models.values()):
        raise ValueError("Disjoint filler must cover the longest context without repetition")
    seen_questions, seen_suffixes, records = set(questions[:first]), {key: set() for key in MODEL_KEYS}, []
    for i in range(first, len(questions)):
        question = questions[i]
        if question in seen_questions:
            continue
        suffixes = {key: _tokens(encode[key](PROMPT.format(question=question))) for key in MODEL_KEYS}
        if any(len(ids) >= min(CONTEXTS) or ids in seen_suffixes[key] for key, ids in suffixes.items()):
            continue
        for key, ids in suffixes.items():
            seen_suffixes[key].add(ids)
        seen_questions.add(question)
        records.append(dict(index=i, question_sha256=digest(question), suffix_ids=suffixes))
        if len(records) == sample_sets * SET_SIZE:
            break
    if len(records) != sample_sets * SET_SIZE:
        raise ValueError("Not enough unique short suffixes for every set and model")
    panel = dict(schema_version=1, protocol=PROTOCOL, source=source, excluded_rows=first_excluded,
                 filler_indices=filler_rows, sample_sets=sample_sets, set_size=SET_SIZE,
                 contexts=CONTEXTS, concurrencies=CONCURRENCIES, output_tokens=OUTPUT_TOKENS,
                 dtype="bfloat16", tokenizer_runtime=versions, models=models, records=records)
    panel["grid_input_sha256"] = {key: _grid(panel, key) for key in MODEL_KEYS}
    return panel


def verify(panel, manifests, *, source, first_excluded):
    count = panel["sample_sets"]
    first = first_excluded + FILLER_ROWS
    if ((panel.get("schema_version"), panel.get("protocol"), panel.get("source"), panel.get("dtype"),
         panel.get("excluded_rows"), panel.get("set_size"), panel.get("output_tokens"),
         tuple(panel["contexts"]), tuple(panel["concurrencies"]), tuple(panel["filler_indices"]))
            != (1, PROTOCOL, source, "bfloat16", first_excluded, SET_SIZE, OUTPUT_TOKENS,
                CONTEXTS, CONCURRENCIES, tuple(range(first_excluded, first)))
            or type(count) is not int or not 4 <= count <= 8
            or set(panel["models"]) != set(MODEL_KEYS) or set(manifests) != set(MODEL_KEYS)
            or set(panel["grid_input_sha256"]) != set(MODEL_KEYS)):
        raise ValueError("Frozen PackLoop grid protocol or source differs")
    rows = panel["records"]
    indices = [row["index"] for row in rows]
    if (len(rows) != count * SET_SIZE or any(type(i) is not int or i < first for i in indices)
            or indices != sorted(set(indices)) or len({row["question_sha256"] for row in rows}) != len(rows)
            or any(set(row["suffix_ids"]) != set(MODEL_KEYS) for row in rows)):
        raise ValueError("Invalid or overlapping frozen GSM8K request sets")
    for key in MODEL_KEYS:
        entry = panel["models"][key]
        if {k: v for k, v in entry.items() if k != "filler_ids"} != manifests[key]:
            raise ValueError(f"Frozen checkpoint or tokenizer differs for {key}")
        if len(_tokens(entry["filler_ids"])) < max(CONTEXTS):
            raise ValueError("Frozen filler does not cover the longest context")
        suffixes = [_tokens(row["suffix_ids"][key]) for row in rows]
        if any(len(ids) >= min(CONTEXTS) for ids in suffixes) or len(set(suffixes)) != len(rows):
            raise ValueError("Frozen suffixes are too long or duplicate token inputs")
        if panel["grid_input_sha256"][key] != _grid(panel, key):
            raise ValueError(f"Frozen materialized grid digest differs for {key}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--sample-sets", type=int, choices=range(4, 9), default=8)
    parser.add_argument("--output", type=project_path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new frozen input path")
    config = read_json(CONFIG)
    canonical = args.assets / config["canonical"]["path"]
    if sha256_file(canonical) != config["canonical"]["sha256"]:
        raise ValueError("Canonical matrix inputs differ")
    path = args.assets / DATASET_FILES["gsm8k"]
    source = dict(path=DATASET_FILES["gsm8k"], sha256=sha256_file(path),
                  canonical_sha256=config["canonical"]["sha256"])
    if source["sha256"] != read_json(canonical)["sources"]["gsm8k"]["file_sha256"]:
        raise ValueError("GSM8K source does not match the frozen matrix")

    import pyarrow.parquet as parquet
    from transformers import AutoTokenizer

    questions = parquet.read_table(path, columns=["question"])["question"].to_pylist()
    encode, manifests = {}, {}
    for key in MODEL_KEYS:
        model = args.assets / "models" / MODELS[key]
        manifest = read_json(model / "benchmark_manifest.json")
        model_config = read_json(model / "config.json")
        if not manifest["weights_verified"] or model_config["max_position_embeddings"] < max(CONTEXTS) + OUTPUT_TOKENS:
            raise ValueError(f"Unverified or short-context checkpoint: {key}")
        tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=True)
        encode[key] = lambda text, tokenizer=tokenizer: tokenizer.encode(text, add_special_tokens=False)
        manifests[key] = dict(manifest_sha256=manifest["manifest_sha256"],
                              tokenizer_sha256=sha256_file(model / "tokenizer.json"),
                              tokenizer_config_sha256=sha256_file(model / "tokenizer_config.json"))
    first_excluded = config["independent_samples_per_dataset"]
    panel = freeze(questions, encode, manifests, first_excluded=first_excluded, sample_sets=args.sample_sets,
                   source=source, versions={name: version(name) for name in ("pyarrow", "transformers", "tokenizers")})
    verify(panel, manifests, source=source, first_excluded=first_excluded)
    write_json(args.output, panel)
    print(f"{len(panel['records'])} prompts/model in {args.sample_sets} sets; sha256={sha256_file(args.output)}")


if __name__ == "__main__":
    main()
