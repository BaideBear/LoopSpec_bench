"""Freeze a balanced, input-only subset of LoopFill Tables 2 and 8."""

import argparse
from collections import Counter
import json
from pathlib import Path

from bench.common import MODELS, digest, project_path, read_json, write_json
from bench.recurrent.matrix import DATASET_FILES, sha256_file
from scripts.freeze_specbench_inputs import SOURCE as SPECBENCH, encode_chat, load_questions
from scripts.specbench_tokenizer import load_tokenizer


PROTOCOL = "loopfill-paper-decode-64-native-chat-v1"
COUNTS = dict(gsm8k=1319, math500=500, bbh=6511, humaneval=164, mbppplus=378, specbench=480, spider=1034)
CASE_LIMIT = 64
OUTPUT_TOKENS = 512
SOURCE_SEALS = {
    "gsm8k": "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59",
    "math500": "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132",
    "humaneval": "908377f1daf28dcb36846db73a5662b2e05a9907407c2696c89ad9d3b0b04492",
    "bbh": "67dbbf6f9e24d90cf3f0490d244556c4ea1d5e8376394384347586b3dd49af29",
    "mbppplus": "b54e762755248ca411b523c917fa9f93c07b5ff2966bf60b3917b853926a3dad",
    "specbench": SPECBENCH["sha256"],
    "spider": {
        "dev": "30d64a3fccde493226df79687aed9e4a1c0129525baf44f29c0573d914d758a4",
        "tables": "61bb20aa401f03164e2d7f3b16509b7b5f79cc9c943ca7bd159046df1159e2ed",
    },
}


def json_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def spider_questions(dev, tables):
    def qualified(columns, names, index):
        table, column = columns[index]
        return f"{names[table]}.{column}"

    schemas = {}
    for row in read_json(tables):
        names, columns = row["table_names_original"], row["column_names_original"]
        declarations = {i: [] for i in range(len(names))}
        for (table, column), kind in zip(columns, row["column_types"], strict=True):
            if table != -1:
                declarations[table].append(f"{column} {kind}")
        schema = [f"{name} ({', '.join(declarations[i])})" for i, name in enumerate(names)]
        schema.extend(f"Primary key: {qualified(columns, names, i)}" for i in row["primary_keys"])
        schema.extend(f"Foreign key: {qualified(columns, names, i)} references {qualified(columns, names, j)}"
                      for i, j in row["foreign_keys"])
        schemas[row["db_id"]] = "\n".join(schema)
    for i, row in enumerate(read_json(dev)):
        db = row["db_id"]
        yield f"{db}:{i}", (
            f"Write a SQL query for the question using the database schema.\n\n"
            f"Database: {db}\n{schemas[db]}\n\nQuestion: {row['question']}"
        )


def source_questions(args):
    from pyarrow.parquet import read_table

    files = {name: args.assets / file for name, file in DATASET_FILES.items()}
    bbh = sorted(args.bbh.glob("*.json"))
    seals = {name: sha256_file(path) for name, path in files.items()} | {
        "bbh": digest({file.name: sha256_file(file) for file in bbh}),
        "mbppplus": sha256_file(args.mbppplus),
        "specbench": sha256_file(args.specbench),
        "spider": {"dev": sha256_file(args.spider_dev), "tables": sha256_file(args.spider_tables)},
    }
    if len(bbh) != 27 or any(seals[name] != sha for name, sha in SOURCE_SEALS.items()):
        raise ValueError("LoopFill input files differ from the pinned data sources")
    prompts = {
        "gsm8k": [(str(i), row["question"]) for i, row in enumerate(read_table(
            files["gsm8k"], columns=["question"],
        ).to_pylist())],
        "math500": [(str(i), row["problem"]) for i, row in enumerate(json_lines(files["math500"]))],
        "bbh": [(f"{path.stem}:{i}", row["input"]) for path in bbh
                for i, row in enumerate(read_json(path)["examples"])],
        "humaneval": [(row["task_id"], row["prompt"]) for row in json_lines(files["humaneval"])],
        "mbppplus": [(str(row["task_id"]), row["prompt"]) for row in json_lines(args.mbppplus)],
        "specbench": [(f"{qid}/0", turns[0]) for qid, _, turns in load_questions(args.specbench)],
        "spider": list(spider_questions(args.spider_dev, args.spider_tables)),
    }
    return prompts, seals


def selected_prompts(prompts):
    if {name: len(rows) for name, rows in prompts.items()} != COUNTS:
        raise ValueError("Each input must cover the published evaluation split")
    ranked = {}
    for name in COUNTS:
        rows = prompts[name]
        if (len({key for key, _ in rows}) != len(rows)
                or any(not isinstance(prompt, str) or not prompt.strip() for _, prompt in rows)):
            raise ValueError(f"Invalid or repeated source rows for {name}")
        ranked[name] = sorted(rows, key=lambda row: digest([PROTOCOL, name, row[0]]))
    names = tuple(COUNTS)
    for slot in range(CASE_LIMIT):
        rank, column = divmod(slot, len(COUNTS))
        name = names[column]
        key, prompt = ranked[name][rank]
        if name in ("gsm8k", "math500"):
            prompt = f"Solve the following math problem step by step.\n\n{prompt}"
        elif name == "humaneval":
            prompt = f"Complete the following Python function.\n\n{prompt}"
        yield name, f"{name}:{key}", prompt


def freeze(prompts, seals, tokenizers, models):
    records = []
    for dataset, rid, prompt in selected_prompts(prompts):
        messages = [{"role": "user", "content": prompt}]
        records.append(dict(dataset=dataset, request_id=rid, prompt_sha256=digest(prompt),
                            tokens={key: encode_chat(tok, messages) for key, tok in tokenizers.items()}))
    return dict(schema_version=1, protocol=PROTOCOL, source_counts=COUNTS, sources=seals, models=models,
                records_sha256=digest(records), records=records)


def verify_panel(panel, model, manifest):
    records = panel["records"]
    expected = tuple(tuple(COUNTS)[i % len(COUNTS)] for i in range(CASE_LIMIT))
    actual = tuple(row["dataset"] for row in records)
    if ((panel["schema_version"], panel["protocol"], panel["source_counts"]) != (1, PROTOCOL, COUNTS)
            or any(panel["sources"][key] != value for key, value in SOURCE_SEALS.items())
            or panel["models"][model]["manifest_sha256"] != manifest or panel["records_sha256"] != digest(records)
            or actual != expected or len({row["request_id"] for row in records}) != CASE_LIMIT):
        raise ValueError("Frozen LoopFill panel, checkpoint or case order differs")
    for row in records:
        ids = row["tokens"][model]
        if not row["request_id"].startswith(row["dataset"] + ":") or not ids or any(
            type(token) is not int or token < 0 for token in ids
        ):
            raise ValueError("Invalid frozen LoopFill request")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("assets", "bbh", "mbppplus", "specbench", "spider-dev", "spider-tables"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    parser.add_argument("--output", required=True, type=project_path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new cohort output")
    prompts, seals = source_questions(args)
    models, tokenizers = {}, {}
    for model, dirname in MODELS.items():
        model_path = args.assets.resolve() / "models" / dirname
        manifest = read_json(model_path / "benchmark_manifest.json")
        tokenizer, identity = load_tokenizer(model_path)
        if not manifest["weights_verified"] or not tokenizer.chat_template or type(tokenizer.eos_token_id) is not int:
            raise ValueError(f"No verified model, chat template or EOS for {model}")
        tokenizers[model] = tokenizer
        models[model] = dict(manifest_sha256=manifest["manifest_sha256"], tokenizer=identity,
                             chat_template_sha256=digest(tokenizer.chat_template), eos=tokenizer.eos_token_id)
    panel = freeze(prompts, seals, tokenizers, models)
    write_json(args.output, panel)
    print(json.dumps(dict(sha256=sha256_file(args.output), cases=Counter(row["dataset"] for row in panel["records"]))))


if __name__ == "__main__":
    main()
