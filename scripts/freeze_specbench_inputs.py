"""Freeze an explicitly first-turn SpecBench cohort for a shared-runtime replay."""
import argparse
from collections import Counter
from importlib.metadata import version
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.common import MODELS, digest, project_path, read_json, write_json
from bench.recurrent.matrix import sha256_file
from bench.recurrent.runtime import Request
from bench.recurrent.sampling import PositionSampling, SAMPLING_PROTOCOL


PROTOCOL = "specbench-first-turn-native-chat-v1"
SOURCE = {
    "repository": "hemingkx/Spec-Bench", "revision": "fd2c1cd7d2201ef71db4c5f4e455008f017967bf",
    "path": "data/spec_bench/question.jsonl",
    "sha256": "4b6d33e79484f9841c487ee87d1cf6aa8c6066f61d5d482ff09e5a007fafdf04",
}
CATEGORIES = dict.fromkeys(("coding", "extraction", "humanities", "math", "reasoning", "roleplay",
                            "stem", "writing"), (10, 2))
CATEGORIES.update(dict.fromkeys(("math_reasoning", "qa", "rag", "summarization", "translation"), (80, 1)))


def load_questions(path):
    if sha256_file(path) != SOURCE["sha256"]:
        raise ValueError("SpecBench prompt file differs from the pinned upstream source")
    questions = []
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        qid, category, turns = (row[k] for k in ("question_id", "category", "turns"))
        if (type(qid) is not int or qid < 0 or category not in CATEGORIES or not isinstance(turns, list)
                or len(turns) != CATEGORIES[category][1]
                or any(not isinstance(text, str) or not text.strip() for text in turns)):
            raise ValueError("Unexpected SpecBench question schema")
        questions.append((qid, category, turns))
    if len({qid for qid, _, _ in questions}) != len(questions) or Counter(
        category for _, category, _ in questions
    ) != Counter({category: n for category, (n, _) in CATEGORIES.items()}):
        raise ValueError("SpecBench question coverage or identity differs")
    return questions


def encode_chat(tokenizer, messages):
    ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=False)
    if not isinstance(ids, list) or not ids or any(type(v) is not int or v < 0 for v in ids):
        raise ValueError("Unexpected chat template token IDs")
    return ids


def freeze(questions, tokenizers, manifests, *, versions):
    records = []
    for qid, category, turns in questions:
        inputs = {}
        for model, tokenizer in tokenizers.items():
            ids = encode_chat(tokenizer, [{"role": "user", "content": turns[0]}])
            inputs[model] = dict(ids=ids, sha256=digest(ids))
        records.append(dict(request_id=f"specbench:{qid}/0", category=category, source_turns=len(turns),
                            raw_first_turn_sha256=digest(turns[0]), inputs=inputs))
    return dict(schema_version=1, protocol=PROTOCOL, source=SOURCE, tokenizer_runtime=versions,
                models=manifests, request_count=len(records), records_sha256=digest(records), records=records)


def verify_panel(panel, model, manifest):
    if (panel.get("schema_version"), panel.get("protocol"), panel.get("source")) != (1, PROTOCOL, SOURCE):
        raise ValueError("Unexpected frozen SpecBench protocol or source")
    if panel["models"][model]["manifest_sha256"] != manifest:
        raise ValueError("Frozen SpecBench inputs target a different checkpoint")
    records = panel["records"]
    if panel["request_count"] != len(records) or panel["records_sha256"] != digest(records):
        raise ValueError("Frozen SpecBench record count or digest differs")
    request_ids = set()
    counts = Counter()
    for row in records:
        request_id, category = row["request_id"], row["category"]
        if (request_id in request_ids or category not in CATEGORIES or not request_id.startswith("specbench:")
                or not request_id.endswith("/0") or row["source_turns"] != CATEGORIES[category][1]):
            raise ValueError(f"Unexpected frozen question identity: {request_id}")
        record = row["inputs"][model]
        if (not isinstance(record["ids"], list) or not record["ids"]
                or any(type(v) is not int or v < 0 for v in record["ids"])
                or record["sha256"] != digest(record["ids"])):
            raise ValueError(f"Invalid canonical input for {request_id}")
        request_ids.add(request_id)
        counts[category] += 1
    if counts != Counter({category: n for category, (n, _) in CATEGORIES.items()}):
        raise ValueError("Frozen SpecBench category coverage differs")
    return records


class SpecBenchTurns:
    """Construct each follow-up from the generating arm's actual first answer."""

    def __init__(self, questions, panel, model, manifest, tokenizer, *, max_new_tokens, context, eos_ids,
                 temperature=0, seed=0, sampling_protocol=SAMPLING_PROTOCOL):
        records = verify_panel(panel, model, manifest)
        if digest(tokenizer.chat_template) != panel["models"][model]["chat_template_sha256"]:
            raise ValueError("Follow-up tokenizer template differs from the frozen input")
        if max_new_tokens < 1 or context <= max_new_tokens:
            raise ValueError("Invalid SpecBench generation budget or context")
        self.tokenizer, self.eos_ids = tokenizer, frozenset(eos_ids)
        self.budget, self.context, self.temperature, self.seed = max_new_tokens, context, temperature, seed
        self.sampling_protocol = sampling_protocol
        self.next_turn = {}
        self.requests = []
        for (qid, category, turns), row in zip(questions, records, strict=True):
            rid = f"specbench:{qid}/0"
            if (rid, category, len(turns), digest(turns[0])) != (
                row["request_id"], row["category"], row["source_turns"], row["raw_first_turn_sha256"],
            ):
                raise ValueError(f"SpecBench source and frozen request order differ at {rid}")
            prompt = tuple(row["inputs"][model]["ids"])
            self.requests.append(self.request(rid, prompt))
            if len(turns) == 2:
                self.next_turn[rid] = (prompt, f"specbench:{qid}/1", turns)

    def request(self, rid, prompt):
        if len(prompt) + self.budget > self.context:
            raise ValueError(f"SpecBench request exceeds context without truncation: {rid}")
        sampling = (PositionSampling(self.temperature, self.seed, rid, self.sampling_protocol)
                    if self.temperature else None)
        return Request(rid, prompt, self.budget, self.eos_ids, sampling=sampling)

    def followup(self, request, result):
        if request.request_id not in self.next_turn:
            return None
        first_prompt, rid, (first, second) = self.next_turn[request.request_id]
        if request.prompt != first_prompt or not result.tokens:
            raise ValueError("Follow-up requires the original first turn and a generated answer")
        answer = self.tokenizer.decode(list(result.tokens), skip_special_tokens=True,
                                       clean_up_tokenization_spaces=False)
        messages = [{"role": role, "content": text}
                    for role, text in (("user", first), ("assistant", answer), ("user", second))]
        return self.request(rid, tuple(encode_chat(self.tokenizer, messages)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--model-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=project_path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new frozen input path")
    questions = load_questions(args.source)
    from transformers import AutoTokenizer

    tokenizers, manifests = {}, {}
    for model, directory in MODELS.items():
        path = args.model_root.resolve() / directory
        manifest = read_json(path / "benchmark_manifest.json")
        if not manifest["weights_verified"]:
            raise ValueError(f"Unverified checkpoint: {model}")
        tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True, local_files_only=True)
        if not isinstance(tokenizer.chat_template, str) or not tokenizer.chat_template.strip():
            raise ValueError(f"Checkpoint has no unambiguous native chat template: {model}")
        tokenizers[model] = tokenizer
        manifests[model] = dict(manifest_sha256=manifest["manifest_sha256"],
                                chat_template_sha256=digest(tokenizer.chat_template),
                                eos_token_id=tokenizer.eos_token_id)
    panel = freeze(questions, tokenizers, manifests,
                   versions={pkg: version(pkg) for pkg in ("transformers", "tokenizers")})
    for model, manifest in manifests.items():
        records = verify_panel(panel, model, manifest["manifest_sha256"])
        lengths = [len(row["inputs"][model]["ids"]) for row in records]
        print(f"{model}: {len(lengths)} first-turn prompts, input lengths {min(lengths)}..{max(lengths)} tokens")
    write_json(args.output, panel)
    print(f"Canonical inputs sha256: {sha256_file(args.output)}")


if __name__ == "__main__":
    main()
