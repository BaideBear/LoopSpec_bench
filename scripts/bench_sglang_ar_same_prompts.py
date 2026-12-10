"""Measure the same fixed prompts on the project's SGLang AR runtime."""
import argparse
import json
from pathlib import Path
import time

from transformers import AutoTokenizer

from bench.recurrent.benchmark import run_arm
from bench.recurrent.runtime import Request
from scripts.probe_forest import canonical_free_slot_placement
from scripts.probe_huginn_adaptive_copy import load_executor, selected_inputs
from scripts.run_forest_mixed64 import configure_execution


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--fewshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--tokens", type=int, default=512)
    args = parser.parse_args()

    plan, cell, records, slots, option = selected_inputs(args.root, 8)
    executor, backend, options = load_executor(args.root, plan, cell, option, "deterministic")
    tokenizer = AutoTokenizer.from_pretrained(str(args.target), trust_remote_code=True)
    cohort = json.loads(args.cohort.read_text())
    rows = [row for row in cohort["records"] if row["dataset"] == "gsm8k"][: args.samples]
    shots = json.loads(args.fewshot.read_text())["gsm8k"]
    demos = [f"Q: {d['question']}\nA: {d['target']}" for d in shots]
    instruction = "\nPlease reason step by step, and put your final answer in \\boxed{}."
    prompts = ["\n\n".join([*demos, f"Q: {row.get('question') or row.get('prompt', '')}{instruction}\nA:"])
               for row in rows]
    ids = [tokenizer.encode(prompt, add_special_tokens=False) for prompt in prompts]

    def runtime():
        canonical_free_slot_placement(executor)
        return configure_execution(executor, cell, dict(cell["arms"]["copyloop"], atomic_cycles=False))

    for prompt_ids in ids:
        run_arm(runtime(), [Request("warm", prompt_ids, 16)], "ar", 8, target_depth=32)
    total_tokens, total_seconds, per_request = 0, 0.0, []
    started = time.perf_counter()
    for index, prompt_ids in enumerate(ids):
        result, _ = run_arm(runtime(), [Request(f"ar/{index}", prompt_ids, args.tokens)],
                            "ar", 8, target_depth=32)
        row = result.requests[f"ar/{index}"]
        decode = row.request_seconds - (row.ttft_seconds or 0)
        total_tokens += len(row.tokens) - 1
        total_seconds += decode
        per_request.append(dict(tokens=len(row.tokens), decode_seconds=decode,
                                ttft_seconds=row.ttft_seconds))
    report = dict(kind="sglang-ar-same-prompts-v1", samples=len(ids), tokens=args.tokens,
                  backend=backend, options=options, per_request=per_request,
                  decode_tokens=total_tokens, decode_seconds=total_seconds,
                  tokens_per_second=total_tokens / total_seconds,
                  wall_seconds=time.perf_counter() - started)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
