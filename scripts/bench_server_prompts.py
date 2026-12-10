"""Time fixed prompts against a running SGLang server (AR or LoopMax)."""
import argparse
import json
from pathlib import Path
import time

import requests


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--fewshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--tokens", type=int, default=512)
    args = parser.parse_args()

    cohort = json.loads(args.cohort.read_text())
    rows = [row for row in cohort["records"] if row["dataset"] == "gsm8k"][: args.samples]
    shots = json.loads(args.fewshot.read_text())["gsm8k"]
    demos = [f"Q: {d['question']}\nA: {d['target']}" for d in shots]
    instruction = "\nPlease reason step by step, and put your final answer in \\boxed{}."
    prompts = ["\n\n".join([*demos, f"Q: {row.get('question') or row.get('prompt', '')}{instruction}\nA:"])
               for row in rows]
    url = f"http://127.0.0.1:{args.port}/v1/completions"

    def ask(prompt, tokens):
        payload = {"model": args.target, "prompt": prompt, "max_tokens": tokens, "temperature": 0}
        started = time.perf_counter()
        response = requests.post(url, json=payload, timeout=1200)
        response.raise_for_status()
        data = response.json()
        return time.perf_counter() - started, data

    ask(prompts[0], 16)  # warm
    per_request, total_tokens, total_seconds = [], 0, 0.0
    for prompt in prompts:
        elapsed, data = ask(prompt, args.tokens)
        tokens = data["usage"]["completion_tokens"]
        total_tokens += tokens
        total_seconds += elapsed
        per_request.append(dict(tokens=tokens, seconds=elapsed, text=data["choices"][0]["text"][:120]))
        print(f"{tokens} tokens {elapsed:.2f}s {tokens/elapsed:.2f} tok/s", flush=True)
    report = dict(kind="sglang-server-prompts-v1", port=args.port, target=args.target,
                  samples=args.samples, max_tokens=args.tokens, per_request=per_request,
                  completion_tokens=total_tokens, seconds=total_seconds,
                  tokens_per_second=total_tokens / total_seconds)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
