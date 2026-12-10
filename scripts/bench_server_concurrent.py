"""Concurrent fixed-prompt timing against a running SGLang server."""
import argparse
from concurrent.futures import ThreadPoolExecutor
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
    parser.add_argument("--requests", type=int, default=8)
    parser.add_argument("--tokens", type=int, default=512)
    args = parser.parse_args()

    cohort = json.loads(args.cohort.read_text())
    rows = [row for row in cohort["records"] if row["dataset"] == "gsm8k"][: args.requests]
    shots = json.loads(args.fewshot.read_text())["gsm8k"]
    demos = [f"Q: {d['question']}\nA: {d['target']}" for d in shots]
    instruction = "\nPlease reason step by step, and put your final answer in \\boxed{}."
    prompts = ["\n\n".join([*demos, f"Q: {row.get('question') or row.get('prompt', '')}{instruction}\nA:"])
               for row in rows]
    url = f"http://127.0.0.1:{args.port}/v1/completions"

    def ask(prompt):
        payload = {"model": args.target, "prompt": prompt, "max_tokens": args.tokens, "temperature": 0}
        started = time.perf_counter()
        response = requests.post(url, json=payload, timeout=2400)
        response.raise_for_status()
        data = response.json()
        return time.perf_counter() - started, data["usage"]["completion_tokens"]

    ask(prompts[0][:200])  # warm
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.requests) as pool:
        results = list(pool.map(ask, prompts))
    wall = time.perf_counter() - started
    tokens = sum(tokens for _, tokens in results)
    report = dict(kind="sglang-server-concurrent-v1", port=args.port, target=args.target,
                  requests=args.requests, max_tokens=args.tokens, wall_seconds=wall,
                  completion_tokens=tokens, tokens_per_second=tokens / wall,
                  per_request=[dict(seconds=s, tokens=n) for s, n in results])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
