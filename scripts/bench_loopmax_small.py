"""Small fixed-prompt AR vs LoopMax check on the pinned Huginn target."""
import argparse
import json
from pathlib import Path
import time

from loopmax.evaluation.tasks import INSTRUCTION, _fewshot
from loopmax.inference import LoopMax
from loopmax.inference.generate import generate_ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--cohort", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--samples", type=int, default=6)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()

    cohort = json.loads(Path(args.cohort).read_text())
    rows = [row for row in cohort["records"] if row["dataset"] == "gsm8k"][: args.samples]
    shots = _fewshot()["gsm8k"]
    demos = [f"Q: {d['question']}\nA: {d['target']}" for d in shots]
    prompts = ["\n\n".join([*demos, f"Q: {row.get('question') or row.get('prompt', '')}{INSTRUCTION}\nA:"])
               for row in rows]

    engine = LoopMax.from_pretrained(checkpoint=args.checkpoint, model_path=args.model_path)
    ids = [engine.tokenizer.encode(prompt, add_special_tokens=False) for prompt in prompts]
    eos = engine.eos_token_ids

    # Warm both paths without recording them.
    for speculative in (False, True):
        generate_ids(engine.decoder, ids[0], max_new_tokens=16, eos_token_ids=eos,
                     temperature=0.0, top_p=0.7, seed=1234, speculative=speculative)

    report = {"kind": "loopmax-small-v1", "samples": len(ids), "tokens": args.tokens,
              "prompts": [row["id"] for row in rows], "runs": []}
    for repeat in range(args.repeats):
        run = {}
        for speculative in (False, True):
            method = "loopmax" if speculative else "ar"
            tokens = rounds = 0
            seconds = 0.0
            started = time.perf_counter()
            for index, prompt_ids in enumerate(ids):
                out = generate_ids(engine.decoder, prompt_ids, max_new_tokens=args.tokens,
                                   eos_token_ids=eos, temperature=0.0, top_p=0.7,
                                   seed=1234 + index + repeat * 100, speculative=speculative)
                tokens += len(out.token_ids) - 1
                rounds += out.verification_rounds
                seconds += out.decode_seconds
            run[method] = {"decode_tokens": tokens, "decode_seconds": seconds,
                           "tokens_per_second": tokens / seconds,
                           "verification_rounds": rounds,
                           "tau": tokens / rounds if rounds else None,
                           "wall_seconds": time.perf_counter() - started}
        run["speedup"] = run["loopmax"]["tokens_per_second"] / run["ar"]["tokens_per_second"]
        run["repeat"] = repeat
        report["runs"].append(run)
        print(json.dumps(run, indent=2), flush=True)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
