"""Inspect one observed divergence on an idle GPU; never used for performance timings."""
import json
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
import torch
from transformers import DynamicCache
from bench.common import read_json, write_json
from bench.worker import ReferenceRuntime, WfdRuntime


def describe(logits, tokens):
    values = logits.detach().float().cpu().flatten()
    top_values, top_indices = values.topk(5)
    return {"argmax": int(values.argmax()), "top_two_margin": float(top_values[0] - top_values[1]),
            "tracked_logits": {str(token): float(values[token]) for token in tokens},
            "top_five": [{"token": int(token), "logit": float(value)}
                         for token, value in zip(top_indices, top_values)]}


def main():
    directory = root / "results/a800_20261125/full/main"
    identity = "wfd_ouro-1.4b_d2_b1_greedy"
    status = read_json(directory / (identity + ".status.json"))
    if status["status"] != "ok":
        raise RuntimeError("Diagnostic requires a completed native job")
    job = status["job"]
    records = [json.loads(line) for line in Path(job["output"]).read_text().splitlines()]
    selected = [r for r in records if r["sample_id"] == "math500:3" and r["repeat"] == 0]
    ar = next(r for r in selected if r["baseline"])
    speculative = next(r for r in selected if not r["baseline"])
    expected, actual = ar["token_ids"][0], speculative["token_ids"][0]
    index = next(i for i, (a, b) in enumerate(zip(expected, actual)) if a != b)
    tracked = [expected[index], actual[index]]
    focus_position = len(ar["input_ids"]) + index
    model_path = root / "models/Ouro-1.4B"

    reference = ReferenceRuntime(job, model_path)
    inputs = torch.tensor([ar["input_ids"]], device="cuda")
    cache = DynamicCache()
    with torch.inference_mode():
        for position in range(index + 1):
            result = reference.model(input_ids=inputs, past_key_values=cache, use_cache=True,
                                     exit_at_step=3, logits_to_keep=1)
            cache = result.past_key_values
            if position < index:
                inputs = torch.tensor([[expected[position]]], device="cuda")
        reference_logits = result.logits[0, -1].float().cpu()

    runtime = WfdRuntime(job, model_path)
    runtime.blocks.max_seq_len = min(job["max_context_tokens"], len(ar["input_ids"]) + job["max_new_tokens"] + 8)
    ar_logits = []

    def sampler(logits, position):
        if position == focus_position:
            ar_logits.append(logits.detach().float().cpu().clone())
        return int(logits.argmax())

    with torch.inference_mode():
        native_ar, _ = runtime.blocks.ar_generate(torch.tensor(ar["input_ids"], device="cuda"),
                                                  job["max_new_tokens"], eos_token_id=None, sampler=sampler)
    captured = []
    original = runtime.blocks._lm_head_logits

    def capture(tokens):
        logits = original(tokens)
        for token, values in zip(tokens, logits):
            if token.position == focus_position - 1 and token.step == 4:
                captured.append(values.detach().float().cpu().clone())
        return logits

    runtime.blocks._lm_head_logits = capture
    try:
        with torch.inference_mode():
            generated = runtime.generate(ar["input_ids"])["token_ids"][0]
    finally:
        runtime.blocks._lm_head_logits = original
    if len(ar_logits) != 1 or not captured:
        raise RuntimeError("Expected full-depth logits were not captured")
    details = {
        "diagnostic_only": True, "job_id": identity, "sample_id": ar["sample_id"],
        "source_run": "full", "wfd_attention": job["wfd_attention"],
        "gpu": torch.cuda.get_device_name(), "model_manifest_sha256": ar["model_manifest_sha256"],
        "output_token_index_zero_based": index, "tracked_tokens": tracked,
        "tracked_text": {str(token): runtime.tokenizer.decode([token]) for token in tracked},
        "native_ar_reproduced": native_ar == expected, "native_speculation_reproduced": generated == actual,
        "reference": describe(reference_logits, tracked), "native_ar": describe(ar_logits[0], tracked),
        "speculative_full_depth_events": [{**describe(values, tracked),
            "max_abs_difference_from_reference": float((values - reference_logits).abs().max())}
            for values in captured],
        "note": "Logit capture adds synchronization. These timings are not benchmark measurements; strict sequence mismatch remains a failure.",
    }
    output = root / "results/a800_20261125/diagnostics/greedy_margin_math500_3.json"
    write_json(output, details)
    print(json.dumps(details, indent=2), flush=True)


if __name__ == "__main__":
    main()
