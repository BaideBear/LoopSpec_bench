"""Capture per-position, per-depth top-k trajectory of greedy Huginn decoding.

This is a read-only probe: it generates its own greedy trajectory and records
the readout distribution at selected recurrent depths.  It does not time,
score, or alter the committed path.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time
from types import MethodType

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.common import digest, read_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--samples-per-dataset", type=int, default=8)
    parser.add_argument("--positions", type=int, default=64)
    parser.add_argument("--topk", type=int, default=8)
    parser.add_argument("--depths", default="4,8,16,24,32")
    args = parser.parse_args()

    depths = tuple(int(v) for v in args.depths.split(","))
    assert depths and depths[-1] == 32 and all(0 < d < 32 for d in depths[:-1])
    output = Path(args.output)
    assert output.is_absolute()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "positions.jsonl.gz").exists():
        raise FileExistsError("Choose a fresh probe directory")

    import torch
    from bench.depth_probe import DenseTargetCache
    from bench.huginn_state import state_bank

    cohort_path = Path(args.cohort)
    cohort = read_json(cohort_path)
    picked = []
    for dataset in ("gsm8k", "math500", "humaneval"):
        records = [r for r in cohort["records"] if r["dataset"] == dataset]
        assert len(records) >= args.samples_per_dataset, (dataset, len(records))
        picked.extend(records[: args.samples_per_dataset])

    job = dict(read_json(ROOT / "configs/latency_huginn.json"),
               model="huginn-3.5b", max_context_tokens=2048)
    model_path = Path(args.model_path)
    manifest = read_json(model_path / "benchmark_manifest.json")
    assert manifest["weights_verified"]
    # The released Huginn remote code declares the legacy list form of
    # _tied_weights_keys, while this transformers release expects a mapping.
    from transformers.modeling_utils import PreTrainedModel
    original_expand = PreTrainedModel.get_expanded_tied_weights_keys

    def patched_expand(self, all_submodels=False):
        tied = getattr(self, "_tied_weights_keys", None)
        if isinstance(tied, list):
            self._tied_weights_keys = {
                key: "transformer.wte.weight" if key == "lm_head.weight" else key
                for key in tied
            }
        return original_expand(self, all_submodels=all_submodels)

    PreTrainedModel.get_expanded_tied_weights_keys = patched_expand
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path), trust_remote_code=True,
        torch_dtype=getattr(torch, job.get("dtype", "bfloat16")),
        attn_implementation="eager",
    ).cuda().eval()
    config = model.config
    initial_bank = state_bank(
        job["max_context_tokens"], config.n_embd, config.init_values["std"],
        model.emb_scale, job["seed"], "cuda", model.dtype,
    )
    assert len(model.transformer.coda) >= 1

    status = dict(
        status="running",
        kind="huginn-trajectory-topk-v1",
        datasets={d: args.samples_per_dataset for d in ("gsm8k", "math500", "humaneval")},
        positions=args.positions,
        depths=list(depths),
        topk=args.topk,
        dtype=str(model.dtype),
        gpu=torch.cuda.get_device_name(),
        seed=job["seed"],
        model_manifest_sha256=manifest["manifest_sha256"],
        cohort_sha256=hashlib.sha256(cohort_path.read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        torch_version=torch.__version__,
    )
    def save_status():
        (output / "status.json").write_text(json.dumps(status, indent=1) + "\n")

    save_status()

    capture = {"enabled": False, "states": {}}
    original_core = model.core_block_forward

    def core_forward(this, *a, **kw):
        result = original_core(*a, **kw)
        step = int(a[6] if len(a) > 6 else kw["current_step"]) + 1
        if capture["enabled"] and step in capture["depths"]:
            capture["states"][step] = result[0].clone()
        return result

    model.core_block_forward = MethodType(core_forward, model)
    capture["depths"] = set(depths)

    def forward(ids, position, cache, steps):
        return model(
            input_ids=ids,
            num_steps=steps,
            use_cache=True,
            past_key_values=cache,
            input_states=initial_bank[:, position: position + ids.shape[1]].clone(),
            cache_position=torch.arange(position, position + ids.shape[1], device="cuda"),
        )

    def topk_logits(logits):
        logprobs = torch.log_softmax(logits, dim=-1)
        values, indices = torch.topk(logprobs, k=args.topk)
        probs = values.exp()
        entropy = float(-(probs * values).sum())
        return dict(
            ids=[int(v) for v in indices],
            logprobs=[round(float(v), 6) for v in values],
            entropy=round(entropy, 6),
            margin=round(float(values[0] - values[1]), 6),
        )

    def readout(hidden, position, cache):
        x = model.transformer.ln_f(hidden)
        freqs = model.freqs_cis[:, position: position + 1]
        for i, block in enumerate(model.transformer.coda):
            x = block(x, freqs, torch.tensor(-i - 1), past_key_values=cache)
        x = model.transformer.ln_f(x)
        return topk_logits(model.lm_head(x).float()[0, -1])

    controls = dict(prefill_positions=0, evaluated_positions=0, final_topk_mismatches=0)
    started = time.time()
    try:
        with torch.inference_mode(), gzip.open(output / "positions.jsonl.gz", "wt") as stream:
            for sample in picked:
                ids = sample["input_ids_by_model"]["huginn-3.5b"]
                input_sha = sample["input_sha256_by_model"]["huginn-3.5b"]
                assert digest(ids) == input_sha
                tensor = torch.tensor([ids], device="cuda")
                length = tensor.shape[1]
                assert length + args.positions <= job["max_context_tokens"], (length, args.positions)
                cache = DenseTargetCache()
                capture["enabled"] = False
                prefill = forward(tensor, 0, cache, 32)
                controls["prefill_positions"] += 1
                previous = int(prefill.logits[0, -1].argmax())
                for offset in range(args.positions):
                    position = length + offset
                    current = previous
                    one = torch.tensor([[current]], device="cuda")
                    capture.update(enabled=True, states={})
                    target = forward(one, position, cache, 32)
                    prediction = int(target.logits[0, -1].argmax())
                    states = dict(capture["states"])
                    capture.update(enabled=False, states={})
                    assert set(states) == set(depths), (sorted(states), depths)
                    per_depth = {str(d): readout(states[d], position, cache)
                                 for d in depths if d < 32}
                    per_depth["32"] = topk_logits(target.logits[0, -1].float())
                    controls["final_topk_mismatches"] += int(per_depth["32"]["ids"][0] != prediction)
                    controls["evaluated_positions"] += 1
                    record = dict(
                        model="huginn-3.5b",
                        dataset=sample["dataset"],
                        sample_id=sample["id"],
                        offset=offset,
                        absolute_position=position,
                        prompt_length=length,
                        current_input_token=current,
                        target_token=prediction,
                        input_sha256=input_sha,
                        depths=per_depth,
                    )
                    stream.write(json.dumps(record, separators=(",", ":")) + "\n")
                    previous = prediction
                del cache
                torch.cuda.empty_cache()
                print(sample["id"], "done", flush=True)
        status.update(
            status="ok",
            evaluated_positions=controls["evaluated_positions"],
            controls=controls,
            elapsed_seconds=round(time.time() - started, 1),
        )
    except Exception:
        import traceback
        status.update(status="failed", traceback=traceback.format_exc(), controls=controls,
                      elapsed_seconds=round(time.time() - started, 1))
        raise
    finally:
        save_status()
        model.core_block_forward = original_core


if __name__ == "__main__":
    main()
