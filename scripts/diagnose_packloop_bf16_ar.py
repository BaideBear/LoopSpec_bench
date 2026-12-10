"""Run an untimed Norm/RoPE ablation against a frozen PackLoop AR failure."""
import argparse
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from bench.common import MODELS, ROOT, digest, git_revision, project_path, read_json, write_json
from bench.recurrent.matrix import sha256_file
from scripts.freeze_packloop_gsm8k import CONCURRENCIES, CONTEXTS, MODEL_KEYS, OUTPUT_TOKENS, SET_SIZE
from scripts.preflight_packloop_gsm8k import load_shared_executor, preflight, verify_preflight
from scripts.run_packloop_gsm8k_hf import load_workload, reference_setup, verify_reference


KIND = "packloop-bf16-ar-numerical-ablation-v1"
VARIANTS = (("native", False, False), ("norm", True, False),
            ("rope", False, True), ("norm+rope", True, True))


def read_bound(path, checksum):
    from hashlib import sha256

    from bench.common import decode_json_bytes

    raw = path.read_bytes()
    if sha256(raw).hexdigest() != checksum:
        raise ValueError(f"Artifact SHA-256 differs: {path}")
    return decode_json_bytes(path, raw)


def checkpoint_rotary(path, native, device, context):
    import torch
    from torch import nn

    raw = read_json(path / "config.json")
    parameters = raw.get("rope_parameters") or raw.get("rope_scaling") or {}
    if (set(parameters) - {"rope_type", "type", "rope_theta"}
            or parameters.get("rope_type", parameters.get("type", "default")) != "default"
            or parameters.get("rope_theta", raw.get("rope_theta")) != native.base
            or native.rotary_dim != native.head_size or not native.is_neox_style):
        raise ValueError("Expected unscaled full-head NeoX RoPE")

    class CheckpointRotary(nn.Module):
        def __init__(self):
            super().__init__()
            self.dim = native.head_size
            inv = 1.0 / (native.base ** (torch.arange(0, self.dim, 2, dtype=torch.float32) / self.dim))
            angles = torch.arange(context, dtype=torch.float32, device=device)[:, None] * inv.to(device)
            self.register_buffer("cos", angles.cos().to(torch.bfloat16))
            self.register_buffer("sin", angles.sin().to(torch.bfloat16))

        def forward(self, positions, query, key, offsets=None, fused_set_kv_buffer_arg=None):
            if fused_set_kv_buffer_arg is not None or query.dtype != self.cos.dtype or key.dtype != self.cos.dtype:
                raise ValueError("Expected BF16 Q/K and an unfused KV write")
            positions = positions if offsets is None else positions + offsets
            cos, sin = (table.index_select(0, positions.flatten())[:, None, :] for table in (self.cos, self.sin))

            def rotate(value):
                a, b = value.reshape(positions.numel(), -1, self.dim).chunk(2, dim=-1)
                return torch.cat((a * cos + (-b) * sin, b * cos + a * sin), dim=-1).reshape_as(value)

            return rotate(query), rotate(key)

    return CheckpointRotary()


def compare_variant(label, result, archive):
    if digest(result["queue"]) != digest(archive["queue"]):
        raise ValueError("Ablation changed the original queue admission or batching")
    before = archive["requests"]
    after = result["requests"]
    if label == "native" and after != before:
        raise ValueError("Native control did not reproduce all archived outputs")
    changes = dict(restored=[], regressed=[], remaining=[])
    for old, new in zip(before, after, strict=True):
        if (old["request_id"], old["input_sha256"], old["hf_output_sha256"]) != (
            new["request_id"], new["input_sha256"], new["hf_output_sha256"],
        ):
            raise ValueError("Ablation changed the frozen request or HF target")
        a, b = (row["first_hf_difference"] for row in (old, new))
        if a is not None or b is not None:
            key = "remaining" if a is not None and b is not None else "restored" if b is None else "regressed"
            changes[key].append(new["request_id"])
    return changes


def run_variants(executor, model_path, archive, requests, expected):
    import torch
    from sglang.srt.layers.layernorm import RMSNorm

    blocks = executor.model.recurrent_executor.blocks
    attention = [block.self_attn for block in blocks]
    norms = [module for module in executor.model.modules() if isinstance(module, RMSNorm)]
    rotaries = [layer.rotary_emb for layer in attention]
    if (not rotaries or not norms or any(type(n) is not RMSNorm or n.weight.dtype != torch.bfloat16
                                       or n.cast_x_before_out_mul for n in norms)
            or len({(r.base, r.rotary_dim, r.head_size, r.is_neox_style) for r in rotaries}) != 1):
        raise ValueError("Unexpected native BF16 geometry or an already modified norm")
    variants = {}
    for label, norm, rope in VARIANTS:
        calls = {"norm": 0, "rope": 0}

        def record(kind):
            def observe(*_):
                calls[kind] += 1
            return observe

        with ExitStack() as edits:
            if norm:
                for module in norms:
                    edits.enter_context(patch.object(module, "cast_x_before_out_mul", True))
                    edits.callback(module.register_forward_hook(record("norm")).remove)
            if rope:
                replacement = checkpoint_rotary(model_path, rotaries[0], executor.device,
                                                archive["setup"]["context"] + OUTPUT_TOKENS)
                edits.callback(replacement.register_forward_hook(record("rope")).remove)
                for layer in attention:
                    edits.enter_context(patch.object(layer, "rotary_emb", replacement))
            result = preflight(executor, requests, expected, archive["concurrency"])
        if (bool(calls["norm"]), bool(calls["rope"])) != (norm, rope):
            raise ValueError("A selected arithmetic replacement was not executed")
        evidence = archive | result
        verify_preflight(evidence, archive["setup"], requests, expected, archive["concurrency"],
                         archive["reference_sha256"])
        variants[label] = dict(**result, intervention_calls=calls, changes=compare_variant(label, result, archive))
        print(f"{label}: {result['hf_exact_requests']}/{len(requests)} HF-exact", flush=True)
    return variants


def load_diagnostic(args):
    archive = read_bound(args.archive, args.archive_sha256)
    reference = read_bound(args.reference, args.reference_sha256)
    manifest, requests = load_workload(args.assets, args.cohort, args.cohort_sha256, args.model,
                                       args.context, args.sample_set)
    requests = requests[:args.limit]
    setup = reference_setup(args.model, manifest, args.context, args.sample_set, args.cohort_sha256, requests)
    expected = verify_reference(reference, setup, requests, allow_diagnostic=args.limit is not None)
    if verify_preflight(archive, setup, requests, expected, args.concurrency, args.reference_sha256):
        raise ValueError("Expected an archived numerical failure to diagnose")
    return archive, manifest, requests, setup, expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("assets", "cohort", "reference", "archive"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    for arg in ("cohort", "reference", "archive"):
        parser.add_argument(f"--{arg}-sha256", required=True)
    parser.add_argument("--model", choices=MODEL_KEYS, required=True)
    parser.add_argument("--context", type=int, choices=CONTEXTS, required=True)
    parser.add_argument("--sample-set", type=int, required=True)
    parser.add_argument("--concurrency", type=int, choices=CONCURRENCIES, required=True)
    parser.add_argument("--limit", type=int, choices=range(1, SET_SIZE),
                        help="Replay an archived diagnostic queue prefix, never a formal timing input")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify-only", action="store_true")
    mode.add_argument("--output", type=project_path)
    args = parser.parse_args()
    if (args.output is not None and args.output.exists()) or args.concurrency > (args.limit or SET_SIZE):
        parser.error("Choose a new output and a concurrency that fits the archived queue")
    archive, manifest, requests, setup, expected = load_diagnostic(args)
    if args.verify_only:
        print(f"Verified archived mismatch: {archive['hf_exact_requests']}/{len(requests)} HF-exact")
        return

    import torch

    from bench.recurrent.packloop_calibrate import engine_identity

    if (torch.cuda.device_count() != 1
            or str(torch.cuda.get_device_properties(0).uuid) != archive["identity"]["gpu_uuid"]):
        raise ValueError("Pin the original physical GPU used for the archive")
    model_path = args.assets / "models" / MODELS[args.model]
    executor, arena = load_shared_executor(model_path, args.context, args.concurrency)
    identity = engine_identity(executor, args.model, manifest["manifest_sha256"], None)
    if identity != archive["identity"] or arena != archive["arena"]:
        raise ValueError("The live engine or KV arena differs from the native archive")
    with torch.inference_mode():
        variants = run_variants(executor, model_path, archive, requests, expected)
    write_json(args.output, dict(schema_version=1, kind=KIND, diagnostic_only=True, setup=setup,
                                 identity=identity, arena=arena, concurrency=args.concurrency, variants=variants,
                                 git_commit=git_revision(ROOT), driver_sha256=sha256_file(Path(__file__)),
                                 archive_sha256=args.archive_sha256, reference_sha256=args.reference_sha256))


if __name__ == "__main__":
    main()
