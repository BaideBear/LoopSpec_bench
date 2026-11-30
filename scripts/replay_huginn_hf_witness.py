"""Untimed HF Huginn logits at one sealed shared-AR causal prefix."""
import argparse
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import socket
import subprocess
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.common import MODELS, ROOT, UPSTREAM, decode_json_bytes, digest, git_revision, project_path, read_json, write_json
from bench.recurrent.a800_summary import load_cell
from bench.recurrent.matrix import CONFIG, sha256_file
from scripts.replay_huginn_drift import gpu_uuid, plan_witness
from scripts.run_shared_a800_cell import verify_preflight_upstream


def verify_reference_checkout():
    """Check the WaveFront compatibility hook before an HF replay takes CUDA."""
    path = UPSTREAM["wfd"]
    relative = str(path.relative_to(ROOT))
    entry = subprocess.check_output(["git", "-C", str(ROOT), "ls-tree", "HEAD", "--", relative],
                                    text=True).split()
    if len(entry) != 4 or entry[:2] != ["160000", "commit"] or entry[3] != relative:
        raise ValueError("Missing committed WaveFront gitlink for the Huginn HF replay")
    pin = entry[2]
    if not path.is_dir() or not (path / ".git").exists():
        raise ValueError(f"Missing WaveFront compatibility checkout ({pin})")
    current_root = Path(subprocess.check_output(["git", "-C", str(path), "rev-parse", "--show-toplevel"],
                                                text=True).strip()).resolve()
    if (current_root != path.resolve() or git_revision(path) != pin
            or subprocess.check_output(["git", "-C", str(path), "status", "--porcelain"], text=True).strip()):
        raise ValueError(f"Use the clean, pinned WaveFront compatibility checkout ({pin})")
    return pin


def replay_forced_prefix(reference, prompt, frozen, difference):
    """Keep the causal cache path; force only inputs before the target readout."""
    import torch

    index = difference["index"]
    prefix = tuple(prompt) + tuple(frozen[:index])
    if (not 0 <= index < len(frozen) or (len(prefix), digest(prefix), frozen[index]) !=
            (difference["prefix_tokens"], difference["prefix_sha256"], difference["expected"])):
        raise ValueError("Frozen data does not reproduce the witnessed prefix")
    observed, logits_record = [], {}

    def choose(logits, step):
        if (step != len(observed) or step > index or logits.ndim != 2 or len(logits) != 1
                or not bool(logits.isfinite().all())):
            raise ValueError("Unexpected HF single-request readout")
        selected = logits.argmax(-1)
        observed.append(int(selected))
        if step < index:
            return torch.full_like(selected, frozen[step])
        logits_record["hf_logits"] = logits[0].detach().cpu().contiguous()
        return selected

    with torch.inference_mode():
        result = reference.generate(prompt, budget=index + 1, choose_token=choose)
    [tokens] = result["token_ids"]
    if (len(observed) != index + 1 or tuple(tokens) != (*frozen[:index], observed[-1])
            or "hf_logits" not in logits_record):
        raise ValueError("HF did not follow the frozen prefix and select the actual last token")
    logits = logits_record["hf_logits"]
    actual, expected = difference["actual"], difference["expected"]
    if not 0 <= min(actual, expected) <= max(actual, expected) < len(logits):
        raise ValueError("Witness token falls outside HF vocabulary logits")
    return dict(
        forced_prefix_sha256=digest(prefix), forced_generated_tokens=index,
        hf_argmax=observed[-1], matches_frozen=observed[-1] == expected, matches_shared=observed[-1] == actual,
        first_natural_disagreement=next((i for i, x in enumerate(observed[:index]) if x != frozen[i]), None),
        shared_minus_frozen_logit=float(logits[actual].float() - logits[expected].float()),
    ), logits_record


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, required=True)
    cli.add_argument("--timing", type=Path, required=True)
    cli.add_argument("--witness-id", required=True)
    cli.add_argument("--replay-gpu-uuid", help="Explicit alternate same-SKU A800 for diagnosis only")
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan-only", type=project_path)
    mode.add_argument("--output", type=project_path)
    args = cli.parse_args()
    output = args.output or args.plan_only
    sidecar = output.with_suffix(".logits.safetensors")
    if output.exists() or (args.output and sidecar.exists()):
        cli.error("Choose a new diagnostic output path")
    raw = args.timing.read_bytes()
    timing = decode_json_bytes(args.timing, raw)
    setup, config = timing["setup"], read_json(CONFIG)
    if (setup["workload"], setup["batch"]) != ("historical", 1):
        cli.error("The independent HF witness requires historical B=1")
    try:
        wfd_commit = verify_reference_checkout()
        verify_preflight_upstream(setup["git_commit"], {"wfd": wfd_commit})
    except (ValueError, subprocess.CalledProcessError) as error:
        cli.error(str(error))
    cases, records = load_cell(config, setup, args.assets, None)
    plan = plan_witness(timing, sha256(raw).hexdigest(), cases, records, config, witness_id=args.witness_id)
    if args.plan_only:
        write_json(output, plan)
        return

    import torch
    from safetensors.torch import save
    from bench.worker import ReferenceRuntime

    runtime = {pkg: version(pkg) for pkg in ("torch", "transformers")}
    if (socket.gethostname() != setup["host"] or
            any(value != setup["runtime"][pkg] for pkg, value in runtime.items()) or torch.cuda.device_count() != 1):
        raise ValueError("Use the archived host and Torch/Transformers versions with one visible A800")
    device = torch.cuda.get_device_properties(0)
    card = gpu_uuid(device.uuid)
    if (card, device.name) != (gpu_uuid(args.replay_gpu_uuid or setup["gpu_uuid"]), setup["gpu"]):
        raise ValueError("Pin the archived or explicitly selected equivalent A800")
    model_path = args.assets / "models" / MODELS[setup["model"]]
    manifest = read_json(model_path / "benchmark_manifest.json")
    if manifest["weights_verified"] is not True or manifest["manifest_sha256"] != setup["model_manifest_sha256"]:
        raise ValueError("HF checkpoint differs from the witnessed experiment")
    reference = ReferenceRuntime(dict(model=setup["model"], dtype=setup["dtype"], seed=setup["seed"],
                                      max_context_tokens=setup["context"], total_depth=setup["target_depth"]), model_path)
    [sample] = plan["samples"]
    report, tensors = replay_forced_prefix(reference, *records[sample], plan["difference"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with sidecar.open("xb") as stream:
        stream.write(save(tensors))
    write_json(output, dict(kind="huginn_hf_frozen_prefix_witness", schema_version=1, diagnostic_only=True,
                            causally_attributed=False, plan=plan, runtime=runtime, cuda=torch.version.cuda,
                            replay_gpu_uuid=card, wfd_commit=wfd_commit,
                            logits_sha256=sha256_file(sidecar), **report))


if __name__ == "__main__":
    main()
