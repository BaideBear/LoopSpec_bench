"""Audit same-prefix sampler-swap receipts without attributing a model kernel."""
import argparse
from math import isfinite, isclose
from pathlib import Path

from bench.common import project_path, write_json
from bench.recurrent.sampling import FIXED_CDF_PROTOCOL
from scripts.replay_specbench_hf_sampling import pinned_artifact, replay_cases, select_case_ids
from scripts.run_specbench_hf import add_input_arguments, load_inputs, resolve_input_profile, verify_reference


def _bounds(row, total):
    lower, upper = row["lower_mass"], row["upper_mass"]
    if (any(type(v) not in (int, float) or not isfinite(v) for v in (lower, upper, total))
            or not 0 <= lower <= upper <= total or total <= 0
            or type(row["token"]) is not int or row["token"] < 0):
        raise ValueError("Invalid replay CDF bounds or token")
    return lower, upper


def _sample(row, draw):
    total, cut = row["total_mass"], row["target_mass"]
    low, high = _bounds(row, total)
    if draw.protocol == FIXED_CDF_PROTOCOL:
        u24 = draw.uniform * (1 << 24)
        correct_cut = (0 <= u24 < (1 << 24) and u24 == int(u24)
                       and all(type(value) is int for value in (cut, low, high, total))
                       and total < (1 << 63) and cut == ((total * int(u24)) >> 24))
    else:
        correct_cut = (type(cut) in (int, float)
                       and isclose(cut / total, draw.uniform, abs_tol=2**-23, rel_tol=0))
    if ((row["temperature"], row["uniform"]) != (draw.temperature, draw.uniform)
            or not correct_cut or not (low <= cut < high)):
        raise ValueError("Replay sample does not use the archived draw and half-open CDF interval")
    return row["token"]


def audit_trace(case, shared, hf, batch):
    request, expected, shared_token, prefix, archived = case
    hf_token, index = expected[-1], len(expected) - 1
    draw = request.sampling.draw(index)
    if ((shared["index"], hf["index"], shared["prefix_sha256"], hf["prefix_sha256"]) != (index, index, prefix, prefix)
            or (hf["temperature"], hf["uniform"]) != (draw.temperature, draw.uniform)
            or hf["original_shared"] != archived
            or _sample(shared["sample"], draw) != shared_token or shared["hf_token"] != hf_token):
        raise ValueError("Sampler swap does not match the archived prefix, draw or divergent tokens")
    if archived is not None and any(shared[k] != v for k, v in archived.items()):
        raise ValueError("Shared replay changed previously archived sampler evidence")
    readout = shared["readout_requests"]
    if (not isinstance(readout, list) or any(not isinstance(rid, str) or not rid for rid in readout)
            or not 1 <= len(readout) == len(set(readout)) <= batch or request.request_id not in readout):
        raise ValueError("Shared replay does not record the request in its readout batch")
    if any(type(shared[k]) not in (int, float) or not isfinite(shared[k])
           for k in ("selected_logit", "hf_token_logit")):
        raise ValueError("Invalid shared token logits")

    original = hf["hf_logits_intervals"]
    if set(original) != {"hf_token", "shared_token"}:
        raise ValueError("Missing both HF CDF intervals")
    total, cut = hf["hf_total_mass"], hf["hf_target_mass"]
    if not all(type(row["logit"]) in (int, float) and isfinite(row["logit"]) for row in original.values()):
        raise ValueError("Invalid HF token logits")
    if (_sample(dict(original["hf_token"], total_mass=total, target_mass=cut,
                     temperature=draw.temperature, uniform=draw.uniform), draw) != hf_token
            or original["shared_token"]["token"] != shared_token):
        raise ValueError("HF replay did not select the archived HF token")
    low, high = _bounds(original["shared_token"], total)
    if low <= cut < high:
        raise ValueError("Different HF tokens claim the same CDF draw")
    swaps = hf["shared_sampler_on_replicated_hf_logits"]
    if set(swaps) != {str(b) for b in (1, batch)}:
        raise ValueError("Missing single-row or replicated sampler swap")
    shared_on_hf = {width: _sample(sample, draw) for width, sample in sorted(swaps.items(), key=lambda p: int(p[0]))}
    independent_on_shared = shared["independent_sampler_on_shared_logits"]
    if type(independent_on_shared) is not int or independent_on_shared < 0:
        raise ValueError("Invalid independent sampler result on shared logits")
    follows_logits = independent_on_shared == shared_token and set(shared_on_hf.values()) == {hf_token}
    return dict(request_id=request.request_id, index=index, prefix_sha256=prefix, uniform=draw.uniform,
                result="follows_logits_source" if follows_logits else "sampler_sensitive",
                shared_token=shared_token, hf_token=hf_token, readout_requests=readout,
                independent_sampler_on_shared_logits=independent_on_shared, shared_sampler_on_hf_logits=shared_on_hf,
                shared_upper_distance=(shared["sample"]["upper_mass"] - shared["sample"]["target_mass"])
                / shared["sample"]["total_mass"], hf_shared_token_upper_distance=(high - cut) / total)


def audit(source, reference, shared, hf, cases, *, source_sha, reference_sha):
    for report, kind, field in (
        (shared, "specbench_shared_ar_sampling_replay", "independent_reference_sha256"),
        (hf, "specbench_hf_sampling_replay", "hf_reference_sha256"),
    ):
        if ((report["schema_version"], report["kind"], report["status"], report["diagnostic_only"]) !=
                (1, kind, "ok", True) or report["shared_report_sha256"] != source_sha
                or report[field] != reference_sha):
            raise ValueError("Expected pinned diagnostic sampler swap receipts from the same source")
    if (shared["setup"] != source["setup"] or hf["setup"] != reference["setup"]
            or hf["hf_execution"] != reference["execution"]):
        raise ValueError("Sampler swaps did not use the archived runtime setups")
    if not shared["traces"] or shared["traces"].keys() != hf["traces"].keys():
        raise ValueError("Shared and HF swap receipts must cover the same witness subset")
    selected = select_case_ids(cases, list(shared["traces"]))
    return dict(kind="specbench_sampler_swap_audit", schema_version=1, diagnostic_only=True,
                shared_report_sha256=source_sha, independent_reference_sha256=reference_sha,
                eligible_witnesses=len(cases), archived_kernel_attributions=0,
                results=[audit_trace(case, shared["traces"][case[0].request_id], hf["traces"][case[0].request_id],
                                     source["setup"]["batch"]) for case in selected])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    add_input_arguments(cli)
    inputs = ("hf_reference", "shared_report", "shared_replay", "hf_replay")
    for name in inputs:
        flag = name.replace("_", "-")
        cli.add_argument(f"--{flag}", type=Path, required=True)
        cli.add_argument(f"--{flag}-sha256", required=True)
    cli.add_argument("--output", type=project_path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Choose a new audit output")
    try:
        resolve_input_profile(args)
        _, turns, requests, setup = load_inputs(args)
        reference, source, shared, hf = (
            pinned_artifact(getattr(args, name), getattr(args, name + "_sha256")) for name in inputs
        )
        verify_reference(reference, setup, turns, requests)
        cases = replay_cases(source, reference, args.hf_reference_sha256, turns, requests, hf["shared_repeat"])
        report = audit(source, reference, shared, hf, cases,
                       source_sha=args.shared_report_sha256, reference_sha=args.hf_reference_sha256)
        write_json(args.output, dict(report, shared_replay_sha256=args.shared_replay_sha256,
                                     hf_replay_sha256=args.hf_replay_sha256))
    except (KeyError, OSError, TypeError, ValueError) as error:
        cli.exit(2, f"Sampler swap audit rejected an artifact: {error}\n")


if __name__ == "__main__":
    main()
