"""Validate completion-prefix method replay receipts without certifying drift."""
import argparse
from math import isfinite
from pathlib import Path
import re
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.common import digest, project_path, write_json
from bench.recurrent.sampling import SampleDraw
from scripts.audit_specbench_sampler_swap import _sample
from scripts.replay_specbench_hf_sampling import pinned_artifact
from scripts.replay_specbench_shared_sampling import select_method_witnesses
from scripts.run_specbench_hf import add_input_arguments, load_inputs, resolve_input_profile, verify_reference


def _sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def audit_readouts(trace, rid, witness, emitted, known_requests, batch):
    readouts = trace["target_readouts"]
    if (type(trace["emitted"]) is not int or trace["emitted"] != emitted
            or not isinstance(readouts, list) or not readouts):
        raise ValueError(f"Replay did not emit the archived token or lacks target readouts: {rid}")
    draw = SampleDraw(**witness["sample_draw"])
    token_ids = {str(witness["actual"]), str(witness["expected"])}
    matching_hashes = set()
    for row in readouts:
        layout = row["readout_requests"]
        scores = row["token_logits"]
        independent = row["independent_sampler_token"]
        if (not isinstance(layout, list) or any(not isinstance(r, str) for r in layout)
                # LoopFill can read out several tree nodes for one request in the same call.
                or not 1 <= len(set(layout)) <= batch or rid not in layout
                or not set(layout) <= known_requests or not _sha(row["logits_sha256"])
                or not isinstance(scores, dict) or scores.keys() != token_ids
                or any(type(v) not in (float, int) or not isfinite(v) for v in scores.values())
                or type(independent) is not int or independent < 0):
            raise ValueError(f"Malformed target readout: {rid}")
        sampled = _sample(row["sample"], draw)
        if sampled == independent == emitted:
            matching_hashes.add(row["logits_sha256"])
    if trace["emitted_with_expected_draw"] is not bool(matching_hashes):
        raise ValueError(f"Replay sample flag disagrees with the target readouts: {rid}")
    return matching_hashes


def audit_receipt(replay, source, pair, witnesses, *, source_sha, reference_sha, driver_sha):
    if ((replay["kind"], replay["schema_version"], replay["diagnostic_only"], replay["status"]) !=
            ("specbench_method_sampling_replay", 1, True, "ok")
            or replay["shared_report_sha256"] != source_sha or replay["independent_reference_sha256"] != reference_sha
            or not _sha(driver_sha) or replay["driver_sha256"] != driver_sha or replay["setup"] != source["setup"]
            or set(replay["traces"]) != set(witnesses) or not witnesses
            or set(replay["completion_prefix"]) != set(pair["order"])):
        raise ValueError("Expected a pinned diagnostic receipt for the selected completion-prefix replay")
    batch = source["setup"]["batch"]
    known_by_arm = {}
    for arm in pair["order"]:
        order = list(pair["arms"][arm]["turns"])
        selected = set(witnesses)
        for index, rid in enumerate(order, 1):
            selected.discard(rid)
            if not selected:
                break
        else:
            raise ValueError(f"Archived {arm} transcript is missing selected turns")
        completion = replay["completion_prefix"][arm]
        expected = dict(verified_turns=index, last_completed=rid, max_readout_requests=batch,
                        completion_order_sha256=digest(order[:index]))
        if (completion != expected or any(type(completion[key]) is not int
                                          for key in ("verified_turns", "max_readout_requests"))):
            raise ValueError(f"Recorded completion prefix disagrees with archived {arm} order or batch")
        # Readout peers may outlive the final selected completion.
        known_by_arm[arm] = set(order)

    rows = []
    for rid, witness in witnesses.items():
        observed = replay["traces"][rid]
        if observed["witness"] != witness or observed.keys() != {"witness", *pair["order"]}:
            raise ValueError(f"Receipt changed the archived witness: {rid}")
        hashes = {}
        for arm in pair["order"]:
            emitted = pair["output_token_ids"][arm][rid][witness["index"]]
            hashes[arm] = audit_readouts(observed[arm], rid, witness, emitted, known_by_arm[arm], batch)
        if not all(hashes.values()):
            result = "emission_not_explained_by_captured_readouts"
        elif hashes["ar"] & hashes["loopfill"]:
            result = "conflicting_readout_hashes"
        else:
            result = "different_recorded_logits"
        rows.append(dict(witness=witness, result=result,
                         matching_readout_hashes={arm: sorted(values) for arm, values in hashes.items()}))
    return dict(kind="specbench_method_replay_audit", schema_version=1, diagnostic_only=True,
                kernel_attributed=False, algorithm_equivalence_established=False, batch=batch,
                shared_report_sha256=source_sha, independent_reference_sha256=reference_sha,
                replay_driver_sha256=driver_sha, completion_prefix=replay["completion_prefix"], results=rows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    add_input_arguments(cli)
    inputs = ("hf_reference", "shared_report", "replay")
    for name in inputs:
        flag = name.replace("_", "-")
        cli.add_argument(f"--{flag}", type=Path, required=True)
        cli.add_argument(f"--{flag}-sha256", required=True)
    cli.add_argument("--replay-driver-sha256", required=True)
    cli.add_argument("--request-id", nargs="+", required=True)
    cli.add_argument("--output", type=project_path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Choose a new audit output")
    try:
        resolve_input_profile(args)
        _, turns, requests, setup = load_inputs(args)
        reference, source, replay = (
            pinned_artifact(getattr(args, name), getattr(args, name + "_sha256")) for name in inputs
        )
        verify_reference(reference, setup, turns, requests)
        pair, witnesses = select_method_witnesses(
            source, reference, args.hf_reference_sha256, turns, requests, args.request_id, 0,
        )
        report = audit_receipt(replay, source, pair, witnesses, source_sha=args.shared_report_sha256,
                               reference_sha=args.hf_reference_sha256, driver_sha=args.replay_driver_sha256)
        write_json(args.output, dict(report, replay_sha256=args.replay_sha256))
    except (KeyError, OSError, TypeError, ValueError) as error:
        cli.exit(2, f"Method replay audit rejected an artifact: {error}\n")


if __name__ == "__main__":
    main()
