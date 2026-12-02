"""Validate completion-prefix method replay receipts without certifying drift."""
import argparse
from math import isfinite
from pathlib import Path
import re
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.common import digest, project_path, write_json
from bench.recurrent.sampling import FIXED_CDF_PROTOCOL, SAMPLING_PROTOCOL, SampleDraw
from scripts.audit_specbench_drift import select_input_only_witnesses
from scripts.audit_specbench_sampler_swap import _sample
from scripts.replay_specbench_hf_sampling import pinned_artifact
from scripts.replay_specbench_shared_sampling import select_method_witnesses
from scripts.run_specbench_hf import add_input_arguments, load_inputs, resolve_input_profile, verify_reference


def _sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _validate_boundary(boundary, readout_count):
    if (set(boundary) != {"recurrent_rows", "hidden_in", "hidden_out", "kv"}
            or type(boundary["recurrent_rows"]) is not int or boundary["recurrent_rows"] < readout_count
            or not all(_sha(boundary[k]) for k in ("hidden_in", "hidden_out"))
            or not isinstance(boundary["kv"], list) or not boundary["kv"]):
        raise ValueError("Invalid recurrent tensor boundary")
    layers = []
    for row in boundary["kv"]:
        if (row.keys() != {"layer", "history", "current"} or type(row["layer"]) is not int or row["layer"] < 0
                or any(not isinstance(row[k], list) or len(row[k]) != 2 or not all(map(_sha, row[k]))
                       for k in ("history", "current"))):
            raise ValueError("Invalid recurrent KV fingerprints")
        layers.append(row["layer"])
    if len(set(layers)) != len(layers):
        raise ValueError("Repeated recurrent KV layer")


def compare_boundaries(left, right):
    ar, spec = (row["lane"]["boundary"] for row in (left, right))
    history, current = [], []
    for a, b in zip(ar["kv"], spec["kv"], strict=True):
        if a["layer"] != b["layer"]:
            raise ValueError("Recurrent KV layer order differs across arms")
        if a["history"] != b["history"]:
            history.append(a["layer"])
        if a["current"] != b["current"]:
            current.append(a["layer"])
    input_equal = ar["hidden_in"] == spec["hidden_in"]
    output_equal = ar["hidden_out"] == spec["hidden_out"]
    logits_equal = left["logits_sha256"] == right["logits_sha256"]
    if not input_equal or history:
        visible = "final_recurrent_input_or_visible_history_differs"
    elif not output_equal or current:
        visible = "final_recurrent_output_or_current_kv_differs"
    elif not logits_equal:
        visible = "same_recorded_hidden_different_readout_logits"
    else:
        visible = "no_captured_tensor_difference"
    return dict(first_observed_boundary=visible, hidden_input_equal=input_equal, hidden_output_equal=output_equal,
                different_history_layers=history, different_current_layers=current, logits_equal=logits_equal,
                recurrent_rows={"ar": ar["recurrent_rows"], "loopfill": spec["recurrent_rows"]})


def _committed_index(trace, rid, witness, emitted, depth):
    row = trace["committed_readout"]
    idx = row["readout_index"]
    if (type(idx) is not int or not 0 <= idx < len(trace["target_readouts"])
            or type(row["node"]) is not int or row["node"] < 0
            or type(row["loop"]) is not int or row["loop"] != depth - 1 or witness["index"] <= 0):
        raise ValueError(f"Invalid commit identity: {rid}")
    metadata = {key: row[key] for key in ("node", "loop", "logical_path_sha256", "physical_path_sha256")}
    for name, lower in (("logical_path", 0), ("physical_path", 1)):
        path = row[name]
        if (not isinstance(path, list) or len(path) != witness["prefix_tokens"]
                or any(type(slot) is not int or slot < lower for slot in path)
                or len(set(path)) != len(path) or row[f"{name}_sha256"] != digest(path)):
            raise ValueError(f"Invalid committed KV path: {rid}")
    reads = trace["target_readouts"]
    lane_identity = {key: value for key, value in reads[idx]["lane"].items() if key != "boundary"}
    if (lane_identity != metadata or reads[idx]["sample"]["token"] != emitted
            or sum(read["lane"]["node"] == row["node"] for read in reads) != 1):
        raise ValueError(f"Committed node does not identify the archived emission: {rid}")
    return idx


def audit_readouts(trace, rid, witness, emitted, known_requests, batch, *, depth=None, trace_tensors=False):
    readouts = trace["target_readouts"]
    if (type(trace["emitted"]) is not int or trace["emitted"] != emitted
            or not isinstance(readouts, list) or not readouts):
        raise ValueError(f"Replay did not emit the archived token or lacks target readouts: {rid}")
    draw = SampleDraw(**witness["sample_draw"])
    token_ids = {str(witness["actual"]), str(witness["expected"])}
    matching_hashes = set()
    committed = _committed_index(trace, rid, witness, emitted, depth) if depth is not None else None
    if depth is None and "committed_readout" in trace:
        raise ValueError(f"Legacy receipt cannot establish commit identity: {rid}")
    for i, row in enumerate(readouts):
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
        lane = row.get("lane", {})
        if ("boundary" in lane) != trace_tensors:
            raise ValueError(f"Unexpected or missing recurrent tensor boundary: {rid}")
        if trace_tensors:
            _validate_boundary(lane["boundary"], len(layout))
        sampled = _sample(row["sample"], draw)
        if (committed is None or i == committed) and sampled == independent == emitted:
            matching_hashes.add(row["logits_sha256"])
    if trace["emitted_with_expected_draw"] is not bool(matching_hashes):
        raise ValueError(f"Replay sample flag disagrees with the target readouts: {rid}")
    return matching_hashes


def compare_sampler_readouts(observed):
    selected = {}
    for arm in ("ar", "loopfill"):
        trace = observed[arm]
        reads = trace["target_readouts"]
        if "committed_readout" in trace:
            selected[arm] = reads[trace["committed_readout"]["readout_index"]]
        else:
            emitted = [row for row in reads if row["sample"]["token"] == trace["emitted"]]
            if len(emitted) != 1:
                return None
            selected[arm] = emitted[0]
    ar, spec = selected["ar"], selected["loopfill"]
    if ar["logits_sha256"] != spec["logits_sha256"]:
        return None
    if ar["token_logits"] != spec["token_logits"]:
        raise ValueError("Identical logits fingerprints record different token scores")
    independent = ar["independent_sampler_token"]
    if (independent != spec["independent_sampler_token"]
            or independent not in (ar["sample"]["token"], spec["sample"]["token"])
            or ar["sample"]["total_mass"] == spec["sample"]["total_mass"]):
        return None
    return dict(logits_sha256=ar["logits_sha256"], single_row_token=independent,
                sampler_rows={arm: len(row["readout_requests"]) for arm, row in selected.items()},
                samples={arm: row["sample"] for arm, row in selected.items()})


def audit_receipt(replay, source, pair, witnesses, *, source_sha, reference_sha, driver_sha):
    schema = replay["schema_version"]
    if ((replay["kind"], replay["diagnostic_only"], replay["status"]) !=
            ("specbench_method_sampling_replay", True, "ok")
            or type(schema) is not int or schema not in (1, 2, 3)
            or replay["shared_report_sha256"] != source_sha or replay["independent_reference_sha256"] != reference_sha
            or not _sha(driver_sha) or replay["driver_sha256"] != driver_sha or replay["setup"] != source["setup"]
            or set(replay["traces"]) != set(witnesses) or not witnesses
            or set(replay["completion_prefix"]) != set(pair["order"])):
        raise ValueError("Expected a pinned diagnostic receipt for the selected completion-prefix replay")
    batch = source["setup"]["batch"]
    depth = source["setup"]["target_depth"] if schema >= 2 else None
    if schema >= 2 and (type(depth) is not int or depth < 1):
        raise ValueError("Invalid target depth for commit tracing")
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
        draw = SampleDraw(**witness["sample_draw"])
        if (observed["witness"] != witness or observed.keys() != {"witness", *pair["order"]}
                or draw.protocol != source["setup"].get("sampling_protocol", SAMPLING_PROTOCOL)):
            raise ValueError(f"Receipt changed the archived witness: {rid}")
        hashes = {}
        for arm in pair["order"]:
            emitted = pair["output_token_ids"][arm][rid][witness["index"]]
            hashes[arm] = audit_readouts(observed[arm], rid, witness, emitted, known_by_arm[arm], batch, depth=depth,
                                         trace_tensors=schema == 3)
        sampler = compare_sampler_readouts(observed)
        if sampler is not None:
            result = ("same_logits_different_fixed_cdf" if draw.protocol == FIXED_CDF_PROTOCOL
                      else "same_logits_different_sampler_cdf")
        elif not all(hashes.values()):
            result = "emission_not_explained_by_captured_readouts"
        elif hashes["ar"] & hashes["loopfill"]:
            result = "conflicting_readout_hashes"
        else:
            result = "different_recorded_logits"
        row = dict(witness=witness, result=result,
                   matching_readout_hashes={arm: sorted(values) for arm, values in hashes.items()})
        if sampler is not None:
            row["sampler_comparison"] = sampler
        if schema == 3:
            row["tensor_comparison"] = compare_boundaries(*(
                observed[arm]["target_readouts"][observed[arm]["committed_readout"]["readout_index"]]
                for arm in ("ar", "loopfill")
            ))
        rows.append(row)
    return dict(kind="specbench_method_replay_audit", schema_version=schema, diagnostic_only=True,
                kernel_attributed=False, algorithm_equivalence_established=False, batch=batch,
                **({"committed_readouts_audited": True} if schema >= 2 else {}),
                shared_report_sha256=source_sha, independent_reference_sha256=reference_sha,
                replay_driver_sha256=driver_sha, completion_prefix=replay["completion_prefix"], results=rows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    add_input_arguments(cli)
    inputs = ("hf_reference", "shared_report", "replay")
    for name in inputs:
        flag = name.replace("_", "-")
        cli.add_argument(f"--{flag}", type=Path, required=name != "hf_reference")
        cli.add_argument(f"--{flag}-sha256", required=name != "hf_reference")
    cli.add_argument("--method-only", action="store_true", help="Audit using the archived SGLang arms, without HF outputs")
    cli.add_argument("--replay-driver-sha256", required=True)
    cli.add_argument("--request-id", nargs="+", required=True)
    cli.add_argument("--output", type=project_path, required=True)
    args = cli.parse_args()
    if any((value is None) != args.method_only for value in (args.hf_reference, args.hf_reference_sha256)):
        cli.error("Supply both HF reference options, or omit both with --method-only")
    if args.output.exists():
        cli.error("Choose a new audit output")
    try:
        resolve_input_profile(args)
        source = pinned_artifact(args.shared_report, args.shared_report_sha256)
        protocol = source["setup"]["sampling_protocol"] if args.method_only else SAMPLING_PROTOCOL
        _, turns, requests, setup = load_inputs(args, sampling_protocol=protocol)
        replay = pinned_artifact(args.replay, args.replay_sha256)
        if args.method_only:
            pair, witnesses = select_input_only_witnesses(source, setup, turns, requests, args.request_id)
            reference_sha = source["independent_reference_sha256"]
        else:
            reference = pinned_artifact(args.hf_reference, args.hf_reference_sha256)
            verify_reference(reference, setup, turns, requests)
            pair, witnesses = select_method_witnesses(
                source, reference, args.hf_reference_sha256, turns, requests, args.request_id, 0,
            )
            reference_sha = args.hf_reference_sha256
        report = audit_receipt(replay, source, pair, witnesses, source_sha=args.shared_report_sha256,
                               reference_sha=reference_sha, driver_sha=args.replay_driver_sha256)
        write_json(args.output, dict(report, replay_sha256=args.replay_sha256))
    except (KeyError, OSError, TypeError, ValueError) as error:
        cli.exit(2, f"Method replay audit rejected an artifact: {error}\n")


if __name__ == "__main__":
    main()
