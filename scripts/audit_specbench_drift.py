"""Rebuild the causal inputs of archived SpecBench diagnostic transcripts."""
import argparse
from math import isfinite
from pathlib import Path
import sys
from types import SimpleNamespace

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.common import digest, project_path, write_json
from bench.recurrent.sampling import SAMPLING_PROTOCOL
from scripts.run_specbench_hf import (
    FULL_COUNTS, PAPER_THROUGHPUT, add_input_arguments, load_inputs, resolve_input_profile, stop_reason,
)
from scripts.run_specbench_shared import (
    AR_LAYOUT_FIELDS, CONCURRENCY, DRIFT_KIND, FIRST_AR_KIND, SINGLE_PASS_KIND, TRANSCRIPT_FIELDS, compare_hf, compare_shared,
    load_verified_reference, meets_batch_requirement,
)


def rebuilt_requests(turns, initial, generated, rows, *, measured=True):
    seen, parents = {}, {}
    for request in initial:
        parent = None
        while request is not None:
            rid = request.request_id
            if rid in seen or rid not in generated or rid not in rows:
                raise ValueError(f"Missing or duplicate archived turn: {rid}")
            output, row = generated[rid], rows[rid]
            if ((row["prompt_sha256"], row["output_sha256"], row["stop"]) !=
                    (digest(request.prompt), digest(output), stop_reason(request, output))
                    or measured and (row["prompt_tokens"], row["output_tokens"]) != (len(request.prompt), len(output))):
                raise ValueError(f"Archived inputs, outputs or stop condition changed: {rid}")
            seen[rid] = request
            parents[rid] = parent
            parent = rid
            request = turns.followup(request, SimpleNamespace(tokens=output))
    if seen.keys() != rows.keys() or seen.keys() != generated.keys():
        raise ValueError("Archive contains additional turns outside the frozen cohort")
    return seen, parents


def classify_differences(comparison, differences, repeat, actual, expected, actual_tokens, expected_tokens):
    left, parents = actual
    right, other_parents = expected
    if parents != other_parents:
        raise ValueError("The compared conversations do not have the same turn structure")
    witnesses, changed_inputs, termination = [], [], []
    for rid, row in differences.items():
        a, b = left[rid], right[rid]
        context = dict(comparison=comparison, request_id=rid, repeat=repeat)
        if row["input_differs"] != (a.prompt != b.prompt):
            raise ValueError(f"Input provenance differs from the archived prompt: {rid}")
        if row["input_differs"]:
            parent = parents[rid]
            if parent is None or tuple(actual_tokens[parent]) == tuple(expected_tokens[parent]):
                raise ValueError(f"Changed input has no divergent parent answer: {rid}")
            changed_inputs.append(dict(context, parent_request_id=parent,
                                       actual_prompt_sha256=digest(a.prompt),
                                       expected_prompt_sha256=digest(b.prompt),
                                       actual_parent_output_sha256=digest(actual_tokens[parent]),
                                       expected_parent_output_sha256=digest(expected_tokens[parent])))
            continue

        difference = row["first_token_difference"]
        if difference is None or difference["actual"] is None or difference["expected"] is None:
            termination.append(dict(context, difference=difference, stop_differs=row["stop_differs"],
                                    actual_output_tokens=len(actual_tokens[rid]),
                                    expected_output_tokens=len(expected_tokens[rid])))
            continue
        index = difference["index"]
        prefix = (*a.prompt, *actual_tokens[rid][:index])
        if (a.sampling != b.sampling or tuple(actual_tokens[rid][:index]) != tuple(expected_tokens[rid][:index])):
            raise ValueError(f"First-token comparison does not preserve the prefix and draw: {rid}")
        witness = dict(context, **difference, prefix_sha256=digest(prefix), prefix_tokens=len(prefix))
        if a.sampling is not None:
            draw = a.sampling.draw(index)
            witness["sample_draw"] = dict(temperature=draw.temperature, uniform=draw.uniform)
            if draw.protocol != SAMPLING_PROTOCOL:
                witness["sample_draw"]["protocol"] = draw.protocol
        witnesses.append(witness)
    return witnesses, changed_inputs, termination


def audit_first_ar(report, setup, turns, requests, hf, hf_sha):
    if (report.keys() != {"kind", "schema_version", "diagnostic_only", "status", "independent_reference_sha256",
                          "setup", "layout", "turns", "output_token_ids"}
            or (report["kind"], report["schema_version"], report["diagnostic_only"], report["status"],
                report["independent_reference_sha256"]) != (FIRST_AR_KIND, 1, True, "unpaired", hf_sha)
            or any(report["setup"].get(key) != value for key, value in setup.items())
            or setup["profile"] != PAPER_THROUGHPUT or len(requests) != FULL_COUNTS[0] or len(hf) != FULL_COUNTS[1]):
        raise ValueError("Expected a standalone SpecBench AR transcript with the pinned HF reference")
    layout, rows, tokens = report["layout"], report["turns"], report["output_token_ids"]
    batch = report["setup"]["batch"]
    if (type(batch) is not int or batch not in CONCURRENCY
            or layout.keys() != set(AR_LAYOUT_FIELDS)
            or any(type(value) is not int or value < 0 for value in layout.values())
            or len(tokens) != FULL_COUNTS[1] or any(row.keys() != set(TRANSCRIPT_FIELDS) for row in rows.values())):
        raise ValueError("Malformed standalone AR transcript")
    actual = rebuilt_requests(turns, requests, tokens, rows)
    hf_tokens = {rid: row["token_ids"] for rid, row in hf.items()}
    expected = rebuilt_requests(turns, requests, hf_tokens, hf, measured=False)
    differences = compare_hf("ar", {"turns": rows}, tokens, hf)
    witnesses, changed_inputs, termination = classify_differences(
        "shared_ar_vs_hf", differences, 0, actual, expected, tokens, hf_tokens,
    )
    return dict(schema_version=1, kind="specbench_unpaired_ar_audit", diagnostic_only=True,
                status="unpaired", batch=batch, full_concurrency_observed=meets_batch_requirement(layout, batch),
                compared_repeats=0, turn_count=len(tokens), hf_turn_differences=len(differences),
                witnesses=witnesses, changed_inputs=changed_inputs, termination_differences=termination)


def _audit_shared_pair(pair, repeat, turns, requests, batch, history_mode):
    order = ("ar", "loopfill") if repeat % 2 == 0 else ("loopfill", "ar")
    arms, tokens = pair["arms"], pair["output_token_ids"]
    if (pair["repeat"] != repeat or tuple(pair["order"]) != order or pair["shared_ar_throughput_ratio"] is not None
            or set(arms) != set(tokens) or set(arms) != set(order)):
        raise ValueError("Expected an alternating diagnostic AR/LoopFill pair without a ratio")
    if history_mode not in ("local-only", "online"):
        raise ValueError("Unknown SpecBench history mode")
    by_arm = {}
    for arm, packet in arms.items():
        by_arm[arm] = rebuilt_requests(turns, requests, tokens[arm], packet["turns"])
        completion_order = {rid: i for i, rid in enumerate(packet["turns"])}
        if any(parent is not None and completion_order[parent] >= completion_order[rid]
               for rid, parent in by_arm[arm][1].items()):
            raise ValueError(f"Archived completion order places a follow-up before its parent: {arm}")
        expected_history = None
        if arm == "loopfill":
            outputs = [digest(tokens[arm][rid]) for rid in completion_order] if history_mode == "online" else []
            expected_history = dict(sequences=len(outputs), sha256=digest(outputs))
        if packet["final_history"] != expected_history:
            raise ValueError(f"History fingerprint disagrees with the completed turns: {arm}")
        elapsed = packet["seconds"]
        total = sum(len(output) for output in tokens[arm].values())
        if (type(elapsed) not in (float, int) or not isfinite(elapsed) or elapsed <= 0
                or packet["tokens"] != total or packet["output_tokens_per_second"] != total / elapsed):
            raise ValueError(f"Malformed measured arm: {arm}")
    shared = compare_shared(arms, tokens)
    complete = (len(requests), len(by_arm["ar"][0])) == FULL_COUNTS
    batched = all(meets_batch_requirement(packet, batch) for packet in arms.values())
    if (pair["differences"] != shared
            or pair["complete_corpus"] is not complete or pair["full_concurrency_observed"] is not batched
            or pair["shared_ar_match"] is not (not shared)):
        raise ValueError("Pair flags disagree with the reconstructed transcripts")
    candidates, propagated, stopped = classify_differences(
        "loopfill_vs_shared_ar", shared, repeat, by_arm["loopfill"], by_arm["ar"], tokens["loopfill"], tokens["ar"],
    )
    return dict(repeat=repeat, complete_corpus=complete, full_concurrency_observed=batched,
                shared_ar_match=not shared, shared_turn_differences=len(shared),
                witnesses=candidates, changed_inputs=propagated, termination_differences=stopped), by_arm


def audit_pair(pair, repeat, turns, requests, hf, batch, *, history_mode="online"):
    result, by_arm = _audit_shared_pair(pair, repeat, turns, requests, batch, history_mode)
    arms, tokens = pair["arms"], pair["output_token_ids"]
    hf_diff = {arm: compare_hf(arm, packet, tokens[arm], hf) for arm, packet in arms.items()}
    if pair["hf_differences"] != hf_diff or pair["independent_hf_match"] is not (not any(hf_diff.values())):
        raise ValueError("Pair flags disagree with the reconstructed transcripts")

    hf_tokens = {rid: row["token_ids"] for rid, row in hf.items()}
    hf_requests = rebuilt_requests(turns, requests, hf_tokens, hf, measured=False)
    witnesses, changed_inputs, termination = (result[key] for key in
                                               ("witnesses", "changed_inputs", "termination_differences"))
    for comparison, differences, arm in (
        ("shared_ar_vs_hf", hf_diff["ar"], "ar"),
        ("loopfill_vs_hf", hf_diff["loopfill"], "loopfill"),
    ):
        candidates, propagated, stopped = classify_differences(
            comparison, differences, repeat, by_arm[arm], hf_requests, tokens[arm], hf_tokens,
        )
        # LoopFill vs HF is useful for tracing follow-ups, not a third pool of kernel witnesses.
        if comparison != "loopfill_vs_hf":
            witnesses.extend(candidates)
            termination.extend(stopped)
        changed_inputs.extend(propagated)

    def order(row):
        return row["comparison"], row["request_id"]

    return dict(result,
                hf_turn_differences={arm: len(diffs) for arm, diffs in hf_diff.items()},
                hf_changed_inputs={arm: sum(row["input_differs"] for row in diffs.values())
                                   for arm, diffs in hf_diff.items()},
                witnesses=sorted(witnesses, key=order), changed_inputs=sorted(changed_inputs, key=order),
                termination_differences=sorted(termination, key=order))


def audit_method_pair(report, setup, turns, requests, repeat=None):
    """Validate a failed archived pair without reading any HF token outputs."""
    archived = report["setup"]
    kind = report["kind"]
    status = {SINGLE_PASS_KIND: "mismatch", DRIFT_KIND: "method_disagreement"}.get(kind)
    pairs = report["pairs"]
    index = len(pairs) - 1 if repeat is None else repeat
    batch = archived["batch"]
    if (status is None or report["schema_version"] != 1 or report["status"] != status
            or (kind == DRIFT_KIND and report.get("diagnostic_only") is not True)
            or (kind == SINGLE_PASS_KIND and (
                archived["repeats"] != 1 or len(pairs) != 1 or report.get("independent_reference_sha256") is not None
                or report.get("shared_ar_throughput_ratio") is not None
                or any(pairs[0][k] is not None for k in ("independent_hf_match", "hf_differences"))))
            or any(archived.get(key) != value for key, value in setup.items())
            or archived["profile"] != PAPER_THROUGHPUT or archived["temperature"] <= 0
            or type(index) is not int or index < 0 or index != len(pairs) - 1
            or report.get("first_rejected_repeat") != index or report.get("rejected_stage") != "paired_run"
            or type(batch) is not int or batch not in CONCURRENCY):
        raise ValueError("Expected the terminal sampled SpecBench pair with method disagreement")
    pair = pairs[index]
    result, _ = _audit_shared_pair(pair, index, turns, requests, batch, archived["history"])
    if not result["complete_corpus"] or not result["full_concurrency_observed"] or result["shared_ar_match"]:
        raise ValueError("Method audit requires the full corpus, real batch and a method disagreement")
    order = {arm: {rid: i for i, rid in enumerate(data["turns"], 1)} for arm, data in pair["arms"].items()}
    result["witnesses"] = sorted(
        (dict(row, completion_rank={arm: ranks[row["request_id"]] for arm, ranks in order.items()})
         for row in result["witnesses"]),
        key=lambda row: (max(row["completion_rank"].values()), row["request_id"]),
    )
    return dict(kind="specbench_shared_method_audit", schema_version=1, diagnostic_only=True,
                kernel_attributed=False, batch=batch, **result)


def select_input_only_witnesses(report, setup, turns, requests, request_ids):
    result = audit_method_pair(report, setup, turns, requests, repeat=0)
    # Completion ranks order the worklist, but are not part of a replay witness.
    choices = {row["request_id"]: {key: value for key, value in row.items() if key != "completion_rank"}
               for row in result["witnesses"] if "sample_draw" in row}
    if not request_ids or len(set(request_ids)) != len(request_ids) or not set(request_ids) <= choices.keys():
        raise ValueError("Choose unique same-prefix sampled method disagreements")
    return report["pairs"][result["repeat"]], {rid: choices[rid] for rid in request_ids}


def audit(report, setup, turns, requests, hf, hf_sha):
    if ((report["kind"], report["schema_version"], report["diagnostic_only"],
         report["independent_reference_verified"], report["independent_reference_sha256"]) != (
            DRIFT_KIND, 1, True, False, hf_sha)
            or any(report["setup"].get(key) != value for key, value in setup.items())
            or setup["profile"] != PAPER_THROUGHPUT or len(requests) != FULL_COUNTS[0] or len(hf) != FULL_COUNTS[1]):
        raise ValueError("Expected a full SpecBench numerical-drift collection with the pinned HF reference")
    batch, repeats = (report["setup"][key] for key in ("batch", "repeats"))
    pairs = report["pairs"]
    if (type(batch) is not int or batch not in CONCURRENCY or type(repeats) is not int
            or not 1 <= repeats or len(pairs) > repeats):
        raise ValueError("Invalid frozen batch or repeat count")
    results = [audit_pair(pair, i, turns, requests, hf, batch, history_mode=report["setup"]["history"])
               for i, pair in enumerate(pairs)]
    failures = [row for row in results if not (row["complete_corpus"] and row["full_concurrency_observed"]
                                               and row["shared_ar_match"])]
    if failures:
        if len(failures) != 1 or failures[0] is not results[-1]:
            raise ValueError("Collection must stop at the first failed pair")
        status = "insufficient_batch" if failures[0]["shared_ar_match"] else "method_disagreement"
    elif len(pairs) == repeats:
        status = "collected"
    elif not pairs and report.get("rejected_stage") == "before_first_timed_loopfill_arm":
        if report["ar_preflight"]["full_concurrency_observed"] is not False:
            raise ValueError("Baseline preflight did not fail the real-batch gate")
        status = "insufficient_batch"
    else:
        status = "running"
    if status != report["status"]:
        raise ValueError("Collection status disagrees with the sealed pairs")
    return dict(schema_version=1, kind="specbench_numeric_drift_audit", diagnostic_only=True,
                status=status, batch=batch, compared_repeats=len(results), expected_repeats=repeats, pairs=results)


def main():
    from scripts.replay_specbench_hf_sampling import pinned_artifact

    cli = argparse.ArgumentParser(description=__doc__)
    add_input_arguments(cli)
    cli.add_argument("--hf-reference", type=Path)
    cli.add_argument("--hf-reference-sha256")
    cli.add_argument("--method-only", action="store_true", help="Audit shared AR versus LoopFill without HF outputs")
    cli.add_argument("--shared-report", type=Path, required=True,
                     help="Paired drift report or its standalone first-AR transcript")
    cli.add_argument("--shared-report-sha256", required=True)
    cli.add_argument("--output", type=project_path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Choose a new audit path")
    if any((value is None) != args.method_only for value in (args.hf_reference, args.hf_reference_sha256)):
        cli.error("Supply both HF reference options, or omit both with --method-only")
    resolve_input_profile(args)
    shared = pinned_artifact(args.shared_report, args.shared_report_sha256)
    protocol = shared["setup"]["sampling_protocol"] if args.method_only else SAMPLING_PROTOCOL
    _, turns, requests, setup = load_inputs(args, sampling_protocol=protocol)
    if args.method_only:
        report = audit_method_pair(shared, setup, turns, requests)
    else:
        hf = load_verified_reference(args.hf_reference, args.hf_reference_sha256, setup, turns, requests)
        verify = audit_first_ar if shared.get("kind") == FIRST_AR_KIND else audit
        report = verify(shared, setup, turns, requests, hf, args.hf_reference_sha256)
    write_json(args.output, dict(report, shared_report_sha256=args.shared_report_sha256,
                                independent_reference_sha256=args.hf_reference_sha256))


if __name__ == "__main__":
    main()
