"""Audit paired A800 numerical-drift checkpoints without certifying speedups."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import sys
from uuid import UUID

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.common import decode_json_bytes, digest, project_path, read_json, write_json
from bench.recurrent.a800_summary import _arm_valid, _verify_checkpoint, load_cell
from bench.recurrent.acceptance import expected_prompt_kv_reuse, matches_prompt_kv_proof
from bench.recurrent.benchmark import timing_implementations
from bench.recurrent.matrix import CONFIG
from scripts.audit_shared_a800 import A800, CELL_FIELDS, _execution_source, _key, _kv_regime, _profile


def _sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _difference(diff, index, same_output, prompt, target, *, known_through):
    if (diff is None) != same_output or (index is None) != same_output:
        raise ValueError("Token hashes and first-difference evidence disagree")
    if diff is None:
        return
    if (set(diff) != {"index", "actual", "expected", "prefix_tokens", "prefix_sha256"}
            or type(index) is not int or not 0 <= index < len(target) or diff["index"] != index
            or type(diff["index"]) is not int or diff["actual"] == diff["expected"]
            or any(type(diff[key]) is not int or diff[key] < 0 for key in ("actual", "expected"))
            or type(diff["prefix_tokens"]) is not int or diff["prefix_tokens"] != len(prompt) + index
            or not _sha(diff["prefix_sha256"])):
        raise ValueError("Malformed paired first-difference evidence")
    if index <= known_through and diff["prefix_sha256"] != digest(tuple(prompt) + tuple(target[:index])):
        raise ValueError("First-difference prefix contradicts frozen causal prefix")


def classify_pair(pair, setup, records):
    method, case, repeat = pair["method"], tuple(pair["samples"]), pair["repeat"]
    arms = pair["arms"]
    if (type(repeat) is not int or repeat not in range(setup["repeats"]) or set(arms) != {"ar", method}
            or pair["order"] != (["ar", method] if repeat % 2 == 0 else [method, "ar"])):
        raise ValueError("Not an alternating shared-AR pair")
    if (pair["strict_batch_speedup"], pair["strict_decode_speedup"]) != (None, None):
        raise ValueError("Raw drift collection cannot publish a certified ratio")
    reused = expected_prompt_kv_reuse(setup, case, records)
    expected = [(f"{key}/{i}", digest(records[key][0]), digest(records[key][1])) for i, key in enumerate(case)]
    evidence = pair["drift_evidence"]
    if set(evidence["hf"]) != set(arms):
        raise ValueError("Missing first differences for an arm")
    hf_match = {}
    for name, arm in arms.items():
        if not matches_prompt_kv_proof(arm, reused):
            raise ValueError("Incorrect prompt KV reuse")
        hf_match[name] = _arm_valid(arm, expected, setup["tokens"])
        for key, row, diff in zip(case, arm["requests"], evidence["hf"][name], strict=True):
            prompt, target = records[key]
            if not _sha(row["output_sha256"]):
                raise ValueError("Invalid output digest")
            _difference(diff, row["first_hf_ar_difference"], row["output_sha256"] == digest(target),
                        prompt, target, known_through=len(target))
            if diff is not None and diff["expected"] != target[diff["index"]]:
                raise ValueError("First HF difference contradicts the frozen token")

    matches = []
    for key, ar, spec, index, diff, ar_hf, spec_hf in zip(
        case, arms["ar"]["requests"], arms[method]["requests"], pair["first_shared_ar_difference"],
        evidence["shared"], evidence["hf"]["ar"], evidence["hf"][method], strict=True,
    ):
        prompt, target = records[key]
        same_output = ar["output_sha256"] == spec["output_sha256"]
        if same_output and ar_hf != spec_hf:
            raise ValueError("Identical outputs have inconsistent first HF differences")
        known_through = len(target) if ar_hf is None else ar_hf["index"]
        _difference(diff, index, same_output, prompt, target, known_through=known_through)
        if diff is not None:
            for arm, hf_diff, field in (("AR", ar_hf, "expected"), ("method", spec_hf, "actual")):
                if hf_diff is None or index <= hf_diff["index"]:
                    token = hf_diff["actual"] if hf_diff is not None and index == hf_diff["index"] else target[index]
                    if diff[field] != token:
                        raise ValueError(f"First shared-AR difference contradicts recorded {arm} token")
            # If the first frozen-reference divergences differ, the earlier one
            # already establishes where the two arms first disagree.
            if ar_hf != spec_hf and index != min(d["index"] for d in (ar_hf, spec_hf) if d is not None):
                raise ValueError("First shared-AR difference contradicts the HF divergence positions")
        matches.append(same_output)

    shared, hf = all(matches), all(hf_match.values())
    for name, truth in (("shared_ar_match", shared), ("both_arms_hf_match", hf), ("strict_match", shared and hf)):
        if pair[name] is not truth:
            raise ValueError(f"Inconsistent pair flag: {name}")
    return "strict" if shared and hf else "common_hf_drift" if shared else "method_vs_shared_drift"


def first_difference_witnesses(pair):
    """Keep replay targets separate; an HF drift cannot explain a shared-AR drift."""
    evidence = pair["drift_evidence"]
    comparisons = [("shared_ar", pair["method"], evidence["shared"])]
    comparisons.extend(("hf", arm, diffs) for arm, diffs in sorted(evidence["hf"].items()))
    for comparison, arm, diffs in comparisons:
        for row, diff in enumerate(diffs):
            if diff is not None:
                yield dict(comparison=comparison, arm=arm, samples=pair["samples"], request_row=row, **diff)


def attribution_worklist(pairs, setup, case_indices):
    """Deduplicate replay work only when the entire observed batch outcome agrees."""
    settings_sha256 = digest(setup)
    items = {}
    ar_outcomes = defaultdict(dict)
    hf_by_output, shared_by_outputs = {}, {}

    def add(evidence, method, repeat):
        witness_id = digest(dict(settings_sha256=settings_sha256, **evidence))
        item = items.setdefault(witness_id, dict(witness_id=witness_id, **evidence, pairs=[]))
        item["pairs"].append(dict(method=method, repeat=repeat))

    for pair in pairs:
        case = tuple(pair["samples"])
        method, repeat = pair["method"], pair["repeat"]
        arms, evidence = pair["arms"], pair["drift_evidence"]
        ar_outputs = tuple(row["output_sha256"] for row in arms["ar"]["requests"])
        method_outputs = tuple(row["output_sha256"] for row in arms[method]["requests"])
        ar_differences = evidence["hf"]["ar"]
        ar = ar_outcomes[case].setdefault(ar_outputs, dict(differences=ar_differences, pairs=0))
        if ar["differences"] != ar_differences:
            raise ValueError("Identical shared-AR batch outputs have inconsistent HF witnesses across pairs")
        ar["pairs"] += 1
        # Output digests bind the token facts across methods and repeats, even
        # when the surrounding batch differs. Replay eligibility still uses the full batch.
        for sample, ar_sha, method_sha, ar_hf, method_hf, shared in zip(
            case, ar_outputs, method_outputs, ar_differences, evidence["hf"][method], evidence["shared"], strict=True,
        ):
            for output_sha, difference in ((ar_sha, ar_hf), (method_sha, method_hf)):
                if hf_by_output.setdefault((sample, output_sha), difference) != difference:
                    raise ValueError("Identical request outputs have inconsistent HF witnesses across pairs")
            if shared_by_outputs.setdefault((sample, ar_sha, method_sha), shared) != shared:
                raise ValueError("Identical paired request outputs have inconsistent shared-AR witnesses across pairs")
        context = dict(case_index=case_indices[case], samples=list(case), ar_output_sha256=list(ar_outputs))
        for row, difference in enumerate(ar_differences):
            if difference is not None:
                add(dict(**context, comparison="shared_ar_vs_hf", request_row=row, difference=difference),
                    method, repeat)
        for row, difference in enumerate(evidence["shared"]):
            if difference is not None:
                add(dict(**context, comparison="method_vs_shared_ar", request_row=row, difference=difference,
                         method=method, method_output_sha256=list(method_outputs)), method, repeat)

    return dict(
        settings_sha256=settings_sha256,
        pending=sorted(items.values(), key=lambda w: (
            w["comparison"] != "method_vs_shared_ar", w["case_index"], w["request_row"],
            w["difference"]["index"], w["witness_id"],
        )),
        multiple_ar_outcomes=[
            dict(case_index=case_indices[case], samples=list(case),
                 outcomes=[dict(ar_output_sha256=list(outputs), pairs=outcome["pairs"])
                           for outputs, outcome in sorted(outcomes.items())])
            for case, outcomes in ar_outcomes.items() if len(outcomes) > 1
        ],
    )


def audit(timing, cases, records, methods, datasets):
    setup = timing["setup"]
    if (timing["kind"], timing["schema_version"], setup["mode"], setup["comparison"], setup["gpu"]) != (
        "shared_a800_numeric_drift_collection", 2, "numeric_drift_collection", "shared_ar", A800,
    ) or "correctness_sha256" in setup:
        raise ValueError("Expected a raw A800 drift collection")
    if (setup["methods"], setup["method_implementations"], setup["cases_sha256"], setup["case_count"]) != (
        list(methods), timing_implementations(methods), digest(cases), len(cases),
    ):
        raise ValueError("Raw timing settings differ from the frozen cell")
    if timing["status"] not in ("running", "ok"):
        raise ValueError("Unexpected drift checkpoint status")
    if type(setup["repeats"]) is not int or setup["repeats"] < 1:
        raise ValueError("Drift collection needs at least one repeat")
    if (setup.get("hf_reference_role", "independent_token_reference") != "independent_token_reference"
            or str(UUID(setup["gpu_uuid"])) != setup["gpu_uuid"]):
        raise ValueError("Invalid A800 reference or device provenance")
    cell = dict(zip(CELL_FIELDS, _key(setup), strict=True))
    provenance = dict(cell=cell, gpu_uuid=setup["gpu_uuid"], attention_profile=_profile(setup),
                      execution_source_sha256=_execution_source(setup), kv_regime=_kv_regime(setup))
    repeats = range(setup["repeats"])
    count = timing["completed_cases"] if timing["status"] == "running" else len(cases)
    case_datasets = {case: case[0].split(":", 1)[0] for case in cases}
    if (not methods or len(case_datasets) != len(cases) or set(case_datasets.values()) != set(datasets)
            or any(len(case) != setup["batch"] or any(not key.startswith(d + ":") for key in case)
                   for case, d in case_datasets.items())):
        raise ValueError("Unexpected dataset grouping")
    keys = [(p["method"], tuple(p["samples"]), p["repeat"]) for p in timing["pairs"]]
    _verify_checkpoint(timing, keys, cases, methods, repeats)
    if keys != [(method, case, repeat) for case in cases[:count] for repeat in repeats for method in methods]:
        raise ValueError("Missing or unordered complete case pairs")
    rows = defaultdict(Counter)
    witnesses = {}
    for key, pair in zip(keys, timing["pairs"], strict=True):
        method, case, _ = key
        rows[method, case_datasets[case]][classify_pair(pair, setup, records)] += 1
        for row in first_difference_witnesses(pair):
            witness = witnesses.setdefault(digest(row), dict(row, pair_methods=set(), occurrences=0))
            witness["pair_methods"].add(method)
            witness["occurrences"] += 1
    return dict(kind="shared_a800_drift_audit", certified=False, timing_status=timing["status"],
                **provenance,
                completed_cases=count, expected_cases=len(cases), observed_pairs=len(keys),
                expected_pairs=len(cases) * len(methods) * len(repeats),
                attribution_worklist=attribution_worklist(timing["pairs"], setup, {
                    case: index for index, case in enumerate(cases)
                }),
                first_difference_witnesses=[
                    dict(row, pair_methods=sorted(row["pair_methods"]))
                    for row in sorted(witnesses.values(), key=lambda w: (
                        w["comparison"] != "shared_ar", w["index"], w["samples"], w["request_row"],
                        w["arm"], w["actual"], w["expected"],
                    ))
                ],
                results=[dict(method=m, dataset=d, **{k: rows[m, d][k] for k in
                        ("strict", "common_hf_drift", "method_vs_shared_drift")})
                         for m in methods for d in datasets])


def verify_sealed_prefix(previous, timing, cases, records, methods, datasets):
    """Audit the predecessor and reject any rewrite of the already-sealed pairs."""
    report = audit(previous, cases, records, methods, datasets)
    old, new = previous["pairs"], timing["pairs"]
    if (digest(previous["setup"]) != digest(timing["setup"])
            or len(old) > len(new) or digest(old) != digest(new[:len(old)])
            or (previous["status"] == "ok" and timing["status"] != "ok")):
        raise ValueError("Previous timing is not a preserved sealed prefix of this cell")
    return report


def describe_sealed_prefix(path, timing, results, cases, records, methods, datasets):
    """Record the verified predecessor hash and the delta from an audited timing bundle."""
    raw = path.read_bytes()
    previous = decode_json_bytes(path, raw)
    prefix = verify_sealed_prefix(previous, timing, cases, records, methods, datasets)
    delta = Counter()
    for before, after in zip(prefix["results"], results, strict=True):
        for name in ("strict", "common_hf_drift", "method_vs_shared_drift"):
            delta[name] += after[name] - before[name]
    completed = timing["completed_cases"] if timing["status"] == "running" else len(cases)
    return dict(
        timing_sha256=sha256(raw).hexdigest(), previous_cases=prefix["completed_cases"],
        previous_pairs=prefix["observed_pairs"], appended_cases=completed - prefix["completed_cases"],
        appended_pairs=len(timing["pairs"]) - prefix["observed_pairs"], appended_classifications=dict(delta),
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, required=True)
    cli.add_argument("--timing", type=Path, required=True)
    cli.add_argument("--reference", type=Path)
    cli.add_argument("--previous-timing", type=Path,
                     help="Audit an earlier seal and verify all its pairs remain unchanged")
    cli.add_argument("--output", type=project_path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Choose a new drift audit path")
    raw = args.timing.read_bytes()
    timing = decode_json_bytes(args.timing, raw)
    config = read_json(CONFIG)
    cases, records = load_cell(config, timing["setup"], args.assets, args.reference)
    inputs = cases, records, config["speculative_methods"], config["datasets"]
    report = audit(timing, *inputs)
    if args.previous_timing is not None:
        report["sealed_prefix"] = describe_sealed_prefix(
            args.previous_timing, timing, report["results"], *inputs,
        )
    write_json(args.output, dict(report, timing_sha256=sha256(raw).hexdigest()))


if __name__ == "__main__":
    main()
