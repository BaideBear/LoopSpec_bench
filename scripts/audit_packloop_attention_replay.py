"""Audit the untimed Huginn B=64 attention counterfactual against its pinned inputs."""
import argparse
from pathlib import Path

from bench.common import project_path, read_json, write_json
from bench.recurrent.matrix import sha256_file
from scripts.audit_a800_drift_collection import _sha


KIND = "huginn_b64_packloop_attention_replay"
ARMS = ("ar", "packloop_fixed_split", "packloop_fixed_packed")
INPUTS = {"q", "k", "v", "resident_k", "resident_v"}


def audit(archive, archive_sha, plan, report):
    samples = archive["samples"]
    ids = {f"{sample}/{i}" for i, sample in enumerate(samples)}
    if (len(samples) != 64 or archive["batch"] != 64 or archive["workload"] != "independent"
            or archive["smoke_tokens"] != 6 or plan["status"] != "planned"
            or plan["kind"] != KIND or plan["diagnostic_only"] is not True
            or type(plan["native"]) is not bool
            or (plan["archive_sha256"], plan["samples"], plan["gpu_uuid"], plan["model_backend_sha256"])
            != (archive_sha, samples, archive["gpu_uuid"], archive["backend_manifest_sha256"])
            or any(report.get(k) != v for k, v in plan.items() if k != "status")):
        raise ValueError("Replay does not match the pinned original Huginn smoke or replay plan")

    def hashes(table):
        if table.keys() != ids or not all(map(_sha, table.values())):
            raise ValueError("Output hashes do not cover the original 64 requests")
        return table

    outputs = report["outputs_sha256"]
    if outputs.keys() != set(ARMS):
        raise ValueError("Expected the shared AR and both fixed PackLoop layouts")
    archived = {arm: hashes(archive["arms"][arm]["output_sha256"]) for arm in ARMS}
    if archived["ar"] != archived["packloop_fixed_split"]:
        raise ValueError("Archived split control does not match shared AR")
    matches = {arm: hashes(outputs[arm]) == archived[arm] for arm in ARMS}
    ar, split, packed = (outputs[arm] for arm in ARMS)
    if report["archive_matches"] != matches or report["split_matches_ar"] is not (split == ar):
        raise ValueError("Replay agreement flags do not match the outputs")
    mismatch = {rid for rid in ids if packed[rid] != ar[rid]}
    reproduced = matches["ar"] and matches["packloop_fixed_split"] and (plan["native"] or all(matches.values()))
    expected = ("archive_not_reproduced" if not reproduced else
                "observed" if mismatch else "packed_matches_shared_ar")
    differences, sites, replacements = (report[k] for k in ("differences", "attention_sites", "replacements"))
    if (report["status"] != expected or expected != "observed" and (differences or sites or replacements)):
        raise ValueError("Replay status contradicts its archived controls or witness data")
    if expected == "observed" and (
        differences.keys() != mismatch or any(
            type(d["index"]) is not int or not 0 <= d["index"] < archive["smoke_tokens"]
            or d["actual"] == d["expected"]
            or any(type(d[k]) is not int or d[k] < 0 for k in ("actual", "expected"))
            for d in differences.values()
        )
    ):
        raise ValueError("First differences do not cover every mismatching output")

    by_site = {(s["step"], s["layer"]): s for s in sites}
    trial_keys = {(r["step"], r["layer"]) for r in replacements}
    if (len(by_site) != len(sites) or len(trial_keys) != len(replacements)
            or len(replacements) > 4 or trial_keys - by_site.keys()):
        raise ValueError("Invalid single-site trial identities")
    trials = []
    for trial in replacements:
        key = trial["step"], trial["layer"]
        site = by_site[key]
        operands = site.get("inputs_sha256", {})
        direct = {row["request_id"] for row in site["selected"] if row["different_elements"] > 0}
        first = trial["restored_at_original_prefix"]
        output = hashes(trial["output_sha256"])
        full = {rid for rid in mismatch if output[rid] == ar[rid]}
        if (operands.keys() != INPUTS or not all(map(_sha, operands.values()))
                or not _sha(site["paths_sha256"]) or not direct or direct - mismatch
                or len(set(first)) != len(first) or set(first) - mismatch or full - set(first)
                or any(output[rid] == packed[rid] for rid in first)):
            raise ValueError("Trial lacks a matching operator site or has contradictory restoration claims")
        trials.append(dict(
            step=key[0], layer=key[1], reported_first_token_restorations=sorted(first),
            reported_restorations_at_selected_rows=sorted(direct.intersection(first)),
            full_request_restorations=sorted(full), introduced_ar_mismatches=sorted(
                rid for rid in ids - mismatch if output[rid] != ar[rid]
            ), changed_outputs=sorted(rid for rid in ids if output[rid] != packed[rid]),
            all_requests_match_ar=output == ar,
        ))
    return dict(kind="huginn_packloop_attention_replay_audit", diagnostic_only=True, eligible_for_matrix=False,
                status=expected, native=plan["native"], gpu_uuid=plan["gpu_uuid"],
                archive_matches=matches, packed_ar_mismatches=len(mismatch), trials=trials)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "plan", "report"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--output", type=project_path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new audit output")
    archive_sha = sha256_file(args.archive)
    result = audit(read_json(args.archive), archive_sha, read_json(args.plan), read_json(args.report))
    write_json(args.output, dict(result, archive_sha256=archive_sha, plan_sha256=sha256_file(args.plan),
                                 report_sha256=sha256_file(args.report)))


if __name__ == "__main__":
    main()
