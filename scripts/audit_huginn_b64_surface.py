"""Join sealed Huginn B=64 attention measurements on one frozen cost surface."""

import argparse
from hashlib import sha256
from pathlib import Path
import subprocess

from bench.common import ROOT, decode_json_bytes, digest, project_path, write_json
from bench.recurrent.packloop_ragged import RAGGED_AUDIT
from scripts.measure_huginn_packloop_grid import CANDIDATE_KIND, measure_panel, measurement_plan, verified_plan, verify_receipt
from scripts.plan_huginn_packloop_holdout import HOLDOUT_KIND
from scripts.run_shared_a800_cell import query_gpu, query_gpu_capacity


def source_digest(commit):
    if len(commit) != 40 or any(c not in "0123456789abcdef" for c in commit):
        raise ValueError("Pin each receipt to a full measurement commit")
    result = subprocess.run(["git", "-C", str(ROOT), "merge-base", "--is-ancestor", commit, "HEAD"],
                            stderr=subprocess.DEVNULL, check=False)
    if result.returncode:
        raise ValueError("Measurement commit is outside this checkout's history")
    source = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{commit}:scripts/measure_huginn_packloop_grid.py"])
    return sha256(source).hexdigest()


def verify_chunk(plan, panel, batch, plan_sha, expected, source, args, device):
    commit, name = source
    path = Path(name)
    raw = path.read_bytes()
    receipt = decode_json_bytes(path, raw)
    indices = receipt["requested_indices"]
    if (not isinstance(indices, list) or not indices or any(type(i) is not int or i not in expected for i in indices)
            or indices != sorted(set(indices)) or plan["kind"] == HOLDOUT_KIND and indices != list(expected)):
        raise ValueError(f"Receipt covers unexpected or duplicate grid indices: {path}")
    work = [(i, expected[i]) for i in indices]
    source_sha = source_digest(commit)
    header = measurement_plan(plan, panel, batch, args.panel, plan_sha, work, commit=commit, source_sha=source_sha,
                              seed=args.seed, repeats=args.repeats, replays=args.replays)
    verified = verify_receipt(header, work, receipt, **device)
    if verified["status"] != "ok":
        raise ValueError(f"Missing sealed measurements with positive costs and attention parity: {path}")
    return receipt, verified, dict(commit=commit, source_sha256=source_sha, receipt_sha256=sha256(raw).hexdigest(),
                                   indices=indices, peak_reserved_bytes=receipt["peak_reserved_bytes"])


def audit_surface(plan, holdout, args, device):
    if ((plan["kind"], holdout["kind"], plan.get("holdout_plan_digest")) != (CANDIDATE_KIND, HOLDOUT_KIND, digest(holdout))
            or plan.get("mixed64_plan_sha256") != args.mixed64_plan[1]
            or holdout.get("mixed64_plan_sha256") != args.mixed64_plan[1]
            or plan["timing_slots_sha256"] != holdout["timing_slots_sha256"]):
        raise ValueError("Cost surface and holdout must use the same frozen mixed64 execution groups")
    panel, batch = measure_panel(plan, args.panel)
    held, held_batch = measure_panel(holdout, args.panel)
    if batch != held_batch or any(panel[key] != held[key] for key in ("logical_slots", "kv_bytes", "max_context")):
        raise ValueError("Cost surface and holdout use different four-bank arenas")
    held_receipt, held_audit, held_source = verify_chunk(
        holdout, held, batch, args.holdout_plan[1], dict(enumerate(held["grid"])), args.holdout_receipt, args, device,
    )

    costs = {}
    eligible = {}
    for i, point in enumerate(panel["grid"]):
        index = point["reusable_grid_index"]
        if index is None:
            eligible[i] = point
            continue
        measured = held_receipt["measured"][index]
        anchor = measured["point"]
        if (anchor["role"] != "anchor" or any(digest(anchor[key]) != digest(point[key]) for key in
                ("key", "contexts", "shared_prompt_length", "last_loop_paths_sha256"))):
            raise ValueError("Cost surface joins a different holdout anchor geometry")
        costs[i] = measured["cost_deltas"]

    supplements = []
    for source in args.supplement:
        receipt, _, proof = verify_chunk(plan, panel, batch, args.plan[1], eligible, source, args, device)
        if receipt["identity"] != held_receipt["identity"] or costs.keys() & set(proof["indices"]):
            raise ValueError("Mixed execution environments or overlapping cost coverage")
        costs.update((row["index"], row["cost_deltas"]) for row in receipt["measured"])
        supplements.append(proof)

    missing = [i for i in eligible if i not in costs]
    points = [dict(key=point["key"], cost_deltas=costs[i]) for i, point in enumerate(panel["grid"]) if i in costs]
    return dict(kind=RAGGED_AUDIT, diagnostic_only=True,
                status="partial" if missing else "complete", panel=args.panel, identity=held_receipt["identity"],
                mixed64_plan_sha256=args.mixed64_plan[1], slots_sha256=plan["timing_slots_sha256"][args.panel],
                surface_plan_sha256=args.plan[1], holdout_plan_sha256=args.holdout_plan[1],
                expected_points=len(panel["grid"]), verified_points=len(points), missing_indices=missing,
                holdout=held_source, holdout_errors=held_audit["holdout_errors"], supplements=supplements, points=points)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, required=True)
    for name in ("plan", "holdout-plan", "mixed64-plan"):
        parser.add_argument(f"--{name}", nargs=2, required=True, metavar=("PATH", "SHA256"))
    parser.add_argument("--holdout-receipt", nargs=2, required=True, metavar=("COMMIT", "PATH"))
    parser.add_argument("--supplement", nargs=2, action="append", default=[], metavar=("COMMIT", "PATH"))
    parser.add_argument("--panel", choices=("historical", "independent"), required=True)
    parser.add_argument("--gpu", type=int, choices=(4, 5, 6, 7), required=True)
    parser.add_argument("--seed", type=int, default=20261125)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--replays", type=int, default=5)
    parser.add_argument("--output", type=project_path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.seed < 0 or args.repeats < 2 or args.replays < 1:
        parser.error("Choose a new output and valid calibration sampling parameters")
    try:
        plan, holdout = [verified_plan(Path(path), sha, args.assets, None, cohort=args.cohort,
                                       mixed64_plan=args.mixed64_plan) for path, sha in (args.plan, args.holdout_plan)]
        uuid, _, _ = query_gpu(args.gpu)
        result = audit_surface(plan, holdout, args,
                               dict(gpu=args.gpu, gpu_uuid=uuid, capacity_bytes=query_gpu_capacity(uuid)))
    except (IndexError, KeyError, OSError, TypeError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(2, f"{error}\n")
    write_json(args.output, result)
    print(f"{args.panel}: {result['verified_points']}/{result['expected_points']} measured knots, {result['status']}")


if __name__ == "__main__":
    main()
