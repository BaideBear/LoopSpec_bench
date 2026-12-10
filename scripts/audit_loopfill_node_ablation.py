"""Verify LoopFill N ablation receipts against the frozen mixed64 inputs."""

import argparse
import csv
import re
from pathlib import Path
from uuid import UUID

from bench.common import digest, project_path, read_json, write_json
from bench.recurrent import paired64
from bench.recurrent.matrix import CONFIG, sha256_file
from scripts.plan_loopfill_node_ablation import NODES, build_plan
from scripts.run_loopfill_node_ablation import RESULT, arm_summary, failed_stage, memory_fraction_for, validated_arm


ARMS = ("ar", *map(str, NODES))
PRECHECK = re.compile(r"KV_CAPACITY_PRECHECK: (\d+) bytes >= (\d+) bytes")


def verify_failure(row, log, arena=None):
    if arena is not None and row["kind"] == "kv_capacity_precheck":
        match = PRECHECK.fullmatch(row["signal"])
        if match:
            needed, capacity = map(int, match.groups())
            if needed == arena["kv_bytes"] and 0 < capacity <= needed and not log.exists():
                if set(row) == {"status", "stage", "kind", "signal"} and row["stage"] == "arena":
                    return
    elif type(row.get("exit_code")) is int and row["exit_code"] != 0 and row == failed_stage(log, row["exit_code"]):
        return
    raise ValueError(f"Failure receipt differs from its capacity evidence or worker log: {log}")


def verify_cell(directory, args, cell, tokens, records):
    path = directory / "cell.json"
    if not path.exists():
        return dict(status="pending", arms={})
    report = read_json(path)
    status = report["status"]
    gpu = report["gpu_uuid"]
    memory = memory_fraction_for(args, cell)
    if ((report["kind"], report["plan_sha256"], report["commit"], report["cell"]) !=
            (RESULT, args.plan_sha256, args.commit, cell) or gpu != f"GPU-{UUID(gpu.removeprefix('GPU-'))}"
            or report.get("sglang_memory_fraction") != memory.get("sglang_memory_fraction")):
        raise ValueError(f"Cell receipt belongs to a different plan or run: {path}")
    if status == "running":
        return dict(status=status, gpu_uuid=gpu, arms={})

    arms = dict(report["arms"])
    common = report.get("arena")
    # A stopped probe series may leave smaller N without an admission result.
    verified = {}
    for n in map(str, reversed(NODES)):
        row = arms.get(n)
        if common is not None and (row is None or (directory / f"{n}.log").is_file()):
            if common != cell["arenas_by_n"][n] or not (directory / f"probe-n{n}.log").is_file():
                raise ValueError(f"Receipt changed the common arena: {path}")
            break
        if row is None or row["status"] != "failed":
            raise ValueError(f"Expected a probe failure for N={n}: {path}")
        verify_failure(row, directory / f"probe-n{n}.log", cell["arenas_by_n"][n])
        verified[n] = arms.pop(n)
        if row["kind"] not in ("cuda_oom", "kv_capacity_rejected", "kv_capacity_precheck"):
            if common is not None:
                raise ValueError(f"Arena unexpectedly admitted after an initialization error: {path}")
            break

    expected = "failed"
    if common is not None:
        slots = [tuple(keys) for keys in cell["samples"]]
        reference = None
        for arm in (arm for arm in ARMS if arm not in verified):
            row = arms.pop(arm)
            if row["status"] == "failed":
                verify_failure(row, directory / f"{arm}.log")
                verified[arm] = row
                if arm == "ar":
                    break
                continue
            receipt = directory / f"{arm}.json.gz"
            rows = validated_arm(receipt, args, cell, common, slots, records, tokens, gpu, arm)
            verified[arm] = arm_summary(receipt, rows, cell["target_depth"], reference)
            if row != verified[arm]:
                raise ValueError(f"Cell metrics differ from the {arm} receipt: {path}")
            if arm == "ar":
                reference = rows
        else:
            expected = "ok" if all(row["status"] == "ok" for row in verified.values()) else "partial"
    if status != expected or arms:
        raise ValueError(f"Cell terminal status contradicts its verified arms: {path}")
    return dict(status=status, gpu_uuid=gpu, arms=verified, cell_sha256=sha256_file(path), **memory)


def verify_admission_retry(directory, original, replacement, args, cell, tokens, records):
    if (original["status"] != "failed" or set(original["arms"]) != set(ARMS[1:])
            or any((row["stage"], row["kind"]) != ("arena", "kv_capacity_rejected")
                   for row in original["arms"].values())
            or any((directory / f"{arm}.json.gz").exists() for arm in ARMS)):
        raise ValueError("A LoopFill admission retry requires an original KV rejection before all timing")
    retry_args = argparse.Namespace(**(vars(args) | {"commit": args.retry_commit, "recover_kv_capacity": True}))
    retried = verify_cell(replacement, retry_args, cell, tokens, records)
    if retried["status"] not in ("ok", "partial", "failed"):
        raise ValueError("The selected LoopFill admission retry is not terminal")
    return dict(retried, commit=args.retry_commit, original_runtime_admission=original)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--mixed64-plan", nargs=2, required=True, metavar=("PATH", "SHA256"))
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--commit", required=True, help="Full Git revision of the benchmark snapshot")
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--retry-runs", type=Path,
                        help="Separate directories for Ouro-2.6B B=64 retries after untimed KV admission rejection")
    parser.add_argument("--retry-commit", help="Full Git revision of the retry benchmark snapshot")
    parser.add_argument("--output", type=project_path, required=True)
    parser.add_argument("--csv", type=project_path, required=True)
    args = parser.parse_args()
    if ((args.retry_runs is None) != (args.retry_commit is None)
            or args.retry_runs is not None and args.retry_runs.resolve() == args.runs.resolve()):
        parser.error("Use a separate --retry-runs directory together with --retry-commit")
    if args.output == args.csv or args.output.exists() or args.csv.exists():
        parser.error("Choose new and distinct audit output paths")
    if sha256_file(args.plan) != args.plan_sha256:
        parser.error("The ablation plan checksum differs")
    plan = read_json(args.plan)
    if digest(plan) != digest(build_plan(args.assets, args.cohort, args.mixed64_plan)):
        parser.error("The ablation plan differs from the frozen A800 inputs")
    config = read_json(CONFIG)
    cells = []
    table = []
    for cell in plan["cells"]:
        model, panel, batch = (cell[key] for key in ("model", "workload", "batch"))
        records, _ = paired64.load_cases(config, args.assets, args.cohort if panel == "independent" else None,
                                         model, panel, batch)
        name = f"{model}-{panel}-b{batch}"
        directory = args.runs / name
        verified = verify_cell(directory, args, cell, plan["tokens"], records)
        if args.retry_runs is not None and (args.retry_runs / name / "cell.json").is_file():
            verified = verify_admission_retry(directory, verified, args.retry_runs / name, args, cell,
                                              plan["tokens"], records)
        key = dict(model=model, workload=panel, batch=batch)
        cells.append(dict(**key, **verified))
        for arm in ARMS:
            result = verified["arms"].get(arm, {})
            prior = verified.get("original_runtime_admission", {}).get("arms", {}).get(arm, {})
            state = verified["status"]
            table.append(dict(**key, arm=arm, gpu_uuid=verified.get("gpu_uuid"),
                              status=result.get("status", state if state in ("running", "pending") else "not_run"),
                              **result.get("metrics", {}), speedup=result.get("speedup"),
                              failure_kind=result.get("kind"), stage=result.get("stage"), signal=result.get("signal"),
                              sglang_memory_fraction=verified.get("sglang_memory_fraction"),
                              previous_failure_kind=prior.get("kind"), previous_signal=prior.get("signal")))
    write_json(args.output, dict(kind="loopfill-fixed-n-ablation-audit-v1", plan_sha256=args.plan_sha256,
                                 commit=args.commit, cells=cells))
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("model", "workload", "batch", "arm", "gpu_uuid", "status",
                                "tokens_per_second", "gamma", "rows_per_decode_token", "speedup",
                                "failure_kind", "stage", "signal", "sglang_memory_fraction",
                                "previous_failure_kind", "previous_signal"))
        writer.writeheader()
        writer.writerows(table)


if __name__ == "__main__":
    main()
