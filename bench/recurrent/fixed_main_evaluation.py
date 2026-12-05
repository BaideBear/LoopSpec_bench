"""Fixed-main checkpoints that preserve classified per-arm failures and keep going."""
from pathlib import Path
from statistics import mean
from hashlib import sha256

from bench.common import digest, write_json
from . import paired64
from .benchmark import measure_shared_slot
from .forest_evaluation import seal, unseal, validate_arm
from .runtime import Request
from .fixed_main_protocol import ORCHESTRATION, verify_measurement_protocol
from scripts.a800_failure import memory_failure


def classify(error):
    line = f"{type(error).__name__}: {error}"
    failure = memory_failure(line)
    if failure:
        return dict(failure, exception=line)
    if line == "RuntimeError: no room for mandatory CopyLoop draft row":
        return dict(kind="native_frontier_capacity_rejected", signal=line, exception=line,
                    native_width_cap=80, cuda_oom_observed=False)
    return None


def carry_binding(directory, header):
    path = Path(directory) / "binding.json"
    if not path.exists():
        raise ValueError("Requested carry directory lacks binding.json; refusing to retime")
    old = unseal(path)
    for field in ("cell", "tokens", "context", "seed", "gpu_uuid",
                  "input_sha256", "original_frozen_sha256", "memory_fraction_static",
                  "runtime", "packloop_costs", "d2_cost_transfer"):
        if digest(old[field]) != digest(header[field]):
            raise ValueError(f"Carried measurement changes {field}")
    for name, checksum in old["sources"].items():
        if (name.startswith("bench/recurrent/") and name != ORCHESTRATION
                and header["sources"].get(name) != checksum):
            raise ValueError(f"Carried measurement changes compute source {name}")
    verify_measurement_protocol(old, header)
    return old


def execute(directory, header, slots, records, tokens, methods, measure, *,
            share_prompt_kv, carry=None):
    directory = Path(directory)
    if directory.exists() and any(directory.iterdir()):
        raise ValueError("Choose a new immutable fixed-main recovery directory")
    original = carry_binding(carry, header) if carry else None
    if original:
        header = dict(header, carried_binding_sha256=digest(original),
                      carried_execution_source=original["code_commit"])
    seal(directory / "binding.json", header)
    binding_sha = digest(header)
    rows, carried_count, failures, prior_attempts = [], 0, [], []
    for slot, case in enumerate(slots):
        root = directory / f"slot-{slot:02d}"
        reqs = [Request(paired64.request_id(slot, k, i), records[k][0], tokens)
                for i, k in enumerate(case)]
        packets, arm_failures = {}, {}
        order = paired64.arm_order(slot, methods)
        for arm in order:
            write_json(directory / "progress.json", dict(slot=slot, arm=arm, stage="measure"))
            key = dict(binding_sha256=binding_sha, slot=slot, arm=arm,
                       request_ids=[r.request_id for r in reqs],
                       input_sha256=[digest(r.prompt) for r in reqs], tokens=tokens)
            path = root / f"{arm}.json.gz"
            old_path = Path(carry) / root.name / path.name if original else None
            previous = sorted((Path(carry) / root.name).glob(f"{arm}.attempt-*.json")) if original else []
            for prior in previous:
                saved_attempt = unseal(prior)
                if saved_attempt["key"] != dict(key, binding_sha256=digest(original)):
                    raise ValueError("Carried attempt belongs to a different input or binding")
                root.mkdir(parents=True, exist_ok=True)
                (root / f"origin-{prior.name}").write_bytes(prior.read_bytes())
                prior_attempts.append(dict(slot=slot, arm=arm, origin_attempt=prior.name,
                    status=saved_attempt["status"], source=original["code_commit"]))
            if old_path and old_path.exists():
                saved = unseal(old_path)
                expected = dict(key, binding_sha256=digest(original))
                if saved["key"] != expected:
                    raise ValueError("Carried arm input or binding differs")
                validate_arm(saved, case, records, tokens, slot, share_prompt_kv)
                origin = dict(sha256=sha256(old_path.read_bytes()).hexdigest(),
                              source=original["code_commit"], newly_timed=False)
                root.mkdir(parents=True, exist_ok=True)
                (root / f"origin-{arm}.json.gz").write_bytes(old_path.read_bytes())
                seal(path, dict(saved, key=key, measurement_origin=origin))
                packets[arm] = saved["timing"], saved["sequences"]
                carried_count += 1
                continue
            # A classified failed attempt was already executed once. Preserve it,
            # and continue the remaining arms without retiming that attempt.
            old_failure = None
            if previous:
                attempt = previous[-1]
                saved_attempt = unseal(attempt)
                expected = dict(key, binding_sha256=digest(original))
                if saved_attempt["key"] != expected:
                    raise ValueError("Carried failure input or binding differs")
                if saved_attempt["status"] == "failed":
                    text = saved_attempt["exception"]
                    failure = memory_failure(text)
                    if text == "RuntimeError: no room for mandatory CopyLoop draft row":
                        failure = classify(RuntimeError("no room for mandatory CopyLoop draft row"))
                    if failure:
                        old_failure = dict(failure, exception=text, newly_attempted=False,
                            source=original["code_commit"], origin_attempt=attempt.name,
                            origin_attempt_sha256=sha256(attempt.read_bytes()).hexdigest())
                    else:
                        raise ValueError("Latest carried failure is unclassified: " + text)
                elif saved_attempt["status"] != "started":
                    raise ValueError("Completed carried attempt lacks its durable arm receipt")
            if old_failure:
                arm_failures[arm] = old_failure
                seal(root / f"{arm}.failure.json", dict(key=key, failure=old_failure))
                continue
            attempt = root / f"{arm}.attempt-000.json"
            seal(attempt, dict(key=key, status="started"))
            try:
                timing, sequences = measure(reqs, arm)
                saved = dict(key=key, timing=timing, sequences=sequences,
                    measurement_origin=dict(source=header["code_commit"], newly_timed=True))
                validate_arm(saved, case, records, tokens, slot, share_prompt_kv)
                seal(path, saved)
                seal(attempt, dict(key=key, status="complete"))
                packets[arm] = timing, sequences
            except BaseException as error:
                failure = classify(error)
                seal(attempt, dict(key=key, status="failed",
                    exception=f"{type(error).__name__}: {error}",
                    failure=failure or dict(kind="runtime_error")))
                if failure is None:
                    raise
                arm_failures[arm] = failure
                seal(root / f"{arm}.failure.json", dict(key=key, failure=failure))
        if "ar" not in packets:
            raise RuntimeError("Shared SGLang AR failed; no speedup can be computed")
        available = [name for name in methods if name in packets]
        row = measure_shared_slot(case, slot, {name: name for name in available},
            records, tokens, lambda requests, name: packets[name])
        paired64.verify_slot(row, case, records, tokens, slot, available,
                             share_prompt_kv=share_prompt_kv, require_witnesses=True)
        row.update(arm_failures=arm_failures, attempted_order=order)
        seal(root / "complete.json.gz", dict(binding_sha256=binding_sha, row=row))
        rows.append(row)
        failures.extend(dict(slot=slot, arm=name, **failure) for name, failure in arm_failures.items())
        print(f"Fixed-main slot {slot + 1}/{len(slots)} saved; classified failures={list(arm_failures)}", flush=True)

    def rates(packets):
        reqs = [r for p in packets for r in p["requests"]]
        return dict(tokens_per_second=sum(p["output_tokens"] for p in packets) /
                    sum(p["batch_seconds"] for p in packets),
                    decode_tokens_per_second=sum(p["decoded_tokens"] for p in packets) /
                    sum(p["decode_seconds"] for p in packets),
                    ttft_ms=1000 * mean(r["ttft_seconds"] for r in reqs),
                    tpot_ms=1000 * mean(r["tpot_seconds"] for r in reqs))
    ar = rates([r["arms"]["ar"] for r in rows])
    metrics = {}
    for name in methods:
        done = [r for r in rows if name in r["arms"]]
        matched = sum(all(v is None for v in r["first_shared_ar_difference"][name]) for r in done)
        timing = rates([r["arms"][name] for r in done]) if done else None
        metrics[name] = dict(completed_cases=len(done), requested_cases=len(slots),
            matched_cases=matched, timing=timing, speedup=(
                {k: timing[k] / ar[k] for k in ("tokens_per_second", "decode_tokens_per_second")}
                if matched == len(slots) else None))
    status = "complete_with_failures" if failures else (
        "ok" if all(v["matched_cases"] == len(slots) for v in metrics.values()) else "mismatch")
    result = dict(header, status=status, cases=rows, classified_failures=failures,
        carried_successful_arms=carried_count,
        carried_attempts=prior_attempts,
        summary=dict(timed_cases=len(slots), ar_executions=len(slots), shared_ar=ar, methods=metrics))
    seal(directory / "result.json.gz", result)
    write_json(directory / "progress.json", dict(stage="complete", status=status))
    return result
