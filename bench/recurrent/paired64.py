"""Input-only, dataset-balanced A800 protocol with no repeated timing cases."""

from collections import Counter, defaultdict
from math import isfinite
from pathlib import Path
from random import Random
from statistics import mean

from bench.common import digest, read_json

from .matrix import CONFIG, independent_batches, sha256_file

PROTOCOL = "shared-a800-sglang-single-pass-v2"
WITNESS_SCHEMA = "divergent-requests-v1"
MAX_CASES = 64
SEED = 20261125
CONTEXT = 2048
MIXED_PLAN = "shared-a800-mixed-batch-64-v1"


def _inputs(path, checksum, model, datasets):
    if sha256_file(path) != checksum:
        raise ValueError(f"Frozen input file digest differs: {path}")
    records = {}
    for row in read_json(path)["records"]:
        key, dataset = row["id"], row["dataset"]
        ids = row["input_ids_by_model"][model]
        if (key != f"{dataset}:{row['index']}" or dataset not in datasets or key in records
                or not ids or any(type(i) is not int or i < 0 for i in ids)
                or digest(ids) != row["input_sha256_by_model"][model]):
            raise ValueError(f"Invalid frozen input: {key}")
        records[key] = (tuple(ids), None)
    if not records:
        raise ValueError("Empty frozen input panel")
    return records


def load_cases(config, assets, cohort, model, workload, batch):
    historical = _inputs(assets / config["canonical"]["path"], config["canonical"]["sha256"],
                         model, config["datasets"])
    if workload == "historical" and cohort is None:
        records = historical
        cases = [(key,) * batch for key in records]
    elif workload == "independent" and cohort is not None:
        records = _inputs(cohort, config["independent_cohort_sha256"], model, config["datasets"])
        count = config["independent_samples_per_dataset"]
        if records.keys() != {f"{dataset}:{i}" for dataset in config["datasets"] for i in range(count)}:
            raise ValueError("Expanded panel differs from the frozen cohort")
        cases = independent_batches(records, historical, config["datasets"], count, batch)
    else:
        raise ValueError("Pass --paired64-cohort only for the independent input panel")
    return records, cases


def execution_slots(cases, datasets):
    """Take at most 64 unique cases, evenly sampling nonexhausted datasets."""
    groups = defaultdict(list)
    seen = set()
    for case in cases:
        if not case or case in seen:
            raise ValueError("Timing cases must be nonempty and unique")
        seen.add(case)
        dataset = case[0].partition(":")[0]
        if dataset not in datasets or any(key.partition(":")[0] != dataset for key in case):
            raise ValueError("A timing batch must belong to one frozen dataset")
        groups[dataset].append(case)
    if not datasets or len(set(datasets)) != len(datasets) or groups.keys() != set(datasets):
        raise ValueError("All datasets need frozen timing batches")
    rng = Random(SEED)
    for dataset in datasets:
        rng.shuffle(groups[dataset])
    slots = []
    for i in range(max(map(len, groups.values()))):
        for dataset in datasets:
            if i < len(groups[dataset]):
                slots.append(groups[dataset][i])
                if len(slots) == MAX_CASES:
                    return slots
    return slots


def batch_budget(batches, capacities):
    """Distribute 64 batch executions evenly, skipping exhausted tiers."""
    quota = dict.fromkeys(batches, 0)
    if sum(capacities.values()) < MAX_CASES:
        raise ValueError("Frozen batch groups cannot support 64 distinct executions")
    while sum(quota.values()) < MAX_CASES:
        for batch in batches:
            if quota[batch] < capacities[batch]:
                quota[batch] += 1
                if sum(quota.values()) == MAX_CASES:
                    break
    return quota


def frozen_slots(plan, config, model, workload, batch, records, cases):
    standard = execution_slots(cases, config["datasets"])
    if plan is None:
        return standard
    path, sha = Path(plan[0]), plan[1]
    if sha256_file(path) != sha:
        raise ValueError("Mixed-batch timing plan checksum differs")
    packet = read_json(path)
    batches = config["batch_sizes"]
    capacities = {b: len(cases) if workload == "historical" else (
        config["independent_samples_per_dataset"] // b * len(config["datasets"])
    ) for b in batches}
    quota = batch_budget(batches, capacities)
    band = packet["models"][model][workload]
    if (packet["protocol"] != MIXED_PLAN or packet["max_executions"] != MAX_CASES
            or packet["seed"] != SEED or packet["matrix_sha256"] != sha256_file(CONFIG)
            or packet["source"] != dict(historical=config["canonical"]["sha256"],
                                        independent=config["independent_cohort_sha256"])
            or {int(b): len(rows) for b, rows in band.items()} != quota):
        raise ValueError("Mixed-batch timing plan does not preserve the 64-run allocation")
    slots = standard[:quota[batch]]
    planned = [{"samples": list(case), "input_sha256": [digest(records[key][0]) for key in case]}
               for case in slots]
    if band[str(batch)] != planned:
        raise ValueError("Frozen timing case ID, order or model inputs differ")
    return slots


def _positive(value):
    return type(value) in (int, float) and isfinite(value) and value > 0


def _arm_hashes(arm, case, records, tokens, slot, share_prompt_kv):
    batch = len(case)
    if ((arm["output_tokens"], arm["decoded_tokens"]) != (batch * tokens, batch * (tokens - 1))
            or len(arm["requests"]) != batch or arm["max_forward_requests"] != batch
            or arm["recurrent_forwards"] < 1 or (batch > 1 and arm["mixed_forwards"] < 1)):
        raise ValueError("Timed arm did not run the planned full batch and token budget")
    seconds, decode = arm["batch_seconds"], arm["decode_seconds"]
    if not (_positive(seconds) and _positive(decode) and decode <= seconds):
        raise ValueError("Invalid timing in paired64 arm")
    reused = batch - len({records[key][0] for key in case}) if share_prompt_kv else None
    if arm.get("reused_prompt_kv_requests") != reused:
        raise ValueError("Prompt KV reuse differs from the paired64 configuration")
    hashes = []
    for i, (row, key) in enumerate(zip(arm["requests"], case, strict=True)):
        ids = records[key][0]
        if (row["request_id"], row["input_tokens"], row["input_sha256"], row["output_tokens"],
            row["latency_scope"]) != (request_id(slot, key, i), len(ids), digest(ids), tokens, "shared_engine"):
            raise ValueError("Timed request differs from its planned input, slot or token budget")
        if any(type(row[k]) not in (int, float) or not isfinite(row[k]) or row[k] < 0
               for k in ("ttft_seconds", "tpot_seconds")):
            raise ValueError("Invalid timing in paired64 request")
        output = row["output_sha256"]
        if not isinstance(output, str) or len(output) != 64 or any(c not in "0123456789abcdef" for c in output):
            raise ValueError("Invalid output fingerprint in paired64 arm")
        hashes.append(output)
    return hashes


def request_id(slot, key, index):
    return f"slot-{slot:02d}/{key}/{index}"


def arm_order(slot, methods):
    arms = ["ar", *methods]
    return arms if slot % 2 == 0 else list(reversed(arms))


def _verify_witnesses(row, hashes, positions, tokens):
    witnesses = row["mismatch_witnesses"]
    if not isinstance(witnesses, list) or len(witnesses) != len(positions):
        raise ValueError("Mismatch witnesses do not cover the divergent requests")
    for witness, (lane, methods) in zip(witnesses, sorted(positions.items()), strict=True):
        if (not isinstance(witness, dict) or type(witness.get("lane")) is not int
                or witness["lane"] != lane or set(witness) != {"lane", "token_ids"}
                or not isinstance(witness["token_ids"], dict)
                or set(witness["token_ids"]) != {"ar", *methods}):
            raise ValueError("Mismatch witness has the wrong lane or arms")
        sequences = witness["token_ids"]
        for arm, ids in sequences.items():
            if (not isinstance(ids, (list, tuple)) or len(ids) != tokens
                    or any(type(i) is not int or i < 0 for i in ids) or digest(ids) != hashes[arm][lane]):
                raise ValueError("Mismatch witness token IDs differ from the output fingerprint")
        for method, first in methods.items():
            observed = next(i for i, (a, b) in enumerate(zip(sequences["ar"], sequences[method], strict=True))
                            if a != b)
            if observed != first:
                raise ValueError("Mismatch witness differs from the reported first token difference")


def verify_slot(row, case, records, tokens, slot, methods, *, share_prompt_kv, require_witnesses=False):
    if (type(row["slot"]) is not int or row["slot"] != slot or tuple(row["samples"]) != case
            or list(row["order"]) != arm_order(slot, methods)
            or set(row["arms"]) != {"ar", *methods} or set(row["first_shared_ar_difference"]) != set(methods)):
        raise ValueError("Invalid single-pass timing slot or arm order")
    hashes = {arm: _arm_hashes(data, case, records, tokens, slot, share_prompt_kv)
              for arm, data in row["arms"].items()}
    valid, positions = {}, defaultdict(dict)
    for method in methods:
        matches = [a == b for a, b in zip(hashes["ar"], hashes[method], strict=True)]
        differences = row["first_shared_ar_difference"][method]
        if (len(differences) != len(matches)
                or any((d is not None if same else type(d) is not int or not 0 <= d < tokens)
                       for d, same in zip(differences, matches, strict=True))):
            raise ValueError("Shared AR comparison does not match the recorded outputs")
        valid[method] = all(matches)
        for lane, first in enumerate(differences):
            if first is not None:
                positions[lane][method] = first
    if "mismatch_witnesses" in row:
        _verify_witnesses(row, hashes, positions, tokens)
    elif require_witnesses:
        raise ValueError("Timing slot lacks its mismatch witness field")
    return valid


def summarize(rows, slots, records, tokens, methods, *, share_prompt_kv, require_witnesses=False):
    n = len(slots)
    if not 0 < n <= MAX_CASES or len(rows) != n or len(set(slots)) != n or not methods:
        raise ValueError("Expected a complete, unique single-pass timing schedule")
    grouped = defaultdict(list)
    for i, (row, case) in enumerate(zip(rows, slots, strict=True)):
        valid = verify_slot(row, case, records, tokens, i, methods, share_prompt_kv=share_prompt_kv,
                            require_witnesses=require_witnesses)
        for method, match in valid.items():
            grouped[method].append((match, row["arms"]))

    def throughput(packets):
        requests = [r for packet in packets for r in packet["requests"]]
        return dict(
            tokens_per_second=sum(p["output_tokens"] for p in packets) / sum(p["batch_seconds"] for p in packets),
            decode_tokens_per_second=sum(p["decoded_tokens"] for p in packets)
            / sum(p["decode_seconds"] for p in packets),
            ttft_ms=1000 * mean(r["ttft_seconds"] for r in requests),
            tpot_ms=1000 * mean(r["tpot_seconds"] for r in requests),
        )

    ar = throughput([row["arms"]["ar"] for row in rows])
    metrics = {}
    for method, executions in grouped.items():
        matched = sum(match for match, _ in executions)
        timings = throughput([arms[method] for _, arms in executions])
        metrics[method] = dict(
            matched_cases=matched, timing=timings, speedup=None if matched != n else {
                metric: timings[metric] / ar[metric]
                for metric in ("tokens_per_second", "decode_tokens_per_second")
            },
        )
    return dict(dataset_slots=dict(Counter(case[0].partition(":")[0] for case in slots)),
                timed_cases=n, ar_executions=n, shared_ar=ar, methods=metrics)
