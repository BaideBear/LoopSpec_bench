"""Input-only, dataset-balanced A800 protocol with a fixed execution budget."""

from collections import Counter, defaultdict
from math import isfinite
from random import Random
from statistics import mean

from bench.common import digest, read_json

from .matrix import independent_batches, sha256_file

PROTOCOL = "shared-a800-sglang-paired64-v1"
EXECUTIONS = 64
SEED = 20261125
CONTEXT = 2048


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
    """Cycle independently per dataset, using each group once before reusing it."""
    groups = defaultdict(list)
    for case in cases:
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
    for i in range(EXECUTIONS):
        round_index, dataset_index = divmod(i, len(datasets))
        batches = groups[datasets[dataset_index]]
        slots.append(batches[round_index % len(batches)])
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


def verify_pair(pair, case, records, tokens, slot, method, *, share_prompt_kv):
    order = ["ar", method] if slot % 2 == 0 else [method, "ar"]
    if (type(pair["slot"]) is not int or type(pair["repeat"]) is not int
            or pair["slot"] != slot or pair["repeat"] != slot or pair["method"] != method
            or tuple(pair["samples"]) != case or list(pair["order"]) != order
            or set(pair["arms"]) != {"ar", method} or pair["both_arms_hf_match"] is not None):
        raise ValueError("Invalid paired64 slot, arm order, or protocol")
    ar, spec = (_arm_hashes(pair["arms"][arm], case, records, tokens, slot, share_prompt_kv)
                for arm in ("ar", method))
    matches = [a == b for a, b in zip(ar, spec, strict=True)]
    differences = pair["first_shared_ar_difference"]
    if (len(differences) != len(matches)
            or any((d is not None if same else type(d) is not int or not 0 <= d < tokens)
                   for d, same in zip(differences, matches, strict=True))
            or pair["strict_match"] is not all(matches) or pair["shared_ar_match"] is not all(matches)):
        raise ValueError("Shared AR comparison does not match the recorded outputs")
    return all(matches)


def summarize(pairs, slots, records, tokens, methods, *, share_prompt_kv):
    if len(slots) != EXECUTIONS or len(pairs) != EXECUTIONS * len(methods) or not methods:
        raise ValueError("Expected exactly 64 complete timing slots per method")
    grouped = defaultdict(list)
    for i, case in enumerate(slots):
        for j, method in enumerate(methods):
            pair = pairs[i * len(methods) + j]
            match = verify_pair(pair, case, records, tokens, i, method, share_prompt_kv=share_prompt_kv)
            grouped[method].append((match, pair["arms"]))
    metrics = {}
    for method, rows in grouped.items():
        matched = sum(match for match, _ in rows)
        arms = {}
        for arm in ("ar", method):
            packets = [pair[arm] for _, pair in rows]
            requests = [r for packet in packets for r in packet["requests"]]
            arms[arm] = dict(
                tokens_per_second=sum(p["output_tokens"] for p in packets) / sum(p["batch_seconds"] for p in packets),
                decode_tokens_per_second=sum(p["decoded_tokens"] for p in packets)
                / sum(p["decode_seconds"] for p in packets),
                ttft_ms=1000 * mean(r["ttft_seconds"] for r in requests),
                tpot_ms=1000 * mean(r["tpot_seconds"] for r in requests),
            )
        metrics[method] = dict(
            matched_pairs=matched, arms=arms, speedup=None if matched != EXECUTIONS else {
                metric: arms[method][metric] / arms["ar"][metric]
                for metric in ("tokens_per_second", "decode_tokens_per_second")
            },
        )
    return dict(dataset_slots=dict(Counter(case[0].partition(":")[0] for case in slots)),
                unique_timed_batches=len(set(slots)),
                timed_pairs_per_method=EXECUTIONS, methods=metrics)
