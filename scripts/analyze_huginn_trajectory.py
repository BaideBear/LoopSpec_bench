"""Analyze per-depth top-k trajectories: coverage, switch predictability, reranking."""
import argparse
import gzip
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


def auroc(scores, labels):
    """Rank-based AUROC with average ranks for ties."""
    pairs = sorted(zip(scores, labels), key=lambda x: x[0])
    ranks = [0.0] * len(pairs)
    i = 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        rank = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[k] = rank
        i = j + 1
    positives = sum(label for _, label in pairs)
    negatives = len(pairs) - positives
    if not positives or not negatives:
        return None
    rank_sum = sum(rank for rank, (_, label) in zip(ranks, pairs) if label)
    return (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def rank_of(token, ids):
    try:
        return ids.index(token) + 1
    except ValueError:
        return len(ids) + 1


def sigmoid(x):
    if x < -40:
        return 0.0
    if x > 40:
        return 1.0
    return 1 / (1 + math.exp(-x))


def fit_logistic(rows, features, epochs=500, lr=0.5, l2=1e-3):
    means = [sum(r[f] for r in rows) / len(rows) for f in features]
    stds = []
    for f, mean in zip(features, means):
        var = sum((r[f] - mean) ** 2 for r in rows) / len(rows)
        stds.append(math.sqrt(var) or 1.0)
    weights = [0.0] * (len(features) + 1)
    for _ in range(epochs):
        grad = [0.0] * len(weights)
        for row in rows:
            x = [1.0] + [(row[f] - m) / s for f, m, s in zip(features, means, stds)]
            p = sigmoid(sum(w * v for w, v in zip(weights, x)))
            error = p - row["label"]
            for i, v in enumerate(x):
                grad[i] += error * v
        n = len(rows)
        weights[0] -= lr * grad[0] / n
        for i in range(1, len(weights)):
            weights[i] -= lr * (grad[i] / n + l2 * weights[i])
    return weights, means, stds


def score_row(weights, means, stds, features, row):
    x = [1.0] + [(row[f] - m) / s for f, m, s in zip(features, means, stds)]
    return sum(w * v for w, v in zip(weights, x))


def fit_conditional(groups, features, epochs=600, lr=0.1, l2=1e-3):
    flat = [c for group in groups for c in group]
    means = [sum(c[f] for c in flat) / len(flat) for f in features]
    stds = []
    for f, mean in zip(features, means):
        var = sum((c[f] - mean) ** 2 for c in flat) / len(flat)
        stds.append(math.sqrt(var) or 1.0)
    weights = [0.0] * len(features)

    def vector(c):
        return [(c[f] - m) / s for f, m, s in zip(features, means, stds)]

    for _ in range(epochs):
        grad = [0.0] * len(weights)
        used = 0
        for group in groups:
            if not any(c["label"] for c in group):
                continue
            xs = [vector(c) for c in group]
            scores = [sum(w * v for w, v in zip(weights, x)) for x in xs]
            peak = max(scores)
            exps = [math.exp(s - peak) for s in scores]
            total = sum(exps)
            used += 1
            for x, e, c in zip(xs, exps, group):
                error = e / total - c["label"]
                for i, v in enumerate(x):
                    grad[i] += error * v
        if not used:
            break
        for i in range(len(weights)):
            weights[i] -= lr * (grad[i] / used + l2 * weights[i])
    return weights, means, stds


def rerank(rows, depth, prev_depth, features, train_samples):
    train_groups, test_groups = [], []
    for row in rows:
        candidates = build_candidates(row, depth, prev_depth)
        target = row["target_token"]
        for cand in candidates:
            cand["label"] = int(cand["id"] == target)
        group = (candidates, row)
        (train_groups if row["sample_id"] in train_samples else test_groups).append(group)
    if not train_groups or not test_groups:
        return None
    weights, means, stds = fit_conditional([g for g, _ in train_groups], features)

    def score(c):
        x = [(c[f] - m) / s for f, m, s in zip(features, means, stds)]
        return sum(w * v for w, v in zip(weights, x))

    result = dict(baseline_correct=0, reranked_correct=0, switch_total=0,
                  switch_recovered=0, stable_total=0, stable_broken=0, n=0,
                  heuristic_delta_correct=0, heuristic_lp_delta_correct=0)
    for candidates, row in test_groups:
        top1 = row["depths"][str(depth)]["ids"][0]
        target = row["target_token"]
        chosen = max(candidates, key=lambda c: (score(c), c["lp_d"], -c["id"]))
        delta_choice = max(candidates, key=lambda c: (c["delta"], c["lp_d"], -c["id"]))
        lp_delta_choice = max(candidates, key=lambda c: (c["lp_d"] + c["delta"], c["lp_d"], -c["id"]))
        result["n"] += 1
        result["baseline_correct"] += int(top1 == target)
        result["reranked_correct"] += int(chosen["id"] == target)
        result["heuristic_delta_correct"] += int(delta_choice["id"] == target)
        result["heuristic_lp_delta_correct"] += int(lp_delta_choice["id"] == target)
        if top1 != target:
            result["switch_total"] += 1
            result["switch_recovered"] += int(chosen["id"] == target)
        else:
            result["stable_total"] += 1
            result["stable_broken"] += int(chosen["id"] != target)
    result["baseline_accuracy"] = result["baseline_correct"] / result["n"]
    result["reranked_accuracy"] = result["reranked_correct"] / result["n"]
    result["heuristic_delta_accuracy"] = result["heuristic_delta_correct"] / result["n"]
    result["heuristic_lp_delta_accuracy"] = result["heuristic_lp_delta_correct"] / result["n"]
    result["switch_recovery"] = (result["switch_recovered"] / result["switch_total"]
                                 if result["switch_total"] else None)
    result["stable_harm"] = (result["stable_broken"] / result["stable_total"]
                             if result["stable_total"] else None)
    return result


def build_candidates(row, depth, prev_depth):
    cur = row["depths"][str(depth)]
    prev = row["depths"].get(str(prev_depth))
    prev_ids = prev["ids"] if prev else []
    prev_lp = dict(zip(prev_ids, prev["logprobs"])) if prev else {}
    floor = min(cur["logprobs"]) - 2.0
    out = []
    for rank, (token, lp) in enumerate(zip(cur["ids"], cur["logprobs"]), 1):
        p_lp = prev_lp.get(token, floor)
        p_rank = prev_ids.index(token) + 1 if token in prev_ids else len(prev_ids) + 1
        out.append(dict(id=token, lp_d=lp, rank_d=rank, lp_prev=p_lp, rank_prev=p_rank,
                        delta=lp - p_lp, present=float(token in prev_lp),
                        rank_delta=p_rank - rank, is_top1=float(rank == 1),
                        sample_id=row["sample_id"], offset=row["offset"]))
    return out


def summarize(rows, depths):
    result = {}
    for depth in depths:
        if depth == 32:
            continue
        subset = [r for r in rows if str(depth) in r["depths"]]
        n = len(subset)
        stats = dict(n=n, top1=0, cover=Counter(), switch=0, switch_cover=Counter(),
                     ranks=Counter(), margins=[], entropies=[])
        for row in subset:
            entry = row["depths"][str(depth)]
            target = row["target_token"]
            ids = entry["ids"]
            top1 = ids[0]
            stats["top1"] += int(top1 == target)
            rank = rank_of(target, ids)
            stats["ranks"][rank] += 1
            for k in (2, 4, 8):
                stats["cover"][k] += int(rank <= k)
            if top1 != target:
                stats["switch"] += 1
                for k in (2, 4, 8):
                    stats["switch_cover"][k] += int(rank <= k)
            stats["margins"].append(entry["margin"])
            stats["entropies"].append(entry["entropy"])
        out = dict(n=n, top1_accuracy=stats["top1"] / n,
                   coverage={k: stats["cover"][k] / n for k in (2, 4, 8)},
                   switch_rate=stats["switch"] / n,
                   switch_coverage={k: (stats["switch_cover"][k] / stats["switch"]
                                        if stats["switch"] else None) for k in (2, 4, 8)},
                   mean_rank=sum(r * c for r, c in stats["ranks"].items()) / n,
                   rank_hist={str(k): v for k, v in sorted(stats["ranks"].items())},
                   mean_margin=sum(stats["margins"]) / n,
                   mean_entropy=sum(stats["entropies"]) / n)
        switch_labels = [int(r["depths"][str(depth)]["ids"][0] != r["target_token"]) for r in subset]
        out["auroc_margin"] = auroc([-r["depths"][str(depth)]["margin"] for r in subset], switch_labels)
        out["auroc_entropy"] = auroc([r["depths"][str(depth)]["entropy"] for r in subset], switch_labels)
        prev = max((d for d in depths if d < depth), default=None)
        out["prev_depth"] = prev
        if prev is not None:
            changed, delta_margin, delta_prob = [], [], []
            for r in subset:
                cur, old = r["depths"][str(depth)], r["depths"][str(prev)]
                changed.append(float(cur["ids"][0] != old["ids"][0]))
                delta_margin.append(cur["margin"] - old["margin"])
                delta_prob.append(cur["logprobs"][0] - old["logprobs"][0])
            out["auroc_top1_changed"] = auroc(changed, switch_labels)
            out["auroc_delta_margin"] = auroc([-v for v in delta_margin], switch_labels)
            out["auroc_delta_logprob"] = auroc([-v for v in delta_prob], switch_labels)
        result[str(depth)] = out
    return result


def oracle(rows, depths):
    result = {}
    for depth in depths:
        if depth == 32:
            continue
        saved = 0
        recoverable = 0
        for row in rows:
            entry = row["depths"][str(depth)]
            if entry["ids"][0] == row["target_token"]:
                continue
            if row["target_token"] in entry["ids"]:
                recoverable += 1
                saved += 32 - depth
        result[str(depth)] = dict(recoverable=recoverable,
                                  share_recoverable=recoverable / len(rows),
                                  potential_saved_depth_per_token=saved / len(rows),
                                  potential_saved_fraction=saved / (32 * len(rows)))
    return result


def dataset_breakdown(rows, depth, depths, datasets):
    return {d: summarize([r for r in rows if r["dataset"] == d], depths)[str(depth)]
            for d in datasets}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in gzip.open(args.input, "rt")]
    depths = sorted({int(d) for r in rows for d in r["depths"]})
    samples = sorted({r["sample_id"] for r in rows})
    datasets = sorted({r["dataset"] for r in rows})
    report = dict(kind="huginn-trajectory-analysis-v1", rows=len(rows), samples=len(samples),
                  datasets=datasets, depths=depths, coverage=summarize(rows, depths),
                  oracle=oracle(rows, depths), reranker={})
    # Leave-one-dataset-out reranker: train on two task families, test on the third.
    for depth in (8, 16, 24):
        prev = max(d for d in depths if d < depth)
        folds = {}
        for held in datasets:
            train = {r["sample_id"] for r in rows if r["dataset"] != held}
            folds[held] = rerank(rows, depth, prev, ("lp_d", "rank_d", "lp_prev", "rank_prev",
                                                     "delta", "present", "rank_delta", "is_top1"), train)
        report["reranker"][str(depth)] = folds
    report["per_dataset"] = {str(d): dataset_breakdown(rows, d, depths, datasets) for d in (8, 16, 24)}
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["coverage"], indent=2))


if __name__ == "__main__":
    main()
