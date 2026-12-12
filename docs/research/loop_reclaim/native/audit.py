"""Validate a v2 native Huginn capture. Run on the cluster, CPU only."""
import gzip
import hashlib
import json
from pathlib import Path
import sys


def read(path):
    meta = json.loads((path / "status.json").read_text())
    assert meta["kind"] == "huginn-trajectory-topk-v2" and meta["status"] == "ok"
    assert meta["verify_greedy"]
    n = meta["positions"] * sum(meta["datasets"].values())
    for field in ("r32_exact_logit_matches", "greedy_reference_matches", "cache_checks"):
        assert meta["controls"][field] == n
    traces = {}
    with gzip.open(path / "positions.jsonl.gz", "rt") as stream:
        for line in stream:
            r = json.loads(line)
            rows = traces.setdefault(r["sample_id"], [])
            assert r["offset"] == len(rows)
            assert r["absolute_position"] == r["prompt_length"] + len(rows)
            assert not rows or rows[-1]["target_token"] == r["current_input_token"]
            assert r["target_token"] == r["depths"]["32"]["argmax"]
            rows.append(r)
    assert sum(map(len, traces.values())) == n
    assert all(len(t) == meta["positions"] for t in traces.values())
    return traces


if __name__ == "__main__":
    path = Path(sys.argv[1])
    rows = sum(read(path).values(), [])
    ties = [r for r in rows if r["depths"]["32"]["ids"][0] != r["target_token"]]
    assert all(r["depths"]["32"]["margin"] == 0 for r in ties)
    print(json.dumps(dict(
        sha256=hashlib.sha256((path / "positions.jsonl.gz").read_bytes()).hexdigest(),
        positions=len(rows),
        topk_first_differs_at_zero_margin=len(ties),
        argmax_matches={d:sum(r["depths"][d]["argmax"] == r["target_token"] for r in rows)
                        for d in rows[0]["depths"]},
    ), indent=2))
