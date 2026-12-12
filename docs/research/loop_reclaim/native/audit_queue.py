"""Recompute queue metrics and validate tokens. Use only on the cluster CPU."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
import sys
from document_service import summarize


def audit(path):
    raw = json.loads(path.read_text())
    assert raw["status"] == "ok"
    n, k = len(raw["samples"]), raw["positions"]
    ref = raw["ar_solo"]["tokens"]
    assert len(ref) == n and all(len(a) == k for a in ref)
    groups = defaultdict(list)
    for r in raw["runs"]:
        assert r["tokens"] == ref and r["matches"] == n*k
        assert 0 <= r["hits"] <= r["attempts"] <= n*(k-1)
        assert r["rows"]["head"] == n*k + r["attempts"]
        assert r["rows"]["pre"] == n*k + r["attempts"] - r["hits"]
        assert r["rows"]["core"] >= n*k*8 and r["ticks"] == r["calls"]["core"]
        if r["solo"]:
            assert r["packs"] == r["rows"]
        if r["mode"] == "wait":
            assert all(t % r["interval"] == 0 for t in r["admitted"])
        spacing = r["spacing_ms"]
        assert len(r["emitted_ms"]) == n
        for i, stamps in enumerate(r["emitted_ms"]):
            assert len(stamps) == k and stamps == sorted(stamps)
            assert i*spacing <= r["admitted_ms"][i] <= stamps[0] <= stamps[-1] <= r["ms"]
        for field, x in [("admission", r["admitted_ms"]),
                         ("first", [u[0] for u in r["emitted_ms"]]),
                         ("completion", [u[-1] for u in r["emitted_ms"]])]:
            want = summarize([v - i*spacing for i,v in enumerate(x)])
            for key in want:
                assert abs(want[key]-r[field][key]) <= .0002
        name = r["mode"] + ("-solo" if r["solo"] else "")
        groups[(spacing, name, r["interval"])].append(r)
    output = []
    for (spacing, mode, interval), rows in sorted(groups.items()):
        assert sorted(r["rep"] for r in rows) == list(range(len(rows)))
        def average(fn):
            return round(mean(fn(r) for r in rows), 3)
        output.append(dict(spacing_ms=spacing, mode=mode, interval=interval,
                           n=len(rows), elapsed_ms=average(lambda r:r["ms"]),
                           first_ms=average(lambda r:r["first"]["mean"]),
                           first_p95_ms=average(lambda r:r["first"]["p95"]),
                           completion_ms=average(lambda r:r["completion"]["mean"]),
                           gap_p95_ms=average(lambda r:r["gaps"]["p95"]),
                           packs=average(lambda r:r["packs"]["core"]),
                           ticks=average(lambda r:r["ticks"])))
    return dict(positions=n*k, runs=len(raw["runs"]), matched=n*k*len(raw["runs"]),
                hf_common_prefix=raw["hf_common_prefix"], rows=output)


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2))
