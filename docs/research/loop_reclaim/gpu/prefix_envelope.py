"""Cluster CPU only. Bound kept tokens on the *observed* draft-policy prefixes.

No simulation of a different policy's future states, queue, or wall time.
The upper comparison even lets equal allocation see the best tie-breaks.
"""

import json
from pathlib import Path
import sys

from audit_budget import audit


def even_oracle(cap, demand, budget):
    """Max possible accepted tokens with max-min fair widths, ideal residuals.

    No cost for inactive lanes. Cap widths at known remaining output count
    and 16. A single partial level is assigned to the best recipients.
    """
    assert len(cap) == len(demand) and all(0 <= x <= c <= 16 for x, c in zip(demand, cap))
    if sum(cap) <= budget:
        return sum(demand)
    level = max(j for j in range(17) if sum(min(j, c) for c in cap) <= budget)
    extra = budget - sum(min(level, c) for c in cap)
    return sum(min(level, x) for x in demand) + min(extra, sum(x > level for x in demand))


def envelope(data, key="draft-256-256"):
    audit(data)
    cfg, res = data["config"], data["results"]
    n, limit = cfg["batch"], cfg["tokens"]
    _, f, d = key.split("-")
    assert key.startswith("draft-") and int(f) == int(d)
    budget = int(d)
    base = res["native"]
    trial = res[key]
    # Identical greedy ledgers make (lane, emitted count) a prefix ID.
    issued = [0] * n
    lookup = {}
    for row in base["counts"]:
        for i, c in enumerate(row):
            if c:
                lookup[i, issued[i]] = c
                issued[i] += c
    assert issued == [limit] * n
    cursor = [0] * n
    rounds = []
    for j, (a, b) in enumerate(trial["widths"]):
        assert a == b
        row = trial["counts"][j]
        cap = [min(16, limit - k) for k in cursor]
        lo, hi, stress = [], [], []
        common = fixed = projected = reference = used = unknown = live = 0
        for i, (count, width) in enumerate(zip(row, b, strict=True)):
            lower = upper = count
            native = None
            if count:
                live += 1
                native = lookup.get((i, cursor[i]))
                if native is not None:
                    assert min(native, width) == count, (j, i, native, count, width)
                    common += 1
                    used += count
                    reference += native
                    fixed += min(native, budget // n + (i < budget % n))
                    lower = upper = native
                elif count == width:
                    upper = cap[i]
                    unknown += upper > lower
                else:
                    assert count < width
                projected += width
            # Do not infer any cap on an unmatched prefix from its packet.
            stress.append(native if native is not None else cap[i])
            lo.append(lower)
            hi.append(upper)
            cursor[i] += count

        def estimate(demand):
            return dict(
                native=sum(demand),
                fixed=sum(min(m, budget // n + (i < budget % n)) for i, m in enumerate(demand)),
                fair=even_oracle(cap, demand, budget),
            )

        rounds.append(
            dict(
                common=common,
                live=live,
                unknown=unknown,
                common_native=reference,
                common_draft=used,
                common_fixed=fixed,
                actual=sum(row),
                rows=projected,
                low=estimate(lo),
                high=estimate(hi),
                stress_fair=even_oracle(cap, stress, budget),
            )
        )

    def summary(records):
        summary = {k: sum(r[k] for r in records) for k in records[0] if k not in ("low", "high")}
        for k in ("native", "fixed", "fair"):
            summary[k] = [sum(r[end][k] for r in records) for end in ("low", "high")]
            if k != "native":
                summary["gain_pct_" + k] = [
                    round(100 * (summary["actual"] / total - 1), 2)
                    for total in reversed(summary[k])
                ]
        summary["gain_stress_pct"] = round(
            100 * (summary["actual"] / summary["stress_fair"] - 1), 2
        )
        summary["rounds"] = len(records)
        summary["above_fair"] = sum(r["actual"] > r["high"]["fair"] for r in records)
        summary["below_fair"] = sum(r["actual"] < r["low"]["fair"] for r in records)
        return summary

    return dict(all=summary(rounds), initial=summary(rounds[: cfg["rounds"]]))


if __name__ == "__main__":
    for filename in sys.argv[1:]:
        data = json.loads(Path(filename).read_text())
        for key in data["results"]:
            if key.startswith("draft-"):
                print(filename, key, json.dumps(envelope(data, key), sort_keys=True))
