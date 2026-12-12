"""Document routing for the prefilled Huginn queue. No model execution here."""
from dataclasses import dataclass
from bench.common import digest, read_json
from scripts.probe_huginn_trajectory import question_sheet


@dataclass
class Batch:
    ids: list
    docs: list
    owners: list
    suffixes: list

    def validate(self, tail):
        assert len(self.owners) == len(self.suffixes) == len(self.ids)
        assert len(set(self.ids)) == len(self.ids)
        assert set(self.owners) == set(range(len(self.docs)))
        assert all(0 <= len(ids) < 2048 - tail for ids in self.docs)
        assert all(0 < len(ids) < tail for ids in self.suffixes)

    def fingerprints(self):
        return [digest(self.docs[o] + ids) for o, ids in zip(self.owners, self.suffixes, strict=True)]


def make_batch(cohort, model_dir, offset, n, workload):
    data = read_json(cohort)["records"]
    gsm = [r for r in data if r["dataset"] == "gsm8k"]
    if workload in ("sheet", "copies"):
        selected = gsm[offset:offset+n]
        assert len(selected) == n
        prefix, suffix = question_sheet(selected, model_dir)
        copies = 1 if workload == "sheet" else n
        return Batch([r["id"] for r in selected], [prefix]*copies, [r%copies for r in range(n)], suffix)
    if workload == "mixed":
        # Three independent worksheets with the same twelve-question format.
        # Alternate document identities as arrivals enter the queue.
        assert n % 3 == 0
        sheets = [gsm[i:i+12] for i in range(offset, offset+36, 12)]
        assert all(len(s) == 12 for s in sheets)
        xs = [question_sheet(s, model_dir) for s in sheets]
        ids, suffix, owners = [], [], []
        for i in range(n):
            d, j = i%3, i//3
            ids.append(sheets[d][j]["id"])
            suffix.append(xs[d][1][j])
            owners.append(d)
        return Batch(ids,[x[0] for x in xs],owners,suffix)
    if workload == "cold":
        # No cached tokens. Fixed length restriction leaves space for 12
        # new positions in the 128-position private tail without truncation.
        sets = [[x for x in data if x["dataset"] == d and x["index"] >= offset
                 and len(x["input_ids_by_model"]["huginn-3.5b"]) <= 112]
                for d in ("gsm8k","math500","humaneval")]
        selected = [sets[i%3][i//3] for i in range(n)]
        ids = [r["input_ids_by_model"]["huginn-3.5b"] for r in selected]
        assert all(digest(x)==r["input_sha256_by_model"]["huginn-3.5b"]
                   for r,x in zip(selected,ids,strict=True))
        return Batch([r["id"] for r in selected], [[]], [0]*n, ids)
    if workload == "private":
        # Use the frozen prompt as-is. Store its last four tokens in the
        # mutable tail so the prefill split is identical for every arm.
        by_set = [[r for r in data if r["dataset"] == d] for d in ("gsm8k","math500","humaneval")]
        selected = [by_set[i%3][offset+i//3] for i in range(n)]
        ids = [r["input_ids_by_model"]["huginn-3.5b"] for r in selected]
        assert all(digest(x)==r["input_sha256_by_model"]["huginn-3.5b"]
                   for r,x in zip(selected,ids,strict=True))
        return Batch([r["id"] for r in selected], [x[:-4] for x in ids],
                     list(range(n)), [x[-4:] for x in ids])
    raise ValueError(workload)
