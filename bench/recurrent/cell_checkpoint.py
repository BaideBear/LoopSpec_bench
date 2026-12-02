"""Atomic, single-writer checkpoints for complete frozen A800 case groups."""
from contextlib import contextmanager
from fcntl import LOCK_EX, LOCK_NB, flock
from hashlib import sha256
import json

from bench.common import digest, read_json, write_json


def _payload_digest(report):
    # Match JSON's key coercion and serialized order, including integer keys
    # such as PackLoop width counters, before and after a disk round trip.
    text = json.dumps(report, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return sha256(text.encode()).hexdigest()


class CellCheckpoint:
    def __init__(self, path, header, cases, *, timing, resume, slot_timing=False):
        self.path, self.header, self.cases = path, header, cases
        self.timing, self.resume = timing, resume
        self.slot_timing = slot_timing
        self.field = "pairs" if timing else "cases"
        self.completed_cases = 0
        self.rows = []

    def _keys(self, index, case):
        if not self.timing:
            return [case]
        setup = self.header["setup"]
        if self.slot_timing:
            return [(case, method, index) for method in setup["methods"]]
        return [(case, method, i) for i in range(setup["repeats"]) for method in setup["methods"]]

    def _observed_keys(self, rows):
        if not self.timing:
            return [tuple(row["samples"]) for row in rows]
        return [(tuple(row["samples"]), row["method"], row["repeat"]) for row in rows]

    @contextmanager
    def open(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.with_suffix(self.path.suffix + ".lock").open("a") as lock:
            try:
                flock(lock, LOCK_EX | LOCK_NB)
            except BlockingIOError as error:
                raise ValueError(f"Another A800 worker owns {self.path}") from error
            if self.resume:
                self._restore()
            elif self.path.exists():
                raise ValueError("Choose a new output path or resume its interrupted cell")
            self._save("running")
            yield self

    def _restore(self):
        report = read_json(self.path)
        if report.get("status") not in ("running", "failed"):
            raise ValueError("Only a nonterminal A800 checkpoint can be resumed")
        if any(digest(report.get(key)) != digest(value) for key, value in self.header.items()):
            raise ValueError("Checkpoint setup differs from this A800 cell")
        if report.pop("checkpoint_sha256", None) != _payload_digest(report):
            raise ValueError("Checkpoint checksum differs; keep the damaged artifact and use a new output")
        count, rows = report.get("completed_cases"), report.get(self.field)
        if type(count) is not int or not 0 <= count <= len(self.cases) or not isinstance(rows, list):
            raise ValueError("Invalid complete-case checkpoint")
        expected = [key for i, case in enumerate(self.cases[:count]) for key in self._keys(i, case)]
        if self._observed_keys(rows) != expected:
            raise ValueError("Checkpoint does not contain an ordered prefix of complete A800 cases")
        self.completed_cases, self.rows = count, rows

    def append(self, rows):
        if (self.completed_cases >= len(self.cases)
                or self._observed_keys(rows) != self._keys(self.completed_cases, self.cases[self.completed_cases])):
            raise ValueError("Cannot checkpoint an out-of-order or partial A800 case")
        self.rows.extend(rows)
        self.completed_cases += 1
        self._save("running")

    def fail(self, **failure):
        self._save("running" if self.timing else "failed", failure=failure)

    def finish(self, status, **fields):
        if self.completed_cases != len(self.cases) or status not in ("ok", "mismatch"):
            raise ValueError("Cannot finalize an incomplete A800 cell")
        write_json(self.path, dict(self.header, status=status, **{self.field: self.rows}, **fields))

    def _save(self, status, **fields):
        data = dict(self.header, status=status, completed_cases=self.completed_cases,
                    **{self.field: self.rows}, **fields)
        write_json(self.path, dict(data, checkpoint_sha256=_payload_digest(data)))
