"""Same-process CPU A/B for recurrent admission, with no model or GPU calls."""
import argparse
from collections import deque
from dataclasses import asdict
from hashlib import sha256
from itertools import count
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bench.common import digest
from bench.recurrent import runtime
from bench.recurrent.policies import GreedyPipeline


class NoModelExecutor:
    def __init__(self, *, keep_admissions):
        self.admissions = [] if keep_admissions else None

    def prefill(self, batch):
        if self.admissions is not None:
            self.admissions.append(tuple(p.request.request_id for p in batch))
        return {p.request.request_id: runtime.Readout(p.request.prompt[-1]) for p in batch}

    def advance(self, batch):
        return {lane.key: runtime.Readout((lane.token + 1) % 1024) for lane in batch if lane.readout is not None}

    def retain(self, retention):
        pass

    def close(self, request_id):
        pass


def base_runtime(ref):
    blob = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{ref}:bench/recurrent/runtime.py"])
    module = ModuleType("bench.recurrent._queue_baseline")
    sys.modules[module.__name__] = module
    exec(compile(blob, f"{ref}:bench/recurrent/runtime.py", "exec"), module.__dict__)
    return module, sha256(blob).hexdigest()


def run(mod, *, batch, conversations, tokens, continuous, audit):
    executor = NoModelExecutor(keep_admissions=audit)
    requests = [mod.Request(str(i), (i % 5, i % 16 + 1), tokens)
                for i in range(conversations)]
    later = deque(str(i) for i in range(0, conversations, 6)) if continuous else None

    def followup(request, result):
        # Each turn is kept at fixed budget; tied resident arrivals complete in FIFO order.
        if later and request.request_id == later[0]:
            rid = later.popleft()
            return mod.Request(f"{rid}/1", (*request.prompt, *result.tokens, 9), tokens)

    scheduler = mod.Runtime(executor, batch, batch, clock=count().__next__)
    start = perf_counter()
    result = scheduler.run(requests, lambda r: GreedyPipeline(r, 4), continuous=continuous,
                           on_followup=followup if continuous else None)
    elapsed = perf_counter() - start
    if not audit:
        return elapsed
    assert not later
    assert len(result.requests) == conversations + ((conversations + 5) // 6 if continuous else 0)
    return digest(dict(result=asdict(result), admission=executor.admissions))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--batches", nargs="+", type=int, default=(1, 2, 8, 16, 64))
    parser.add_argument("--conversations", type=int, default=480)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if min(*args.batches, args.conversations, args.tokens, args.repeats) < 1 or len(set(args.batches)) != len(args.batches):
        parser.error("Use positive counts and unique batch sizes")
    old, before = base_runtime(args.base)
    after = sha256(Path(runtime.__file__).read_bytes()).hexdigest()
    rows = []
    for kind, batch, size in [("continuous", b, args.conversations) for b in args.batches] + [
        ("fixed", max(args.batches), max(args.batches)),
    ]:
        config = dict(batch=batch, conversations=size, tokens=args.tokens, continuous=kind == "continuous")
        expected, actual = [run(mod, **config, audit=True) for mod in (old, runtime)]
        if expected != actual:
            raise ValueError(f"Queue parity failed: {config}")
        pairs = []
        for repeat in range(args.repeats):
            order = (("before", old), ("after", runtime))
            if repeat % 2:
                order = order[::-1]
            pairs.append({kind: run(mod, **config, audit=False) for kind, mod in order})
        row = dict(kind=kind, **config, parity_sha256=actual, times=pairs,
                   cpu_speedup=median(p["before"] for p in pairs) / median(p["after"] for p in pairs))
        rows.append(row)
    print(json.dumps(dict(base=args.base, before=before, after=after, rows=rows), indent=2))


if __name__ == "__main__":
    main()
