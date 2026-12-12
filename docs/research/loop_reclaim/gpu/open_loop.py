"""Open-loop GPU experiment in an in-process SGLang executor, no network stack.

17 persistent streams plus 1 visitor decode lane. Two independent visitor KV
slots let an arrived job prefill while the preceding visitor is generating.
Only already-arrived jobs are visible to the dispatcher. Wall time includes
scheduling, rebinds, graph replays and copying each emitted packet to CPU.
"""

import argparse
import json
import os
from pathlib import Path
import random
import time
from types import SimpleNamespace

import torch
from harness import launch, allocate, prefill
from long_prefill import LongWork, Unified, make_inputs
from matched import fingerprint
from pair import encode
from open_policy import CAPS, POLICIES, TRACES, chunk, deep_cap


def planned_widths(trace, policies):
    widths = {1}
    for _, size, _ in trace:
        for policy in policies:
            todo = [(0, 0)]
            seen = set()
            while todo:
                ready, index = todo.pop()
                if (ready, index) in seen or ready == size:
                    continue
                seen.add((ready, index))
                for last in [None, 50, 250]:
                    w = chunk(policy, size, ready, last, index)
                    assert 1 <= w <= size - ready
                    widths.add(w)
                    todo.append((ready + w, index + 1))
    return sorted(widths)


class Stream:
    def __init__(self, cache, args):
        self.rt = rt = cache.runtime
        self.trace = TRACES[args.trace]
        self.n = n = 18
        self.p = max(t[1] for t in self.trace)
        prompts, whole, _ = make_inputs(
            rt,
            SimpleNamespace(
                active=n - 1, offset=args.offset, tile=sum(t[1] for t in self.trace), rounds=1
            ),
        )
        self.jobs = list(whole.split([t[1] for t in self.trace]))
        self.b = max(self.jobs, key=len)
        self.sig = fingerprint([t.tolist() for t in prompts + self.jobs])
        self.lengths = [len(t) for t in prompts]
        # Allocate separate dummy rows to avoid aliasing the filler or live KV.
        self.limit = (15100 - sum(self.lengths) - 2 * (self.p + 64) - 32) // (n - 1)
        assert self.limit >= 300
        layout = [k + self.limit for k in self.lengths] + [17, 1, self.p + 64, self.p + 64]
        slots = allocate(rt, layout)
        self.slots = slots[-2:]
        self.rows = rows = slots[:-2]
        self.initial = rt._tensor(self.lengths + [1], torch.int32)
        self.anchor = torch.cat(
            [
                prefill(rt, rows[j : min(j + 4, n - 1)], prompts[j : j + 4])
                for j in range(0, n - 1, 4)
            ]
            + [prefill(rt, [rows[-2]], [whole[:1]])]
        )
        self.pipe = Unified(self)
        self.prompts = prompts

    def check(self, ledger, answers):
        # A's original KV remains intact. Regenerate each B prompt and check its
        # first token and every emitted continuation without speculative decoding.
        n = self.n - 1
        ctx = SimpleNamespace(
            rt=self.rt, n=n, anchor=self.anchor[:n], rows=self.rows[:n], initial=self.initial[:n]
        )
        errs = LongWork.validate(ctx, ledger)
        for i, (prompt, answer) in enumerate(zip(self.jobs, answers, strict=True)):
            row = [self.slots[0]]
            anchor = prefill(self.rt, row, [prompt])
            if int(anchor[0]) != answer[0]:
                errs.append((n + i, 0))
            tmp = SimpleNamespace(
                rt=self.rt,
                n=1,
                anchor=anchor,
                rows=row,
                initial=self.rt._tensor([len(prompt)], torch.int32),
            )
            errs.extend((n + i, j + 1) for _, j in LongWork.validate(tmp, [answer[1:]]))
        return errs

    def capture(self, policies):
        u = self.pipe
        torch.cuda.synchronize()
        start = time.perf_counter()
        before = torch.cuda.memory_allocated()
        u.rows[-1].fill_(self.slots[0])
        for w in planned_widths(self.trace, policies):
            u.shallow(w).replay()
        u.ready.fill_(max(u.fronts))
        for cap in CAPS:
            u.finish(cap)[0].replay()
        torch.cuda.synchronize()
        return dict(
            fronts=sorted(u.fronts),
            deeps=sorted(u.deeps),
            seconds=time.perf_counter() - start,
            graph_allocated_bytes=torch.cuda.memory_allocated() - before,
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        )

    def serve(self, policy, ticks):
        u = self.pipe
        n = self.n
        u.prefix.copy_(self.initial)
        u.anchors.copy_(self.anchor)
        u.rows.copy_(self.rt._tensor(self.rows))
        u.offset.zero_()
        ledger = [[] for _ in range(n - 1)]
        answers = [[] for _ in self.jobs]
        requests = [dict(arrival_ms=t, prompt=p, target=k, emits=[]) for t, p, k in self.trace]
        active = []
        free = list(self.slots)
        next_job = 0
        job = None
        prior = None
        steps = []
        ready = done = index = 0
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        def now():
            return 1000 * (time.perf_counter() - t0)

        for tick in range(ticks):
            assert max(map(len, ledger)) + 16 <= self.limit
            poll = now()
            if (
                job is None
                and free
                and next_job < len(requests)
                and requests[next_job]["arrival_ms"] <= poll
            ):
                job = next_job
                next_job += 1
                slot = free.pop(0)
                requests[job].update(admit_ms=poll, slot=self.slots.index(slot))
                u.ids[n * 16 : n * 16 + len(self.jobs[job])].copy_(self.jobs[job])
                ready = done = index = 0
            visitor = active[0] if active else None
            if visitor is None:
                u.rows[n - 1].fill_(self.rows[-2])
                u.prefix[n - 1].fill_(1)
                u.anchors[n - 1].copy_(self.anchor[-1])
            else:
                r = requests[visitor]
                u.rows[n - 1].fill_(self.slots[r["slot"]])
                u.prefix[n - 1].fill_(r["prompt"] + len(answers[visitor]) - 1)
                u.anchors[n - 1].fill_(answers[visitor][-1])
            if job is None:
                # An isolated placeholder maintains the same graph interface.
                u.rows[n].fill_(self.rows[-1])
                u.ids[n * 16].zero_()
                width = total = 1
                ready = done = 0
            else:
                u.rows[n].fill_(slot)
                total = len(self.jobs[job])
                width = chunk(policy, total, ready, prior, index)
                index += 1
            u.start.fill_(ready)
            u.offset.fill_(done)
            ready += width
            u.ready.fill_(ready)
            graph, stage, _ = u.fronts[width]
            stage.rows.copy_(u.rows)
            graph.replay()
            # Fixed caps do not need a D2H fence between stages.
            if policy == "reserve" and ready < total:
                cap = 383
            else:
                cap = deep_cap(policy, ready, total, done, int(u.count))
            graph, out, stage, _ = u.deeps[cap]
            stage.rows[: n + 1].copy_(u.rows)
            graph.replay()
            u.anchors.copy_(out[2])
            u.prefix.copy_(out[3])
            chunks = encode(out, n)
            prior = int(out[6])
            end = int(out[5])
            assert done < end <= ready and prior + end - done <= cap
            if ready == total:
                assert end == total
            for lane, tokens in zip(ledger, chunks[:-1], strict=True):
                lane.extend(tokens)
            if visitor is not None:
                need = requests[visitor]["target"] - len(answers[visitor])
                emitted = chunks[-1][:need]
                answers[visitor].extend(emitted)
                if len(emitted) == need:
                    free.append(self.slots[requests[visitor]["slot"]])
                    active.pop(0)
            if job is not None and end == total:
                answers[job].append(int(out[4][0]))
                active.append(job)
            stamp = now()
            if visitor is not None:
                requests[visitor]["emits"].append([stamp, len(emitted)])
            if job is not None and end == total:
                requests[job]["emits"].append([stamp, 1])
            steps.append(
                dict(
                    poll_ms=poll,
                    send_ms=stamp,
                    job=job,
                    visitor=visitor,
                    width=width,
                    cap=cap,
                    verify=prior,
                    ready=ready,
                    done=end,
                    a_counts=[len(c) for c in chunks[:-1]],
                )
            )
            done = end
            if end == total:
                job = None
        assert job is None and not active and next_job == len(requests), requests
        assert all(len(ans) == req["target"] for ans, req in zip(answers, requests))
        result = dict(
            wall_ms=stamp,
            steps=steps,
            requests=requests,
            sha=fingerprint([ledger, answers]),
            a_tokens=sum(map(len, ledger)),
            b_tokens=sum(map(len, answers)),
        )
        return result, ledger, answers


def run(cache, args):
    test = Stream(cache, args)
    plans = args.policies.split(",")
    print("CAPTURE", planned_widths(test.trace, plans), test.limit, flush=True)
    graphs = test.capture(plans)
    print("GRAPH", graphs, flush=True)
    seen = {}
    raw = []
    rng = random.Random(472)
    for rep in range(args.pairs):
        rng.shuffle(plans)
        for plan in plans:
            sample, a, b = test.serve(plan, args.ticks)
            if sample["sha"] not in seen:
                seen[sample["sha"]] = test.check(a, b)
            raw.append(dict(policy=plan, rep=rep, **sample))
            print(
                "OPEN",
                rep,
                plan,
                round(sample["wall_ms"], 1),
                sample["a_tokens"],
                sample["sha"][:10],
                len(seen[sample["sha"]]),
                [round(r["emits"][0][0] - r["arrival_ms"]) for r in sample["requests"]],
                flush=True,
            )
    data = dict(
        config=vars(args),
        input_sha=test.sig,
        lengths=test.lengths,
        trace=test.trace,
        graphs=graphs,
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        deterministic=True,
        target_disagreements=seen,
        runs=raw,
    )
    Path(args.output).write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", choices=list(TRACES), default="pressure")
    parser.add_argument("--offset", type=int, default=66)
    parser.add_argument("--pairs", type=int, default=2)
    parser.add_argument("--ticks", type=int, default=24)
    parser.add_argument("--policies", default=",".join(POLICIES))
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    assert 0 <= args.offset <= 111 and set(args.policies.split(",")) <= set(POLICIES)
    assert os.environ.get("RECLAIM_DETERMINISTIC") == "1"
    launch(lambda cache: run(cache, args))
