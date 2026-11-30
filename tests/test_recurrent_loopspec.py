from collections import Counter
from pathlib import Path
from runpy import run_path
from unittest import TestCase, skipUnless
from unittest.mock import patch

from bench.recurrent.benchmark import arena_geometry
from bench.recurrent.loopspec import LoopSpec
from bench.recurrent.runtime import Readout, Request, Runtime
from test_recurrent_runtime import OracleExecutor


UPSTREAM = (Path(__file__).resolve().parents[1] /
            "third_party/loopspec/sglang_recurrent/loopspec/pipeline.py")


def predict(prefix, role, seed):
    gold = (sum(i * token for i, token in enumerate(prefix, 1)) * 13 + len(prefix)) % 41
    mode = (len(prefix) + seed + sum(prefix)) % 4
    if role == "q1":
        return gold if mode <= 1 else (gold + 1) % 41
    if role == "q2":
        if mode == 1:
            return (gold + 2) % 41
        return gold if mode in (0, 2) else (gold + 3) % 41
    return gold


def native_trace(module, request, schedule, seed):
    cls = module["PipelineResult"]
    prompt = request.prompt
    first = predict(prompt, "final", seed)

    class Native:
        def __init__(self):
            self.schedule = schedule
            self.paths = {}
            self.cycles = []
            self.events = Counter()

        def should_stop(self, output):
            return len(output) == request.max_new_tokens or output[-1] in request.eos_ids

        def forward(self, lanes):
            self.cycles.append(tuple((row.stage, row.index, row.token, row.branch, row.parent_branch)
                                     for row in lanes))
            results = []
            for row in lanes:
                if row.stage == 0:
                    base = prompt if row.parent_branch is None else self.paths[row.parent_branch]
                    self.paths[row.branch] = base + (row.token,)
                role = schedule.endpoint_kinds.get(row.stage + schedule.step_size - 1)
                token = predict(self.paths[row.branch], role, seed)
                proposed = role == "q1" or (role == "q2" and token != row.first_token)
                accepted = None
                if role == "q2" and not proposed:
                    self.events["duplicate_q2"] += 1
                if role == "final":
                    if token == row.first_token:
                        accepted = schedule.proposal_stage
                        self.events["q1"] += 1
                    elif token == row.second_token:
                        accepted = schedule.second_stage
                        self.events["q2"] += 1
                    else:
                        self.events["miss"] += 1
                results.append(cls(row.branch, token, proposed, accepted_stage=accepted,
                                   proposal_action="argmax" if role == "q2" and proposed else None))
            return results

        def retain_branches(self, lanes, accepted_stage=None):
            pass

    native = Native()
    if first in request.eos_ids:
        return (first,), [], Counter()
    tokens = module["continue_pipelined"](first, request.max_new_tokens, native)
    return tuple(tokens), native.cycles, native.events


class TraceExecutor(OracleExecutor):
    def __init__(self, policies, seeds):
        super().__init__()
        self.policies = policies
        self.seeds = seeds

    def prefill(self, batch):
        super().prefill(batch)
        return {p.request.request_id: Readout(predict(p.request.prompt, "final", self.seeds[p.request.request_id]))
                for p in batch}

    def advance(self, batch):
        result = super().advance(batch)
        for row in batch:
            owner = row.key[0]
            policy = self.policies[owner]
            level = row.loop + 1
            if row.readout is None:
                assert level not in (*policy.draft_depths, policy.depth), row
                continue
            expected_role = "target" if level == policy.depth else "draft"
            assert level in (*policy.draft_depths, policy.depth) and row.readout == expected_role, row
            assert row.iterations == 1, row
            role = {policy.depth: "final", policy.stride: "q1", policy.q2_depth: "q2"}[level]
            result[row.key] = Readout(predict(self.nodes[row.key][0], role, self.seeds[owner]))
        return result


@skipUnless(UPSTREAM.is_file(), "Initialize the pinned LoopSpec submodule for differential tests")
class LoopSpecTraceTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.upstream = run_path(str(UPSTREAM))

    def test_row_bound_matches_pinned_schedule(self):
        request = Request("bound", (0,), 20)
        for depth in range(2, 33):
            for stride in range(1, depth):
                if depth % stride:
                    continue
                for second in (None, *range(2, depth // stride)):
                    with self.subTest(depth=depth, stride=stride, second=second):
                        schedule = self.upstream["PipelineSchedule"](depth, stride, second)
                        self.assertEqual(LoopSpec(request, depth, stride, second).max_rows, schedule.max_rows)

    def test_arena_admits_the_pinned_54_row_dual_frontier(self):
        request = Request("r", (0, 1), 40)
        cases, records = [("r",)], {"r": (request.prompt, ())}
        rows, capacity = arena_geometry(
            cases, records, batch=1, depth=8, draft=1, tokens=request.max_new_tokens,
            methods=("loopspec_dual",), loopfill_nodes=16,
        )
        schedule = self.upstream["PipelineSchedule"](8, 1, 2)
        self.assertEqual((rows, capacity), (schedule.max_rows, len(request.prompt) + 40 + schedule.max_rows))

        def distinct_drafts(prefix, role, _seed):
            return (prefix[-1] + (2 if role == "q2" else 1)) % 4

        policy = LoopSpec(request, 8, 1, 2)
        policies = {"r": policy}
        executor = TraceExecutor(policies, {"r": 0})
        with patch(f"{__name__}.predict", side_effect=distinct_drafts):
            expected, trace, _ = native_trace(self.upstream, request, schedule, 0)
            result = Runtime(executor, 1, rows).run([request], lambda r: policies[r.request_id])
        self.assertEqual(result.max_width, 54)
        self.assertEqual(result.max_width, max(map(len, trace)))
        self.assertEqual(result.requests["r"].tokens, expected)

    def test_real_packed_cycles_match_pinned_loop_spec(self):
        events = Counter()
        for depth, stride, second in ((4, 1, 2), (4, 2, None), (8, 2, 3), (6, 3, None)):
            with self.subTest(depth=depth, stride=stride, q2=second):
                requests = [
                    Request(str(i), tuple(range(1, i + 2)), (21, 30, 1, 11, 2, 9)[i],
                            frozenset({8}) if i == 3 else frozenset())
                    for i in range(6)
                ]
                schedule = self.upstream["PipelineSchedule"](depth, stride, second)
                policies = {r.request_id: LoopSpec(r, depth, stride, second) for r in requests}
                seeds = {r.request_id: i * 7919 for i, r in enumerate(requests)}
                executor = TraceExecutor(policies, seeds)
                report = Runtime(executor, len(requests), schedule.max_rows * len(requests)).run(
                    requests, lambda r: policies[r.request_id])
                self.assertGreater(report.mixed_forwards, 0)
                for req in requests:
                    tokens, cycles, stats = native_trace(self.upstream, req, schedule, seeds[req.request_id])
                    events.update(stats)
                    actual_cycles = []
                    issued_steps = issued_rows = 0
                    for batch in executor.batches:
                        rows = [row for row in batch if row.key[0] == req.request_id]
                        if not rows:
                            continue
                        issued_steps += 1
                        issued_rows += len(rows)
                        if rows[0].loop % stride == 0:
                            actual_cycles.append(tuple(
                                (row.loop, row.position - len(req.prompt) + 1, row.token,
                                 row.key[1], row.parent[1] if row.parent is not None else None)
                                for row in rows
                            ))
                    actual = report.requests[req.request_id]
                    self.assertEqual(actual.tokens, tokens)
                    self.assertEqual(actual_cycles, cycles)
                    self.assertEqual(actual.loop_steps, issued_steps)
                    self.assertEqual(actual.loop_rows, issued_rows)
        self.assertTrue(all(events[key] for key in ("q1", "q2", "miss", "duplicate_q2")), events)

    def test_different_request_strides_share_compatible_forwards(self):
        requests = [
            Request("dual", (1,), 15), Request("single", (1, 2, 3), 20),
            Request("later", (2, 5), 6, arrival_tick=3),
        ]
        schedules = {"dual": (8, 2, 2), "single": (8, 4, None), "later": (8, 1, 4)}
        policies = {r.request_id: LoopSpec(r, *schedules[r.request_id]) for r in requests}
        seeds = {r.request_id: 5 for r in requests}
        executor = TraceExecutor(policies, seeds)
        report = Runtime(executor, 2, 32).run(requests, lambda r: policies[r.request_id], continuous=True)
        self.assertGreater(report.mixed_forwards, 0)
        self.assertEqual(report.mixed_forwards, sum(len({row.key[0] for row in b}) > 1 for b in executor.batches))
        self.assertEqual(executor.admissions, [("dual", "single"), ("later",)])
        for r in requests:
            args = schedules[r.request_id]
            tokens, _, _ = native_trace(self.upstream, r, self.upstream["PipelineSchedule"](*args), seeds[r.request_id])
            self.assertEqual(report.requests[r.request_id].tokens, tokens)
