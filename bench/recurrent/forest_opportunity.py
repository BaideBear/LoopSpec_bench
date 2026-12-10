"""Observational recurrent-state tracing, outside performance measurements.

The wrapped controller still makes every scheduling decision. Hindsight
commit labels are diagnostic only and never enter its state or ranking.
"""
from collections import Counter
from .forest import ForestController


def key(value):
    return None if value is None else tuple(value)


def snapshot(policies):
    rows = []
    for policy in policies:
        scores = {node.key: score for node, _, score in policy._walk()}
        for node in policy.nodes.values():
            rows.append(dict(key=list(node.key),
                             parent=None if node.parent is None else list(node.parent),
                             root=node.key == policy.root, completed=node.completed,
                             depth=policy.depth, position=node.position,
                             score=scores[node.key], target_ready=node.target is not None))
    return rows


def dependency_bundle(candidate, states, runnable):
    """Smallest one-core-step ancestor closure, or None if not ready.

    A child at loop j may share this step with an ancestor at j. An ancestor
    behind j cannot catch up in a single step. A parent absent from live states
    is part of the already committed prefix.
    """
    candidate = key(candidate)
    chosen, visiting = set(), set()

    def visit(current):
        if current in chosen:
            return True
        if current in visiting:
            raise ValueError("Cyclic live-node dependency")
        if current not in runnable:
            return False
        visiting.add(current)
        row = states[current]
        parent = key(row["parent"])
        if parent in states:
            gap = states[parent]["completed"] - row["completed"]
            if gap < 0 or gap == 0 and not visit(parent):
                visiting.remove(current)
                return False
        visiting.remove(current)
        chosen.add(current)
        return True

    return chosen if visit(candidate) else None


def matched_choices(rows, runnable, optional_per_request=1, *, remaining=False):
    """Offline one-step comparison, not a wall-time or causal counterfactual."""
    states = {key(row["key"]): row for row in rows}
    runnable = {key(k) for k in runnable}
    roots = {k for k in runnable if states[k]["root"]}
    requests = {k[0] for k in runnable}
    if len(roots) != len(requests):
        raise ValueError("Every request needs one runnable exact root")
    budget = len(roots) + optional_per_request * len(requests)
    chosen = set(roots)

    def rank(k):
        row = states[k]
        score = row["score"]
        if remaining:
            score /= row["depth"] - row["completed"]
        return (-score, row["position"], k)

    for candidate in sorted(runnable - roots, key=rank):
        bundle = dependency_bundle(candidate, states, runnable)
        if bundle is not None and len(chosen | bundle) <= budget:
            chosen.update(bundle)
    return chosen


class OpportunityController(ForestController):
    """Record actual state/commit transitions without changing decisions."""

    def __init__(self, *args, sink, **kwargs):
        self.sink = sink
        self._frame = None
        self._commits = []
        self._trace_steps = 0
        super().__init__(*args, **kwargs)

    def make_policy(self, request):
        policy = super().make_policy(request)
        original = policy._commit_hook

        def committed(root, token):
            if original is not None:
                original(root, token)
            self._commits.append(dict(key=list(root.key), completed=root.completed,
                                      position=root.position, emitted_token=token))

        policy._commit_hook = committed
        return policy

    def prepare(self, policies):
        before = snapshot(policies)
        retention = super().prepare(policies)
        self.sink(dict(kind="prepare", tick=self._trace_steps, before=before,
                       discarded=[list(k) for k in retention.discarded]))
        return retention

    def plan(self, policies):
        # Delegate exactly once: invoking policy.plan() for a second snapshot
        # could repeat gates with mutable feedback bookkeeping.
        groups = super().plan(policies)
        rows = snapshot(policies)
        self._frame = dict(kind="advance", tick=self._trace_steps, before=rows,
                           lanes=[dict(key=list(lane.key), loop=lane.loop,
                                       readout=lane.readout, iterations=lane.iterations)
                                  for group in groups for lane in group])
        self._commits = []
        return groups

    def quiet_horizon(self, policies, groups, limit):
        # This diagnostic intentionally observes every logical step. Its
        # elapsed time is not a candidate throughput measurement.
        return 1

    def observe(self, policies, groups, elapsed):
        super().observe(policies, groups, elapsed)
        if self._frame is None:
            raise RuntimeError("Missing pre-execution snapshot")
        self.sink(dict(self._frame, after=snapshot(policies), commits=self._commits))
        self._frame = None
        self._trace_steps += 1


def summarize(events):
    """Opportunity counts and hindsight work labels; no speedup estimate."""
    counts = Counter()
    stages = Counter()
    request_diversity = Counter()
    committed = set()
    selections = []
    for event in events:
        if event["kind"] == "prepare":
            discarded = {key(k) for k in event["discarded"]}
            counts["prepare_discarded_nodes"] += len(discarded)
            counts["prepare_discarded_invested_rows"] += sum(
                r["completed"] for r in event["before"] if key(r["key"]) in discarded)
            continue
        if event["kind"] != "advance":
            raise ValueError("Unknown trace event")
        counts["steps"] += 1
        states = {key(row["key"]): row for row in event["before"]}
        lanes = {key(lane["key"]): lane for lane in event["lanes"]}
        counts["retained_node_steps"] += len(states)
        counts["cached_target_waiting_node_steps"] += sum(
            r["target_ready"] and r["completed"] == r["depth"] for r in states.values())
        counts["unselected_partial_node_steps"] += sum(
            k not in lanes and 0 < r["completed"] < r["depth"] for k, r in states.items())
        for current, lane in lanes.items():
            if lane["loop"] != states[current]["completed"] or lane["iterations"] != 1:
                raise ValueError("Trace does not describe one physical core step")
            bundle = dependency_bundle(current, states, lanes)
            if bundle is None or not bundle <= lanes.keys():
                raise ValueError("Executed node has an unsatisfied ancestor dependency")
            counts["dependency_bundle_rows"] += len(bundle)
            counts["multirow_bundles"] += len(bundle) > 1
            counts["executed_rows"] += 1
            row = states[current]
            counts["partial_rows"] += 0 < row["completed"] < row["depth"]
            counts["optional_rows"] += not row["root"]
            stages[str(row["completed"])] += 1
        root_stages = {r["completed"] for r in states.values() if r["root"]}
        counts["root_progress_diverse_steps"] += len(root_stages) > 1
        optional_by_request = {}
        for current in lanes:
            if not states[current]["root"]:
                optional_by_request.setdefault(current[0], []).append(states[current]["completed"])
        signatures = {tuple(sorted(optional_by_request.get(k[0], [])))
                      for k in lanes if states[k]["root"]}
        request_diversity[str(len(signatures))] += 1
        counts["optional_progress_diverse_steps"] += len(signatures) > 1
        confidence = matched_choices(event["before"], lanes)
        remaining = matched_choices(event["before"], lanes, remaining=True)
        counts["choice_disagreement_steps"] += confidence != remaining
        counts["choice_symmetric_difference_rows"] += len(confidence ^ remaining)
        selections.append((confidence, remaining))
        for item in event["commits"]:
            if item["completed"] != states[key(item["key"])]["depth"]:
                raise ValueError("A trace commit did not reach full depth")
            committed.add(key(item["key"]))
            counts["commit_events"] += 1
    # These labels use this policy's eventual trajectory. They do not predict
    # a different scheduler's acceptance, elapsed time or eventual throughput.
    for confidence, remaining in selections:
        counts["hindsight_confidence_committed_row_steps"] += len(confidence & committed)
        counts["hindsight_remaining_committed_row_steps"] += len(remaining & committed)
    return dict(counts=counts, executed_stage_histogram=stages,
                per_request_optional_stage_signature_diversity=request_diversity,
                scope="Observed trajectory only; matched hypothetical one-step choices; no causal speedup",
                future_labels_used_by_scheduler=False)
