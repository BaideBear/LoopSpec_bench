"""A local progress-credit surrogate for sparse linear-chain correction.

No calibrated target-acceptance claim is made. Draft log-odds are a proxy;
the exact target still owns every commit. This module is independent of
LoopFill, suffix indexes, trees and cross-request score ranking.
"""
from math import isfinite, log1p

from .runtime import Lane, Retention
from .sparse_chain import SparseFeedbackChain


def credit_log_odds(invested, remaining, depth=32):
    """Threshold from a constant-cycle-cost, one-next-token surrogate."""
    if (type(invested) is not int or type(remaining) is not int
            or invested < 0 or remaining < 1 or invested + remaining > depth):
        raise ValueError("Credit needs causal invested work and positive target remainder")
    return log1p(invested / remaining)


def expected_next_delay(prob_old, prob_new, invested, remaining, depth=32):
    """Delay after the parent's verdict, assuming calibrated exclusive events.

    Both choices first pay the same ``remaining`` parent cycles. These are
    omitted here because they cancel in the local replacement decision.
    """
    credit_log_odds(invested, remaining, depth)
    if (any(type(p) not in (int, float) or not isfinite(p) or not 0 <= p <= 1
            for p in (prob_old, prob_new)) or prob_old + prob_new > 1 + 1e-12):
        raise ValueError("Use two mutually exclusive candidate probabilities")
    return dict(keep=depth-prob_old*(invested+remaining),
                replace=depth-prob_new*remaining)


class SparseCreditChain(SparseFeedbackChain):
    def __init__(self, request, depth=32, draft_depth=8):
        super().__init__(request, depth, draft_depth, progress_guard=False)
        self.credit_rejected = self.credit_replaced = self.discarded_invested_loops = 0
        self.credit_trace = []

    def plan(self):
        # Parent/child identities and actual child logit are supplied to the
        # existing executor. This does not add a vocabulary projection.
        lanes = super().plan()
        return tuple(Lane(lane.key, lane.parent, lane.position, lane.token, lane.loop,
            lane.readout, topk=0,
            compare_token=self.frontier[i+1].token if
                lane.readout == "draft" and i+1 < len(self.frontier) else None)
            for i, lane in enumerate(lanes))

    def step(self, lanes, readouts):
        if len(lanes) != len(self.frontier) or any(
                row.key != lane.key or row.completed != lane.loop
                for row, lane in zip(self.frontier, lanes, strict=True)):
            raise ValueError("Credit correction must advance the complete causal chain")
        old = {row.key for row in self.frontier}
        for index, (row, lane) in enumerate(zip(self.frontier, lanes, strict=True)):
            if lane.readout == "target" and index != 0:
                raise ValueError("Credit chain target completion is out of causal order")
            row.completed += 1
            self.draft_readouts += lane.readout == "draft"
            self.target_readouts += lane.readout == "target"
        for i, (row, lane) in enumerate(zip(self.frontier, lanes, strict=True)):
            if (lane.readout is None or i+1 >= self.width
                    or len(self.output)+i >= self.request.max_new_tokens):
                continue
            decision = readouts[row.key]
            if i+1 < len(self.frontier):
                child = self.frontier[i+1]
                if child.token == decision.token:
                    continue
                if lane.readout == "draft":
                    gap = decision.advantage
                    if gap is None or not isfinite(gap) or gap < 0:
                        raise ValueError("Credit correction needs the real child-vs-winner logit gap")
                    threshold = credit_log_odds(child.completed, self.depth-row.completed, self.depth)
                    replace = gap > threshold
                    if len(self.credit_trace) < 12:
                        self.credit_trace.append(dict(parent=row.key, child=child.key,
                            depth=row.completed, child_completed=child.completed,
                            remaining=self.depth-row.completed, logit_gap=gap,
                            threshold=threshold, replace=replace))
                    if not replace:
                        self.credit_rejected += 1
                        continue
                    self.credit_replaced += 1
                    self.discarded_invested_loops += sum(n.completed for n in self.frontier[i+1:])
                    self.dynamic_replacements += 1
                else:
                    # Full-depth disagreement always wins over sunk credit.
                    self.target_replacements += 1
            self.frontier[i+1:] = [self._birth(decision.token, row)]
            break
        verified = ()
        if self.frontier[0].completed == self.depth:
            root = self.frontier.pop(0)
            verified = (root.key,)
            self._append(readouts[root.key].token)
            if self.stop is not None:
                self.frontier.clear()
        return Retention(verified, tuple(sorted(old.difference(
            verified, (row.key for row in self.frontier)))))

    def credit_diagnostics(self):
        return dict(kind="local-one-token-progress-credit-v1",
            threshold="log1p(child_completed/parent_remaining)",
            target_acceptance_calibrated=False, full_target_override=True,
            credit_rejected=self.credit_rejected, credit_replaced=self.credit_replaced,
            discarded_invested_loops=self.discarded_invested_loops,
            trace=self.credit_trace)
