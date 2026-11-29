"""Exact, deliberately slow suffix lookup for the LoopFill reference policy."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import heapq


@dataclass(frozen=True)
class SuffixEdge:
    path: tuple[int, ...]
    probability: float
    score: float


def _continuations(tails, path, parent_score):
    by_token = defaultdict(list)
    for tail in tails:
        if tail:
            by_token[tail[0]].append(tail[1:])
    for token, matches in by_token.items():
        q = len(matches) / len(tails)
        yield SuffixEdge(path + (token,), q, parent_score * q), matches


def _candidate_tree(tails, budget):
    frontier = []

    def add_edges(tails, prefix, score):
        for edge, matches in _continuations(tails, prefix, score):
            heapq.heappush(frontier, (-edge.score, edge.path, edge, matches))

    add_edges(tails, (), 1.0)
    result = []
    while frontier and len(result) < budget:
        _, _, edge, matches = heapq.heappop(frontier)
        result.append(edge)
        add_edges(matches, edge.path, edge.score)
    return tuple(result)


def best_suffix_tree(query, local, history, budget: int, max_suffix: int = 64) -> tuple[SuffixEdge, ...]:
    """Select one tree across suffix lengths and indexes, using path frequencies.

    Terminal occurrences count in the conditional denominator but produce no
    outgoing edge. Equal sums prefer local, then the shorter matched suffix.
    """
    if budget < 0 or max_suffix < 1:
        raise ValueError("invalid suffix search bound")
    if budget == 0:
        return ()
    best, best_score = (), 0.0
    for index in ((local,), history):
        for width in range(1, min(max_suffix, len(query)) + 1):
            suffix = query[-width:]
            tails = [
                sequence[start + width:start + width + budget]
                for sequence in index
                for start in range(len(sequence) - width + 1)
                if sequence[start:start + width] == suffix
            ]
            if not tails:
                continue
            tree = _candidate_tree(tails, min(budget, width))
            total = sum(edge.score for edge in tree)
            if total > best_score:
                best, best_score = tree, total
    return best
