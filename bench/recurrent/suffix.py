"""Scan oracle and token-posting index for exact LoopFill suffix lookup."""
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


class SuffixIndex:
    """One posting per token; each posting stays within its original sequence."""

    def __init__(self):
        self._ends = defaultdict(list)

    def append_sequence(self, tokens):
        # Own the sequence so subsequent caller mutations cannot alter history.
        tokens = tuple(tokens)
        for end, token in enumerate(tokens, 1):
            self._ends[token].append((tokens, end))

    def matching_tails(self, query, width_limit, budget):
        tails = [[] for _ in range(width_limit)]
        if not width_limit:
            return tails
        for sequence, end in self._ends.get(query[-1], ()):
            width = 1
            cap = min(end, width_limit)
            while width < cap and sequence[end - width - 1] == query[-width - 1]:
                width += 1
            tail = sequence[end:end + budget]
            for bucket in range(width):
                tails[bucket].append(tail)
        return tails


class LocalSuffixIndex(SuffixIndex):
    """One request's prompt plus committed tokens, never speculative tokens."""

    def __init__(self, prompt):
        super().__init__()
        self._sequence = []
        for token in prompt:
            self.append(token)

    def append(self, token):
        self._sequence.append(token)
        self._ends[token].append((self._sequence, len(self._sequence)))

    def append_sequence(self, tokens):
        raise TypeError("append tokens individually to a local suffix index")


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
    width_limit = min(max_suffix, len(query))
    for index in (local if isinstance(local, LocalSuffixIndex) else (local,), history):
        if isinstance(index, SuffixIndex):
            matches = index.matching_tails(query, width_limit, budget)
        else:
            matches = (
                [sequence[end:end + budget] for sequence in index
                 for end in range(width, len(sequence) + 1)
                 if sequence[end - width:end] == query[-width:]]
                for width in range(1, width_limit + 1)
            )
        for width, tails in enumerate(matches, 1):
            if not tails:
                continue
            tree = _candidate_tree(tails, min(budget, width))
            total = sum(edge.score for edge in tree)
            if total > best_score:
                best, best_score = tree, total
    return best
