"""Scan oracle and token-posting index for exact LoopFill suffix lookup."""
from __future__ import annotations

from collections import Counter, defaultdict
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
    if not any(tails):
        return ()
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


def _trees_from_matches(matches, first_width, budget):
    """Skip empty or identical tree inputs without changing tie preference."""
    previous = None
    for width, tails in enumerate(matches, first_width):
        cap = min(budget, width)
        # Terminal matches MUST remain in a nonempty candidate's denominator.
        # A bucket containing only terminal matches can never propose an edge.
        if any(tails) and (previous is None or cap != previous[1] or tails != previous[0]):
            yield _candidate_tree(tails, cap)
        previous = (tails, cap)


class SuffixIndex:
    """One posting per token; each posting stays within its original sequence."""

    def __init__(self, *, bigrams=True):
        self._ends = defaultdict(list)
        self._pairs = (defaultdict(list), defaultdict(Counter)) if bigrams else None

    def _append_posting(self, sequence, end):
        token = sequence[end - 1]
        posting = (sequence, end)
        self._ends[token].append(posting)
        if self._pairs is not None and end > 1:
            previous = sequence[end - 2]
            ends, successors = self._pairs
            ends[(previous, token)].append(posting)
            successors[previous][token] += 1

    def append_sequence(self, tokens):
        # Own the sequence so subsequent caller mutations cannot alter history.
        tokens = tuple(tokens)
        for end in range(1, len(tokens) + 1):
            self._append_posting(tokens, end)

    def matching_tails(self, query, width_limit, budget):
        if not width_limit:
            return []
        return self._matching_tails(self._ends.get(query[-1], ()), query, width_limit, budget, 1)

    @staticmethod
    def _matching_tails(postings, query, width_limit, budget, first_width):
        tails = [[] for _ in range(width_limit - first_width + 1)]
        for sequence, end in postings:
            width = first_width
            cap = min(end, width_limit)
            while width < cap and sequence[end - width - 1] == query[-width - 1]:
                width += 1
            tail = sequence[end:end + budget]
            for bucket in range(width - first_width + 1):
                tails[bucket].append(tail)
        return tails

    def _candidate_trees(self, query, width_limit, budget):
        if not width_limit:
            return
        if self._pairs is None:
            yield from _trees_from_matches(self.matching_tails(query, width_limit, budget), 1, budget)
            return
        ends, successors = self._pairs
        # The one-token suffix can only produce one edge. Its denominator
        # still includes terminal matches and its ties prefer the smaller ID.
        counts = successors.get(query[-1])
        if counts:
            token = min(counts, key=lambda key: (-counts[key], key))
            q = counts[token] / len(self._ends[query[-1]])
            yield (SuffixEdge((token,), q, q),)
        if width_limit > 1:
            postings = ends.get((query[-2], query[-1]), ())
            yield from _trees_from_matches(self._matching_tails(postings, query, width_limit, budget, 2), 2, budget)


class LocalSuffixIndex(SuffixIndex):
    """One request's prompt plus committed tokens, never speculative tokens."""

    def __init__(self, prompt):
        # The shared history can outgrow a request by orders of magnitude.
        super().__init__(bigrams=False)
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
            trees = index._candidate_trees(query, width_limit, budget)
        else:
            # Keep the scan path independent of indexed deduplication so it
            # remains a useful oracle. Empty tails never produce a candidate.
            trees = (
                _candidate_tree(tails, min(budget, width))
                for width in range(1, width_limit + 1)
                if any(tails := [sequence[end:end + budget] for sequence in index
                                 for end in range(width, len(sequence) + 1)
                                 if sequence[end - width:end] == query[-width:]])
            )
        for tree in trees:
            total = sum(edge.score for edge in tree)
            if total > best_score:
                best, best_score = tree, total
    return best
