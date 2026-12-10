"""Choose which requests receive an extra LoopMax block under a row budget."""
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class CohortPlan:
    long: tuple[int, ...]
    short: tuple[int, ...]
    extra_blocks: int
    expected_extra_tokens: float


def plan_cohorts(rates, extra_blocks, *, remaining=None, tokens_per_block=16):
    """Put the highest marginal-rate requests in the two-block cohort.

    ``rates`` is the predicted probability that a request's first block passes
    the shallow gate.  One extra block costs the same rows for every request,
    so the greedy optimum is the descending-rate order.
    """
    if type(extra_blocks) is not int or extra_blocks < 0:
        raise ValueError("Extra block budget must be a nonnegative integer")
    if type(tokens_per_block) is not int or tokens_per_block < 1:
        raise ValueError("Block size must be a positive integer")
    count = len(rates)
    if remaining is not None and len(remaining) != count:
        raise ValueError("Remaining-token lengths must match rates")
    if any(type(rate) not in (int, float) or not isfinite(rate) or not 0 <= rate <= 1
           for rate in rates):
        raise ValueError("Acceptance rates must be finite probabilities")
    eligible = [
        index for index, rate in enumerate(rates)
        if rate > 0 and (remaining is None or remaining[index] >= 2 * tokens_per_block)
    ]
    chosen = () if not extra_blocks else tuple(sorted(
        sorted(eligible, key=lambda index: (-rates[index], index))[:extra_blocks]))
    long_set = set(chosen)
    short = tuple(index for index in range(count) if index not in long_set)
    expected = sum(rates[index] for index in chosen) * tokens_per_block
    return CohortPlan(chosen, short, len(chosen), expected)
