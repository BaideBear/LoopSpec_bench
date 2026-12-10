"""Budget-aware draft action selection.

The copy survival table is the empirical P(accepted continuation >= L |
longest suffix width = W) measured on 1,536 Huginn greedy positions
(20261210-huginn-trajectory).  It is a prior, not a target-acceptance claim.
"""
from math import isfinite

COPY_SURVIVAL = {
    1: (0.252, 0.142, 0.089, 0.058, 0.043, 0.038, 0.031, 0.031),
    2: (0.544, 0.379, 0.242, 0.148, 0.121, 0.104, 0.104, 0.088),
    3: (0.688, 0.422, 0.257, 0.211, 0.183, 0.183, 0.156, 0.147),
    4: (0.840, 0.713, 0.648, 0.592, 0.542, 0.494, 0.456, 0.419),
}


def copy_survival(width, length):
    """P(at least ``length`` copied tokens are accepted), or 0 outside the table."""
    if width not in COPY_SURVIVAL or length < 1 or length > 8:
        return 0.0
    return COPY_SURVIVAL[width][length - 1]


def expected_copy_tokens(width, length):
    """Expected accepted copied tokens for a run of at most ``length``."""
    if length < 0 or length > 8:
        raise ValueError("Copy length must be in 0..8")
    return sum(copy_survival(width, n) for n in range(1, length + 1))


def copy_length(width, price, max_length=8, survival=None):
    """Choose the copy length maximizing expected tokens minus row price.

    ``price`` is the normalized cost of one extra speculative row in token
    units.  Length 0 means "do not copy"; the proposed token itself is not
    counted here.
    """
    if type(max_length) is not int or not 1 <= max_length <= 8:
        raise ValueError("max_length must be in 1..8")
    if not isfinite(price) or price < 0:
        raise ValueError("Row price must be finite and nonnegative")
    if width not in COPY_SURVIVAL:
        return 0
    best_length, best_value, total = 0, 0.0, 0.0
    for length in range(1, max_length + 1):
        total += survival(width, length) if survival is not None else copy_survival(width, length)
        value = total - price * length
        if value > best_value:
            best_length, best_value = length, value
    return best_length
