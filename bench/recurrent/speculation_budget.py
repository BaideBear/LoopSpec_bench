"""One load-price policy for copy runs and LoopMax-style block chains."""
from dataclasses import dataclass
from .draft_portfolio import copy_length


@dataclass(frozen=True)
class LoadBudget:
    """Measured breakpoints, not a universal optimum.

    Copy: B1-B16 uses the near-parity 0.10 price, B16-B31 0.25, B32+ 0.50.
    Block: B1-B4 keeps two 16-token blocks; B8+ keeps one.  The thresholds are
    the first measured crossover points and must be recalibrated on new models.
    """

    copy_breakpoints: tuple[tuple[float, float], ...] = (
        (16, 0.10), (32, 0.25), (float("inf"), 0.50))
    block_breakpoints: tuple[tuple[float, int], ...] = (
        (5, 2), (float("inf"), 1))

    def __post_init__(self):
        if any(not (limit > 0) for limit, _ in self.copy_breakpoints):
            raise ValueError("Copy breakpoints must be positive limits")
        if tuple(sorted(self.copy_breakpoints)) != self.copy_breakpoints:
            raise ValueError("Copy breakpoints must be sorted")
        if any(not (limit > 0) for limit, _ in self.block_breakpoints):
            raise ValueError("Block breakpoints must be positive limits")
        if tuple(sorted(self.block_breakpoints)) != self.block_breakpoints:
            raise ValueError("Block breakpoints must be sorted")
        if any(not 0 <= price <= 1 for _, price in self.copy_breakpoints):
            raise ValueError("Copy prices must be in [0, 1]")
        if any(type(depth) is not int or depth < 1 for _, depth in self.block_breakpoints):
            raise ValueError("Block depths must be positive integers")

    @staticmethod
    def _pick(active, breakpoints):
        if type(active) is not int or active < 1:
            raise ValueError("Active request count must be a positive integer")
        for limit, value in breakpoints:
            if active < limit:
                return value
        return breakpoints[-1][1]

    def copy_price(self, active):
        return self._pick(active, self.copy_breakpoints)

    def block_depth(self, active):
        return self._pick(active, self.block_breakpoints)

    def copy_length(self, width, active, max_length=8):
        return copy_length(width, self.copy_price(active), max_length)
