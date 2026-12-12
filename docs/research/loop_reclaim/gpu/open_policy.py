"""Arrival schedule and chunk rules shared by the engine and the CPU evidence checker."""

from math import ceil

# Absolute wall time in ms, prompt tokens, output tokens including the first.
# No arrival is triggered by a scheduler tick or any observed completion.
TRACES = {
    "pressure": [(73, 1338, 16), (618, 892, 16), (1570, 1115, 16)],
    "uneven": [(0, 751, 20), (1010, 1291, 12), (1150, 428, 28), (1890, 942, 16)],
}
POLICIES = ("uniform", "frontload", "reserve", "wide", "history")
# Effective capacities exclude the single mandatory filler row. Up to 288 draft rows before compaction.
CAPS = (289, *range(319, 576, 32), 799, 1599)


def chunk(policy, size, ready, last, index):
    if policy not in POLICIES or not 0 <= ready < size:
        raise ValueError("invalid policy or progress")
    left = size - ready
    steps = ceil(size / 224)
    if policy == "wide":
        return min(left, 288)
    if policy == "history":
        nominal = ceil(size / steps)
        future = steps - index - 1
        low = max(1, nominal - 32, left - (nominal + 32) * future)
        high = min(left, nominal + 32, left - (nominal - 32) * future)
        guess = (
            nominal
            if last is None
            else nominal + (32 if last + nominal <= 351 else -32 if last + nominal > 383 else 0)
        )
        return max(low, min(high, guess))
    if policy == "uniform":
        return min(left, ceil(size / steps))
    # Spread irregular sizes across ticks without changing the number of
    # planned chunks. Move at most 32 extra rows to the first shallow call.
    nominal = ceil(size / steps)
    lead = min(32, size - (steps - 1) * nominal - 1)
    return min(left, nominal + (lead if ready == 0 and steps > 1 else 0))


def deep_cap(policy, ready, total, processed, verify):
    if policy == "reserve" and ready < total:
        return 383
    demand = ready - processed + verify
    return next(cap for cap in CAPS if cap >= demand)
