"""Bounds for a fixed frontier with no intermediate readout or commit events."""


def quiet_horizon(lanes, checkpoints, limit):
    if not lanes or any(lane.readout is not None or lane.sample is not None for lane in lanes):
        return 1
    # Stop BEFORE every configured checkpoint, including a skipped optional
    # logits endpoint: its coda/cache and gate bookkeeping still need a tick.
    return max(1, min(limit, *(min(d for d in checkpoints if d > lane.loop) - lane.loop - 1
                               for lane in lanes)))


def validate_quiet(lanes, checkpoints, iterations):
    if (type(iterations) is not int or iterations < 2
            or quiet_horizon(lanes, checkpoints, iterations) != iterations):
        raise ValueError("Quiet advancement must stop before every readout checkpoint")
