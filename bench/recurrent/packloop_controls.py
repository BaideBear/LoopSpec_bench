"""PackLoop §5.1 schedule controls for the shared Ouro engine."""

from itertools import groupby

from .matrix import OURO_DEPTH
from .packloop import PackLoopFixed, _Chain
from .wavefront import WaveFront


PAPER_CONTROLS = ("wave", "wave_screened", "block_q2", "block_q4")
# WaveFront keeps up to depth - 1 younger cells behind its verifying root.
PAPER_WAVEFRONT_TAIL = OURO_DEPTH - 1


class RoundBlock(_Chain):
    """Draft a block serially, then verify it with one packed row per loop."""

    def __init__(self, request, depth, width):
        if width not in (2, 4):
            raise ValueError("PackLoop round block width must be 2 or 4")
        super().__init__(request, depth, 1, packed=True, copy_proposals=False, screen_all=False)
        self.width = width

    def plan(self):
        if self.stop is not None:
            return ()
        groups = iter(groupby(self.frontier, lambda cell: cell.completed))
        loop, group = next(groups)
        ready = tuple(group)
        if loop == 0:
            # No proposal has been screened by the shallow loop in this round.
            return tuple(self._row(0, ready, 1))
        if loop == self.draft_depth and len(ready) < self.width:
            # The previous shallow readout has proposed the next input, if
            # it still fits the generation budget. Drain a short final block.
            tail = next(groups, None)
            if tail is not None:
                tail_loop, cells = tail
                if tail_loop != 0:
                    raise RuntimeError("Round block has a non-shallow draft tail")
                return tuple(self._row(0, cells, 1))
        return tuple(self._row(loop, ready, self.width))


def paper_control_policy(arm, depth):
    if arm == "wave":
        return lambda request: WaveFront(request, depth, 1)
    if arm == "wave_screened":
        return lambda request: PackLoopFixed(request, depth, 1, width=1, block=1, cadence=1, packed=False,
                                             copy_proposals=False, screen_all=True)
    if arm in ("block_q2", "block_q4"):
        return lambda request: RoundBlock(request, depth, int(arm[-1]))
    raise ValueError(f"Unknown PackLoop paper control: {arm}")
