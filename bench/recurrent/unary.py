"""Restricted linear execution of the existing Ouro unary Forest control.

This is an implementation control, not a new speculative algorithm or a
cross-request allocator. It keeps R1/R2/R3 argmax feedback, exact R4 commits,
no suffix, no target delay and at most three candidates beyond the root.
"""
from .packloop import PackLoopFixed


class UnaryChain(PackLoopFixed):
    def __init__(self, request, depth=4, draft_depth=1, *, packed=False):
        if depth != 4 or draft_depth != 1 or type(packed) is not bool or request.sampling is not None:
            raise ValueError('Unary specialization requires Ouro T4/R1 and an explicit packed boolean')
        super().__init__(request, depth, draft_depth, width=4, block=4, cadence=1,
                         packed=packed, copy_proposals=False, screen_all=True)

    @property
    def max_rows(self):
        return 4
