"""Separate early successor birth from later corrective feedback.

This is a finite research experiment, not an established new algorithm.
It uses a single causal chain and separate coda banks. Full-depth target
verification remains mandatory; the first checkpoint changes draft work.
"""
from .sparse_chain import SparseFeedbackChain


class BirthCorrectionChain(SparseFeedbackChain):
    def __init__(self, request, depth=32, draft_depth=8):
        # Keep the established five-entry resource cap. D8 remains the
        # benchmark label, but actual birth D4 is explicitly reported below.
        super().__init__(request, depth, draft_depth, progress_guard=True)
        self.draft_depths = (4, 16, 24)
        self.width = min(5, max(2, request.max_new_tokens))

    def _suppress(self, index, end):
        # D4 is for birth, not replacement. Later corrections keep the
        # already-declared progress guard; full target cannot be suppressed.
        if end == 4 and index + 1 < len(self.frontier):
            return True
        return super()._suppress(index, end)
