"""Nonblocking GPU pass samples for the PackLoop admission controller."""
from collections import deque


class CudaPassTimer:
    def __init__(self, stream, pairs, *, check_stream):
        self.stream = stream
        self._free = deque(pairs)
        if not self._free:
            raise ValueError("Pass timer needs at least one event pair")
        self._check_stream = check_stream
        self._pending = deque()
        self._active = None
        self._recording = False
        self.dropped = 0

    @classmethod
    def for_device(cls, device, capacity=16):
        import torch

        if capacity < 1 or torch.device(device).type != "cuda":
            raise ValueError("PackLoop timing requires a CUDA device and event capacity")
        stream = torch.cuda.current_stream(device)
        pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                 for _ in range(capacity)]
        # CUDA events are initialized lazily by their first record. Do it
        # before timed work, and only synchronize once.
        for pair in pairs:
            for event in pair:
                event.record(stream)
        pairs[-1][-1].synchronize()
        return cls(stream, pairs, check_stream=lambda: torch.cuda.current_stream(device) == stream)

    def begin(self):
        if self._recording or not self._check_stream():
            raise ValueError("PackLoop pass timing requires one forward at a time on its CUDA stream")
        self._recording = True
        if self._free:
            self._active = self._free.popleft()
            self._active[0].record(self.stream)
        else:
            self.dropped += 1

    def end(self):
        if not self._recording or not self._check_stream():
            raise ValueError("PackLoop pass timer ended without a matching same-stream start")
        self._recording = False
        if self._active is not None:
            pair = self._active
            pair[1].record(self.stream)
            self._pending.append(pair)
            self._active = None

    def completed(self):
        """Return only samples known complete, in stream order, in seconds."""
        samples = []
        while self._pending and self._pending[0][1].query():
            pair = self._pending.popleft()
            samples.append(pair[0].elapsed_time(pair[1]) / 1000)
            self._free.append(pair)
        return tuple(samples)
