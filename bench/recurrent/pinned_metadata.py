"""Opt-in ordinary-DECODE uploads with explicit pinned-source DMA lifetimes."""
from collections import deque


class PinnedMetadataUploads:
    def __init__(self, device, *, tensor_factory=None, cuda=None):
        import torch
        self.device = device
        self.cuda = torch.cuda if cuda is None else cuda
        self.factory = tensor_factory or (
            lambda values, dtype: torch.tensor(values, dtype=dtype, device="cpu", pin_memory=True))
        self.pending = deque()
        self.stream = None
        self.work = dict(uploads=0, bytes=0, outstanding_bytes=0, peak_outstanding_bytes=0,
                         peak_pending=0, completed_sources=0)

    def collect(self):
        while self.pending and self.pending[0][1].query():
            source, _, size = self.pending.popleft()
            self.work["outstanding_bytes"] -= size
            self.work["completed_sources"] += 1

    def upload(self, values, dtype):
        stream = self.cuda.current_stream(self.device)
        if self.stream is not None and stream.cuda_stream != self.stream:
            raise ValueError("Metadata mapping ownership cannot change CUDA streams")
        self.stream = stream.cuda_stream
        self.collect()
        source = self.factory(values, dtype)
        if not source.is_pinned():
            raise ValueError("Asynchronous metadata source must be pinned")
        result = source.to(device=self.device, non_blocking=True)
        event = self.cuda.Event()
        event.record(stream)
        size = source.numel() * source.element_size()
        # Never mutate or release this CPU storage until its own DMA event is complete.
        self.pending.append((source, event, size))
        self.work["uploads"] += 1
        self.work["bytes"] += size
        self.work["outstanding_bytes"] += size
        self.work["peak_pending"] = max(self.work["peak_pending"], len(self.pending))
        self.work["peak_outstanding_bytes"] = max(
            self.work["peak_outstanding_bytes"], self.work["outstanding_bytes"])
        return result

    def snapshot(self):
        self.collect()
        return dict(self.work, pending=len(self.pending))

    def close(self):
        for _, event, _ in self.pending:
            event.synchronize()
        self.collect()
        if self.pending:
            raise ValueError("Pinned sources still have in-flight copies")


def set_pinned_metadata(executor, enabled):
    if executor.sequences:
        raise ValueError("Change metadata upload mode only between completed arms")
    bridge = executor.bridge
    previous = getattr(bridge, "metadata_uploader", None)
    if previous is not None:
        previous.close()
    if enabled and bridge.mapping.device.type != "cuda":
        raise ValueError("Pinned metadata uploads require CUDA")
    bridge.metadata_uploader = PinnedMetadataUploads(bridge.mapping.device) if enabled else None
    return bridge.metadata_uploader
