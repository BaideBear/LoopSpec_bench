from types import SimpleNamespace
from unittest import TestCase

import torch

from bench.recurrent.pinned_metadata import PinnedMetadataUploads, set_pinned_metadata


class FakeEvent:
    def __init__(self):
        self.done = False
    def record(self, stream):
        self.stream = stream.cuda_stream
    def query(self):
        return self.done
    def synchronize(self):
        self.done = True


class FakePinned:
    def __init__(self, values, dtype, pinned=True):
        self.value = torch.tensor(values, dtype=dtype)
        self.pinned = pinned
    def is_pinned(self):
        return self.pinned
    def to(self, *, device, non_blocking):
        if not non_blocking:
            raise AssertionError("Expected asynchronous upload")
        return self.value.clone()
    def numel(self):
        return self.value.numel()
    def element_size(self):
        return self.value.element_size()


class PinnedMetadataTests(TestCase):
    def make(self, **kwargs):
        self.stream = 7
        self.events = []
        def event():
            e = FakeEvent()
            self.events.append(e)
            return e
        cuda = SimpleNamespace(current_stream=lambda device: SimpleNamespace(cuda_stream=self.stream),
                               Event=event)
        return PinnedMetadataUploads("cuda", tensor_factory=kwargs.get("factory", FakePinned), cuda=cuda)

    def test_source_storage_survives_until_its_copy_finishes(self):
        uploads = self.make()
        values = [[1, 2], [3, 4]]
        result = uploads.upload(values, torch.int32)
        values[0][0] = 99
        self.assertTrue(torch.equal(result, torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)))
        uploads.upload([5], torch.int64)
        self.events[1].done = True
        uploads.collect()
        self.assertEqual(len(uploads.pending), 2)
        self.assertEqual(uploads.snapshot()["outstanding_bytes"], 24)
        self.events[0].done = True
        uploads.collect()
        self.assertEqual(len(uploads.pending), 0)
        self.assertEqual(uploads.snapshot()["outstanding_bytes"], 0)
        self.assertEqual(uploads.snapshot()["peak_outstanding_bytes"], 24)

    def test_close_waits_before_releasing_sources_and_stream_changes_fail(self):
        uploads = self.make()
        uploads.upload([1], torch.int32)
        self.stream = 8
        with self.assertRaisesRegex(ValueError, "change CUDA streams"):
            uploads.upload([2], torch.int32)
        self.assertEqual(len(uploads.pending), 1)
        uploads.close()
        self.assertTrue(self.events[0].done)
        self.assertEqual(uploads.snapshot()["pending"], 0)

    def test_unpinned_storage_and_mode_change_with_live_requests_are_rejected(self):
        uploads = self.make(factory=lambda v, d: FakePinned(v, d, pinned=False))
        with self.assertRaisesRegex(ValueError, "must be pinned"):
            uploads.upload([1], torch.int64)
        self.assertEqual(len(uploads.pending), 0)
        with self.assertRaisesRegex(ValueError, "between completed arms"):
            set_pinned_metadata(SimpleNamespace(sequences={"request": object()}), True)
