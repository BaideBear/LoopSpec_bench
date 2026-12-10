"""Opt-in tensor storage for the native executor's per-node recurrent state.

Slots use the existing logical KV allocator. Every newly allocated decode node
is initialized before reading; committed/discarded slots keep no tensor views.
This changes storage and copying only, not model arithmetic or policy choices.
"""
import torch


class TensorStateBank:
    def __init__(self, capacity):
        if type(capacity) is not int or capacity < 1:
            raise ValueError('State bank needs a positive logical slot capacity')
        self.capacity = capacity
        self.buffers = {}
        self.work = dict(hidden_rows_stored=0, hidden_rows_gathered=0,
                         injected_rows_stored=0, injected_rows_gathered=0)

    def write(self, kind, slots, values):
        if kind not in ('hidden', 'injected') or values.ndim != 2 or values.shape[0] != slots.numel():
            raise ValueError('State writes require one vector for each destination slot')
        if kind not in self.buffers:
            self.buffers[kind] = values.new_empty((self.capacity, values.shape[1]))
        buffer = self.buffers[kind]
        if values.shape[1] != buffer.shape[1] or values.dtype != buffer.dtype or values.device != buffer.device:
            raise ValueError('State dtype and geometry must remain fixed within one model arena')
        buffer.index_copy_(0, slots, values)
        self.work[kind + '_rows_stored'] += values.shape[0]

    def gather(self, kind, slots):
        result = self.buffers[kind].index_select(0, slots)
        self.work[kind + '_rows_gathered'] += slots.numel()
        return result

    @property
    def allocated_bytes(self):
        return sum(t.numel() * t.element_size() for t in self.buffers.values())
