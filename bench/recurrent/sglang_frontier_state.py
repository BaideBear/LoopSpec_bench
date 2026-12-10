"""Reuse a full recurrent state tensor while the exact node frontier is stable.

The native core treats injected inputs as read-only. On a changed frontier,
materialize the latest hidden rows before a paused/surviving node is read again.
Node object identity, not request IDs or reusable KV slots, defines a cache hit.
"""


class FrontierStateCache:
    def __init__(self):
        self.states = ()
        self.hidden = self.injected = self.pending = None
        self.work = dict(lookups=0, input_rows=0, hits=0, hit_hidden_rows=0,
                         hit_injected_rows=0, stores=0, stored_rows=0,
                         flushes=0, materialized_hidden_rows=0)

    def take(self, states):
        if self.pending is not None:
            raise RuntimeError('A state lookup must be followed by exactly one store')
        self.work['lookups'] += 1
        self.work['input_rows'] += len(states)
        same = self.hidden is not None and len(states) == len(self.states) and all(
            a is b for a,b in zip(states,self.states)
        )
        if same:
            self.work['hits'] += 1
            self.work['hit_hidden_rows'] += len(states)
            self.work['hit_injected_rows'] += len(states) if self.injected is not None else 0
            result = self.hidden, self.injected
        else:
            self.flush()
            result = None
        self.pending = tuple(states)
        return result

    def store(self, states, hidden, injected=None):
        if (self.pending is None or len(states) != len(self.pending)
                or any(a is not b for a,b in zip(states,self.pending))
                or hidden.shape[0] != len(states)
                or injected is not None and injected.shape[0] != len(states)):
            raise ValueError('State output must match the preceding frontier lookup')
        self.states = self.pending
        self.hidden, self.injected = hidden, injected
        self.pending = None
        self.work['stores'] += 1
        self.work['stored_rows'] += len(states)

    def flush(self):
        if self.hidden is not None:
            for state,row in zip(self.states,self.hidden,strict=True):
                state.hidden = row
            self.work['flushes'] += 1
            self.work['materialized_hidden_rows'] += len(self.states)
        self.states = ()
        self.hidden = self.injected = None

    def clear(self):
        self.flush()
        self.pending = None
