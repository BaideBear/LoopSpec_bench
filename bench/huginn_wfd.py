"""Real Huginn WFD with shared initialization and optional captured R work."""
import time
import torch

from src.decoding.graph_blocks import HuginnGraphAdapter, _capture
from src.decoding.huginn_blocks import HuginnBlocks
from src.decoding.state import WavefrontState
from bench.huginn_state import state_bank


class ControlledHuginnBlocks(HuginnBlocks):
    def __init__(self, *args, seed, **kwargs):
        super().__init__(*args, **kwargs)
        self.initial_bank = state_bank(self.max_seq_len, self._state_dim, self._state_std,
                                       self._state_scale, seed, self.device,
                                       next(self.model.parameters()).dtype)

    def _init_state_prefill(self, batch, length):
        return self.initial_bank[:, :length].expand(batch, -1, -1).clone()

    def _init_state_tokens(self, positions):
        return self.initial_bank[0, positions].clone()


class HuginnBlocksCudaGraph(ControlledHuginnBlocks):
    """Cache only signatures actually visited by the real accept/reject scheduler."""
    def __init__(self, *args, replay_enabled=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.replay_enabled = replay_enabled
        self.graph_cache = None
        self.graph_adapter = None
        self.graphs = {}
        self.graph_setup_seconds = 0.0
        self.graph_replays = 0

    @torch.no_grad()
    def prefill(self, input_ids, T_total, T_draft):
        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)
        if self.graph_cache is None:
            state, logits = super().prefill(input_ids, T_total, T_draft)
            self.graph_cache = state.kv_cache
            self.graph_adapter = HuginnGraphAdapter(self, self.graph_cache)
            return state, logits
        cache = self.graph_cache
        cache.seqlen = {slot: 0 for slot in cache.K}
        cache._seen_tokens = 0
        length = input_ids.shape[1]
        result = self.model(input_ids=input_ids, num_steps=T_total, past_key_values=cache,
                            use_cache=True, input_states=self._init_state_prefill(1, length))
        state = WavefrontState(active=[], committed=[], prefix_len=length, kv_cache=cache,
                               T_total=T_total, T_draft=T_draft,
                               last_committed_position=length - 1)
        return state, result.logits[0, -1].float()

    def _capture_steps(self, steps):
        adapter = self.graph_adapter
        unit = adapter.make_unit(len(steps))
        unit.set_positions([self.max_seq_len - 1] * len(steps))
        output = []

        def run():
            output[:] = [adapter.r_step(unit, unit.x, list(steps), grouped=False)]

        started = time.perf_counter()
        if self.replay_enabled:
            graph, _ = _capture(run)
        else:
            run()
            graph = None
        self.graph_setup_seconds += time.perf_counter() - started
        self.graphs[steps] = unit, graph, output[0]

    @torch.no_grad()
    def _advance_core(self, toks, cache):
        if not toks:
            return
        if cache is not self.graph_cache:
            raise ValueError("Graph KV allocation changed")
        steps = tuple(token.step for token in toks)
        if len(set(steps)) != len(steps):
            raise ValueError("Real WFD wave must have distinct recurrence slots")
        if steps not in self.graphs:
            self._capture_steps(steps)
        unit, graph, output = self.graphs[steps]
        unit.x.copy_(torch.stack([t.hidden for t in toks]).unsqueeze(0))
        unit.e.copy_(torch.stack([t.static_state for t in toks]).unsqueeze(0))
        unit.set_positions([t.position for t in toks])
        if self.replay_enabled:
            graph.replay()
            self.graph_replays += 1
        else:
            output = self.graph_adapter.r_step(unit, unit.x, list(steps), grouped=False)
        snapshot = output[0].clone()
        for index, token in enumerate(toks):
            for layer in range(self.n_core):
                slot = self.n_prelude + token.step * self.n_core + layer
                cache.seqlen[slot] = max(cache.seqlen[slot], token.position + 1)
            token.hidden = snapshot[index]
            token.step += 1

    def graph_statistics(self):
        return dict(wfd_engine="cuda_graph" if self.replay_enabled else "graph_adapter_eager",
                    cuda_graph=self.replay_enabled, graph_count=len(self.graphs),
                    graph_setup_seconds_total=self.graph_setup_seconds,
                    graph_replays_total=self.graph_replays, graph_kv_capacity=self.max_seq_len,
                    initial_state="position_bank_fp32_truncated_then_cast")
