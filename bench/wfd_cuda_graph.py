"""CUDA-graph R primitives for the upstream *real* Ouro WFD scheduler.

Only numerical R work is captured. The original scheduler, greedy verification,
rollback, P and C are retained. Graphs are keyed by actual recurrence depths;
neither acceptance decisions nor wave width are forced.
"""
import itertools
import time

import torch

from src.decoding.graph_blocks import OuroGraphAdapter, _capture
from src.decoding.ouro_blocks import OuroBlocks, create_static_ouro_cache
from src.decoding.state import WavefrontState


class OuroBlocksCudaGraph(OuroBlocks):
    def __init__(self, *args, replay_enabled=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.replay_enabled = replay_enabled
        self.graph_cache = None
        self.graph_adapter = None
        self.graphs = {}
        self.graph_setup_seconds = 0.0
        self.graph_replays = 0
        self.graph_signatures = {}

    def _capture_steps(self, steps):
        """Capture into unused tail positions, leaving the prompt KV intact."""
        adapter = self.graph_adapter
        unit = adapter.make_unit(len(steps))
        # Each row has a distinct recurrence slot. Capture writes only the last
        # position, outside the live prefix. Every real replay overwrites its own
        # position before reading it, and cu_k excludes future stale KV entries.
        unit.set_positions([self.max_seq_len - 1] * len(steps))
        output = []

        def run():
            result = adapter.r_step(unit, unit.x, list(steps), grouped=False)
            output[:] = [result]

        started = time.perf_counter()
        if self.replay_enabled:
            graph, _ = _capture(run)
            self.graph_setup_seconds += time.perf_counter() - started
        else:
            run()
            graph = None
        self.graphs[steps] = (unit, graph, output[0])

    @torch.no_grad()
    def prefill(self, input_ids, T_total, T_draft):
        if self._sharing() or self._adaptive():
            raise NotImplementedError("Graph prototype requires full-depth, separate-slot Ouro")
        assert T_total == self.T_total
        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)
        if self.graph_cache is None:
            self.graph_cache = create_static_ouro_cache(self.model, T_total, self.max_seq_len)
        cache = self.graph_cache
        if cache.max_seq_len != self.max_seq_len:
            raise ValueError("Graph KV capacity must remain fixed across requests")
        # Preserve addresses across requests. Prefill overwrites every valid
        # prompt position; replay lengths exclude stale decode suffixes.
        cache.seqlen = {slot: 0 for slot in cache.K}
        cache._seen_tokens = 0
        length = input_ids.shape[1]
        if length >= self.max_seq_len:
            raise ValueError("Prompt exceeds graph KV capacity")
        x = self.inner.embed_tokens(input_ids)
        cos, sin = self._rope(x, torch.arange(length, device=self.device))
        for step in range(T_total):
            for layer_index, layer in enumerate(self.inner.layers):
                x = self._block_dense(layer, x, cos, sin, cache,
                                      step_idx=step * self.n_layers + layer_index, base_pos=0)
            x = self.inner.norm(x)
        # Keep prefill arithmetic identical to OuroBlocks.prefill.
        logits = self.model.lm_head(x).float()[0, -1]
        state = WavefrontState(active=[], committed=[], prefix_len=length, kv_cache=cache,
                               T_total=T_total, T_draft=T_draft,
                               last_committed_position=length - 1)
        if self.graph_adapter is None:
            self.graph_adapter = OuroGraphAdapter(self, cache)
            # Cover warm-up, steady state and rejection recovery before timing.
            # With four fixed depths there are only 15 distinct ordered subsets.
            for width in range(1, T_total + 1):
                for steps in itertools.combinations(range(T_total - 1, -1, -1), width):
                    self._capture_steps(steps)
        return state, logits

    @torch.no_grad()
    def _advance_one_ut(self, toks, cache):
        if cache is not self.graph_cache:
            raise ValueError("Captured graphs cannot use a different KV allocation")
        steps = tuple(token.step for token in toks)
        if len(set(steps)) != len(steps):
            raise ValueError("Single-wave graph rows must have distinct recurrence slots")
        positions = [token.position for token in toks]
        if any(position < 0 or position >= self.max_seq_len for position in positions):
            raise ValueError("Token exceeds graph KV capacity")
        if steps not in self.graphs:
            self._capture_steps(steps)
        unit, graph, output = self.graphs[steps]
        unit.x.copy_(torch.stack([token.hidden for token in toks]).unsqueeze(0))
        unit.set_positions(positions)
        if self.replay_enabled:
            if graph is None:
                raise RuntimeError("A captured graph is required for replay")
            graph.replay()
            self.graph_replays += 1
        else:
            output = self.graph_adapter.r_step(unit, unit.x, list(steps), grouped=False)
        # ActiveToken copies can outlive the next replay of the same graph.
        # Never let a draft/verification token alias a mutable graph output.
        snapshot = output[0].clone()
        for index, token in enumerate(toks):
            for layer_index in range(self.n_layers):
                slot = token.step * self.n_layers + layer_index
                cache.seqlen[slot] = max(cache.seqlen[slot], token.position + 1)
            token.hidden = snapshot[index]
            token.step += 1
        self.graph_signatures[str(steps)] = self.graph_signatures.get(str(steps), 0) + 1

    def graph_statistics(self):
        return {"wfd_engine": "cuda_graph" if self.replay_enabled else "graph_adapter_eager",
                "cuda_graph": self.replay_enabled,
                "graph_count": sum(graph is not None for _, graph, _ in self.graphs.values()),
                "graph_setup_seconds_total": self.graph_setup_seconds,
                "graph_replays_total": self.graph_replays,
                "graph_kv_capacity": self.max_seq_len,
                "graph_signatures": dict(self.graph_signatures)}
