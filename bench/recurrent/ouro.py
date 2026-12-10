"""Indexed Ouro reference executor with real batched projections and attention.

By default, SDPA gathers KV into temporary tensors as a numerical reference.
The optional SGLang kernel reads decode KV directly from the same slot arena.
Prefill, projections, arena planning and scheduling remain eager.
"""
from dataclasses import dataclass, field

import torch
from torch.nn import functional as F

from .runtime import NodeKey, Readout
from .sampling import select_tokens


@dataclass
class _Sequence:
    prefix: list[int]
    last_verified: NodeKey | None = None
    nodes: dict = field(default_factory=dict)


@dataclass
class _NodeState:
    slot: int
    parent: NodeKey | None
    hidden: torch.Tensor | None = None
    completed: int = 0
    injected: torch.Tensor | None = None


def _rotate_half(x):
    left, right = x.chunk(2, dim=-1)
    return torch.cat((-right, left), dim=-1)


def _sdpa(q, k, v, *, causal=False, mask=None):
    output = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
        attn_mask=mask, is_causal=causal, enable_gqa=q.shape[2] != k.shape[2],
    )
    return output.transpose(1, 2)


def _prefill_readouts(logits, batch, *, intervals=None):
    choices = select_tokens(logits, (p.request.sampling.draw(0) if p.request.sampling is not None else None
                                    for p in batch), intervals=intervals)
    return {p.request.request_id: Readout(token)
            for p, token in zip(batch, choices.flatten().tolist(), strict=True)}


def _readout_batch(logits, lanes, *, intervals=None, draft_top2=None):
    choices = select_tokens(logits, (lane.sample for lane in lanes), intervals=intervals)
    topks = [min(lane.topk, logits.shape[-1]) if lane.readout == "draft" else 0 for lane in lanes]
    compares = [lane.compare_token for lane in lanes]
    have_gains = any(token is not None for token in compares)
    max_k = max(topks)
    if not have_gains and not max_k:
        return {lane.key: Readout(token) for lane, token in zip(lanes, choices.flatten().tolist(), strict=True)}

    columns = [choices.int()]
    gains_col = ids_col = probs_col = None
    if have_gains:
        cols = torch.tensor([[token if token is not None else 0] for token in compares],
                            dtype=torch.long, device=logits.device)
        gains = logits.gather(1, choices).float() - logits.gather(1, cols).float()
        gains_col = 1
        columns.append(gains.view(torch.int32))
    if max_k:
        draft_rows = torch.tensor([i for i, k in enumerate(topks) if k], dtype=torch.long, device=logits.device)
        if max_k == 2 and draft_top2 is not None:
            if getattr(draft_top2,'needs_native_argmax',False) is True:
                ids, values = draft_top2(logits,draft_rows,choices.index_select(0,draft_rows))
            else:
                ids, values = draft_top2(logits, draft_rows)
        else:
            scores = logits.index_select(0, draft_rows).float().softmax(dim=-1)
            values, ids = scores.topk(max_k, dim=-1)
        layout = torch.empty((len(lanes), 2 * max_k), dtype=torch.int32, device=logits.device)
        layout.index_copy_(0, draft_rows, torch.cat((ids.int(), values.view(torch.int32)), dim=1))
        ids_col = 1 + int(have_gains)
        probs_col = ids_col + max_k
        columns.append(layout)
    # Preserve float probability/gain bits alongside integer IDs without an
    # FP cast of token IDs or a synchronization for each candidate row.
    host = torch.cat(columns, dim=1).cpu()
    tokens = host[:, 0].tolist()
    gains = host[:, gains_col].contiguous().view(torch.float32).tolist() if have_gains else ()
    ids = host[:, ids_col:probs_col].tolist() if max_k else ()
    probs = host[:, probs_col:].contiguous().view(torch.float32).tolist() if max_k else ()
    return {
        lane.key: Readout(tokens[i], tuple(zip(ids[i][:k], probs[i][:k])) if k else (),
                          gains[i] if compares[i] is not None else None)
        for i, (lane, k) in enumerate(zip(lanes, topks, strict=True))
    }


class OuroExecutor:
    supports_position_sampling = True

    def __init__(self, model, depth: int, capacity: int, *, attention="sdpa", max_rows=None):
        """Use the checkpoint's weights and norm/MLP modules in an indexed R loop."""
        if capacity < 1 or depth < 1:
            raise ValueError("depth and KV capacity must be positive")
        self.model, self.inner = model, model.model
        self.depth, self.capacity = depth, capacity
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self.hq = model.config.num_attention_heads
        self.hkv = model.config.num_key_value_heads
        self.dim = self.inner.layers[0].self_attn.head_dim
        self.indexed_decode = None
        if attention == "sglang_triton":
            from .sglang_attention import SGLangIndexedDecode

            if max_rows is None:
                raise ValueError("SGLang indexed decode requires an explicit max_rows")
            self.indexed_decode = SGLangIndexedDecode(self.device, self.dtype, self.hq, self.dim, max_rows)
        elif attention != "sdpa":
            raise ValueError(f"unknown Ouro attention backend: {attention}")
        shape = (capacity * depth, self.hkv, self.dim)
        self.cache = [(torch.empty(shape, device=self.device, dtype=self.dtype),
                       torch.empty(shape, device=self.device, dtype=self.dtype)) for _ in self.inner.layers]
        self.sequences: dict[str, _Sequence] = {}
        self.free = list(range(capacity - 1, -1, -1))

    def _allocate(self, size):
        if len(self.free) < size:
            raise ValueError(f"Ouro KV arena exhausted: need {size} slots, have {len(self.free)}")
        return [self.free.pop() for _ in range(size)]

    def _indices(self, indices):
        return torch.tensor(indices, dtype=torch.long, device=self.device)

    def _project(self, layer, x, cos, sin):
        h = layer.input_layernorm(x)
        a = layer.self_attn
        b, t, _ = x.shape
        q = a.q_proj(h).view(b, t, self.hq, self.dim)
        k = a.k_proj(h).view(b, t, self.hkv, self.dim)
        v = a.v_proj(h).view(b, t, self.hkv, self.dim)
        return q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin, v

    @staticmethod
    def _finish_layer(layer, x, out):
        x = x + layer.input_layernorm_2(layer.self_attn.o_proj(out.flatten(2)))
        h = layer.post_attention_layernorm(x)
        return x + layer.post_attention_layernorm_2(layer.mlp(h))

    def _rope(self, x, positions):
        cos, sin = self.inner.rotary_emb(x, positions)
        return cos.unsqueeze(2), sin.unsqueeze(2)

    @torch.inference_mode()
    def prefill(self, batch):
        if any(p.total_depth != self.depth for p in batch):
            raise ValueError("Ouro executor requires the same target depth for all requests")
        lengths = [len(p.request.prompt) for p in batch]
        width = max(lengths)
        prompts = []
        live_rows = []
        slots = []
        for index, p in enumerate(batch):
            r = p.request
            if r.request_id in self.sequences:
                raise ValueError("request already owns a KV prefix")
            prefix = self._allocate(lengths[index])
            self.sequences[r.request_id] = _Sequence(prefix)
            slots.extend(prefix)
            prompts.append(r.prompt + (0,) * (width - lengths[index]))
            live_rows.extend(index * width + col for col in range(lengths[index]))
        live_rows, slots = self._indices(live_rows), self._indices(slots)
        x = self.inner.embed_tokens(self._indices(prompts))
        cos, sin = self._rope(x, torch.arange(width, device=self.device).unsqueeze(0))
        for stage in range(self.depth):
            write = stage * self.capacity + slots
            for layer, (kb, vb) in zip(self.inner.layers, self.cache):
                q, k, v = self._project(layer, x, cos, sin)
                kb.index_copy_(0, write, k.flatten(0, 1).index_select(0, live_rows))
                vb.index_copy_(0, write, v.flatten(0, 1).index_select(0, live_rows))
                # Right padding is strictly in the future of every real token.
                x = self._finish_layer(layer, x, _sdpa(q, k, v, causal=True))
            x = self.inner.norm(x)
        last = x[torch.arange(len(batch), device=self.device), self._indices([n - 1 for n in lengths])]
        return _prefill_readouts(self.model.lm_head(last), batch)

    def _decode_routes(self, batch):
        # Reserve all destinations first, so a child can read an ancestor's
        # same-iteration KV without waiting for a distinct recurrent call.
        planned = {lane.key: lane for lane in batch}
        states = []
        for lane in batch:
            seq = self.sequences[lane.key[0]]
            if lane.loop == 0:
                if lane.key in seq.nodes:
                    raise ValueError("node initialization was submitted twice")
                seq.nodes[lane.key] = _NodeState(self._allocate(1)[0], lane.parent)
            state = seq.nodes[lane.key]
            if state.completed != lane.loop or state.parent != lane.parent or lane.loop >= self.depth:
                raise ValueError("lane state, iteration or ancestry mismatch")
            states.append(state)

        routes = []
        for lane, state in zip(batch, states):
            seq = self.sequences[lane.key[0]]
            parent = state.parent
            chain = [state.slot]
            while parent != seq.last_verified:
                if parent is None or parent[0] != lane.key[0]:
                    raise ValueError("node does not descend from its request's verified prefix")
                ancestor = seq.nodes[parent]
                if ancestor.completed <= lane.loop and (
                    parent not in planned or planned[parent].loop != lane.loop
                ):
                    raise ValueError("causal ancestor has not reached this iteration")
                chain.append(ancestor.slot)
                parent = ancestor.parent
            if len(seq.prefix) + len(chain) != lane.position + 1:
                raise ValueError("lane position differs from its causal prefix")
            routes.append((seq.prefix, tuple(reversed(chain))))
        return states, routes

    def _decode_plan(self, batch):
        states, routes = self._decode_routes(batch)
        keys = []
        for lane, (prefix, suffix) in zip(batch, routes, strict=True):
            offset = lane.loop * self.capacity
            keys.append([offset + slot for slot in prefix] + [offset + slot for slot in suffix])
        return states, keys

    @torch.inference_mode()
    def advance(self, batch):
        states, keys = self._decode_plan(batch)
        new_rows = [i for i, state in enumerate(states) if state.hidden is None]
        if new_rows:
            embedded = self.inner.embed_tokens(self._indices([batch[i].token for i in new_rows]))
            for i, hidden in zip(new_rows, embedded):
                states[i].hidden = hidden
        x = torch.stack([state.hidden for state in states]).unsqueeze(1)
        positions = self._indices([lane.position for lane in batch]).unsqueeze(1)
        cos, sin = self._rope(x, positions)
        write = self._indices([row[-1] for row in keys])
        if self.indexed_decode is not None:
            metadata = self.indexed_decode.prepare(keys)
        else:
            lengths = [len(row) for row in keys]
            width = max(lengths)
            # Repeat a valid slot for padding so masked positions never read
            # uninitialized data, even under a math attention kernel.
            read = self._indices([row + [row[-1]] * (width - len(row)) for row in keys])
            valid = torch.arange(width, device=self.device)[None, :] < self._indices(lengths)[:, None]
        for layer, (kb, vb) in zip(self.inner.layers, self.cache):
            q, k, v = self._project(layer, x, cos, sin)
            kb.index_copy_(0, write, k[:, 0])
            vb.index_copy_(0, write, v[:, 0])
            if self.indexed_decode is not None:
                out = self.indexed_decode.forward(q, kb, vb, metadata)
            else:
                out = _sdpa(q, kb[read], vb[read], mask=valid[:, None, None, :])
            x = self._finish_layer(layer, x, out)
        x = self.inner.norm(x)[:, 0]
        for state, hidden in zip(states, x):
            state.hidden = hidden
            state.completed += 1

        rows = [i for i, lane in enumerate(batch) if lane.readout is not None]
        gate = getattr(self, "draft_readout_gate", None)
        deferred = {}
        if gate is not None:
            rows, deferred = gate(x, batch, rows)
        if not rows:
            return deferred
        logits = self.model.lm_head(x.index_select(0, self._indices(rows)))
        output = _readout_batch(logits,[batch[i] for i in rows],draft_top2=getattr(self,'draft_top2',None))
        output.update(deferred)
        return output

    def retain(self, retention):
        for key in retention.verified:
            seq = self.sequences[key[0]]
            node = seq.nodes[key]
            if node.completed != self.depth or node.parent != seq.last_verified:
                raise ValueError("verified nodes must extend the prefix in target order")
            seq.prefix.append(node.slot)
            seq.last_verified = key
            del seq.nodes[key]
        for key in retention.discarded:
            node = self.sequences[key[0]].nodes.pop(key, None)
            if node is not None:
                self.free.append(node.slot)

    def close(self, request_id):
        seq = self.sequences.pop(request_id, None)
        if seq is not None:
            self.free.extend(seq.prefix)
            self.free.extend(node.slot for node in seq.nodes.values())
