"""Bind sampled decode readouts to the original Ouro bridge and KV commits."""
from contextlib import contextmanager
from hashlib import sha256
from unittest.mock import patch

from bench.common import digest


def _tensor_sha256(value):
    import torch

    raw = value.detach().contiguous().view(torch.uint8).cpu().numpy()
    return sha256(raw.tobytes()).hexdigest()


def target_boundary(executor, path, hidden_in_sha256, hidden_out):
    """Fingerprint values in causal order, independently of allocated slot IDs."""
    import torch

    runner = executor.bridge.runner
    layers = runner.model.attention_layers["recurrent"]
    if not layers or hidden_out.ndim != 1:
        raise ValueError("Expected one Ouro recurrent hidden row and physical attention layers")
    slots = torch.tensor(path, dtype=torch.long, device=hidden_out.device)
    kv = []
    for layer in layers:
        keys, values = runner.token_to_kv_pool.get_kv_buffer(layer.layer_id)
        selected = [cache.index_select(0, slots) for cache in (keys, values)]
        kv.append(dict(
            layer=layer.layer_id, history=[_tensor_sha256(t[:-1]) for t in selected],
            current=[_tensor_sha256(t[-1]) for t in selected],
        ))
    return dict(hidden_in=hidden_in_sha256, hidden_out=_tensor_sha256(hidden_out), kv=kv)


class CommitTrace:
    def __init__(self, executor, audit, *, trace_tensors=False):
        if any(w["index"] <= 0 for w in audit.witnesses.values()):
            raise ValueError("Commit tracing requires decode witnesses, not prefill witnesses")
        self.executor, self.audit = executor, audit
        self.trace_tensors = trace_tensors
        self.active = []
        self.staged = {}
        self.boundaries = {}
        self.pending = {}
        self.committed = {}

    @contextmanager
    def attach(self):
        executor, bridge = self.executor, self.executor.bridge
        core_lanes, stage, retain = bridge.core_lanes, bridge._stage, executor.retain

        def trace_core(lanes, rows, *args, **kwargs):
            self.active = [(i, lane) for i, lane in enumerate(lanes) if lane.readout == "target"]
            self.staged.clear()
            self.boundaries.clear()
            inputs = {}
            if self.trace_tensors:
                hidden_in = args[0] if args else kwargs["hidden"]
                for i, lane in self.active:
                    witness = self.audit.witnesses.get(lane.key[0])
                    if witness is not None and witness["prefix_tokens"] == lane.position + 1:
                        inputs[lane.key] = _tensor_sha256(hidden_in[i])
            result = core_lanes(lanes, rows, *args, **kwargs)
            if inputs:
                for i, lane in self.active:
                    if path := self.staged.get(lane.key):
                        self.boundaries[lane.key] = dict(
                            target_boundary(executor, path, inputs[lane.key], result.hidden[i]),
                            recurrent_rows=len(lanes),
                        )
            return result

        def trace_stage(rows):
            batch = stage(rows)
            for i, lane in self.active:
                rid = lane.key[0]
                witness = self.audit.witnesses.get(rid)
                if witness is None or witness["prefix_tokens"] != lane.position + 1:
                    continue
                row = rows[i]
                live = int(batch.req_pool_indices[i])
                length = int(batch.seq_lens[i])
                path = tuple(bridge.mapping[live, :length].tolist())
                if (length != lane.position + 1
                        or (row.request_id, row.token, row.position, tuple(row.kv_path))
                        != (rid, lane.token, lane.position, path)
                        or (int(batch.input_ids[i]), int(batch.positions[i]), int(batch.out_cache_loc[i]))
                        != (lane.token, lane.position, path[-1])):
                    raise ValueError(f"Staged SGLang row differs from target lane: {rid}")
                self.staged[lane.key] = path
            return batch

        def trace_retain(retention):
            commits = []
            prefixes = {}
            rollbacks = {}
            for key in retention.discarded:
                if key in self.pending:
                    rollbacks[key] = executor.sequences[key[0]].nodes[key].slot
            for key in retention.verified:
                rid = key[0]
                witness = self.audit.witnesses.get(rid)
                if witness is None:
                    continue
                seq = executor.sequences[rid]
                if rid not in prefixes:
                    prefixes[rid] = list(seq.prefix)
                prefix = prefixes[rid]
                node = seq.nodes[key]
                prefix.append(node.slot)
                if witness["prefix_tokens"] != len(prefix):
                    continue
                if key not in self.pending or rid in self.committed:
                    raise ValueError(f"Missing or repeated committed target readout: {rid}")
                index, logical_path, physical_path, loop = self.pending.pop(key)
                expected = tuple(executor._slot_ids[loop * executor.capacity + slot] for slot in prefix)
                if (logical_path != tuple(prefix) or physical_path != expected
                        or loop + 1 != executor.depth or node.completed != executor.depth):
                    raise ValueError(f"Committed KV ancestry differs from its target readout: {rid}")
                commits.append((key, index, logical_path, physical_path, loop))
            retain(retention)
            for key, index, logical_path, physical_path, loop in commits:
                seq = executor.sequences[key[0]]
                if tuple(seq.prefix[:len(logical_path)]) != logical_path or key in seq.nodes:
                    raise ValueError(f"Target retention did not commit the verified node: {key[0]}")
                self.committed[key[0]] = dict(readout_index=index, node=key[1], loop=loop,
                                               logical_path=list(logical_path), physical_path=list(physical_path))
            for key, slot in rollbacks.items():
                if key in executor.sequences[key[0]].nodes or slot not in executor.free:
                    raise ValueError(f"Discarded target branch retained its KV slot: {key[0]}")
                del self.pending[key]

        # The frozen timing driver and shared executor are not edited.
        with (patch.object(bridge, "core_lanes", trace_core), patch.object(bridge, "_stage", trace_stage),
              patch.object(executor, "retain", trace_retain)):
            yield

    def bind(self, rid, row_index, request_ids, logical_path):
        if not self.active or [lane.key[0] for _, lane in self.active] != list(request_ids):
            raise ValueError(f"Target readout does not match the dispatched lane order: {rid}")
        # row_index is the row in this forward, not the index in the receipt.
        _, lane = self.active[row_index]
        physical = self.staged.get(lane.key)
        if physical is None or lane.key in self.pending or len(set(physical)) != len(logical_path):
            raise ValueError(f"Missing, repeated or aliased physical KV readout: {rid}")
        idx = len(self.audit.traces[rid])
        self.pending[lane.key] = (idx, tuple(logical_path), physical, lane.loop)
        return dict(node=lane.key[1], loop=lane.loop, logical_path_sha256=digest(logical_path),
                    physical_path_sha256=digest(physical), **(
                        {"boundary": self.boundaries[lane.key]} if self.trace_tensors else {}))

    def receipt(self, rid, reads, emitted):
        commit = self.committed.get(rid)
        if commit is None:
            raise ValueError(f"No committed target readout for archive witness: {rid}")
        if reads[commit["readout_index"]]["sample"]["token"] != emitted:
            raise ValueError(f"Committed target readout differs from archived emitted token: {rid}")
        return dict(commit, logical_path_sha256=digest(commit["logical_path"]),
                    physical_path_sha256=digest(commit["physical_path"]))
