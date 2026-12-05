"""Untimed Huginn same-prefix tensor and coda-writer diagnostics.

These hooks never run during speed measurement. A numerical difference is
reported as unclassified; matching output tokens do not certify kernel drift.
"""
from contextlib import contextmanager
from hashlib import sha256
from unittest.mock import patch

from bench.common import digest
from .logit_audit import TargetLogitAudit


def tensor_summary(value):
    import torch
    data = value.detach().cpu().contiguous()
    return dict(shape=list(data.shape), dtype=str(data.dtype),
                sha256=sha256(data.view(torch.uint8).numpy().tobytes()).hexdigest())


def compare_tensor(reference, value):
    import torch
    a, b = reference.detach().cpu(), value.detach().cpu()
    info = dict(reference=tensor_summary(a), observed=tensor_summary(b))
    if a.shape != b.shape or a.dtype != b.dtype:
        return dict(info, exact=False, comparable=False)
    delta = (a.float() - b.float()).abs()
    finite = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
    return dict(info, comparable=True, finite=finite, exact=bool(torch.equal(a, b)),
                max_abs=float(delta.max()) if delta.numel() else 0.,
                mean_abs=float(delta.mean()) if delta.numel() else 0.)


class CodaTargetAudit(TargetLogitAudit):
    def __init__(self, executor, witnesses, *, reference=None):
        self.executor, self.witnesses = executor, set(witnesses)
        self.positions = {key for key in self.witnesses if isinstance(key[1], int)}
        self.witnesses -= self.positions
        self.reference = reference
        self.values, self.comparisons = {}, {}
        self.repetitions = []
        self.writers, self.violations = {}, []
        self.target_paths = 0
        self.decode_rows = {}
        self.begin()

    def _path(self, physical):
        e = self.executor
        inverse = self.inverse
        logical = tuple(inverse[int(slot)] % e.capacity for slot in physical)
        return logical, tuple(self.tokens[slot] for slot in logical)

    def _key(self, rid, prefix):
        key = rid, digest(prefix)
        if (rid, len(prefix)) in self.positions:
            self.witnesses.add(key)
        return key

    def _capture(self, key, name, value):
        if key not in self.witnesses:
            return
        field = (*key, name)
        if field in self.values or field in self.comparisons:
            self.repetitions.append(dict(request_id=key[0], prefix_sha256=key[1], field=name,
                **compare_tensor((self.values if self.reference is None else self.reference.values)[field], value)))
            return
        if self.reference is None:
            self.values[field] = value.detach().cpu().clone()
        else:
            ref = self.reference.values.get(field)
            self.comparisons[field] = (compare_tensor(ref, value) if ref is not None
                                       else dict(missing_reference=True, exact=False))

    def _kv(self, key, role, path, *, include_current):
        import torch
        e = self.executor
        slots = torch.tensor(path if include_current else path[:-1],
                             dtype=torch.long, device=e.device)
        for layer in e.model.attention_layers[role]:
            for kind, cache in zip(("k", "v"), e.bridge.runner.token_to_kv_pool.get_kv_buffer(layer.layer_id), strict=True):
                self._capture(key, f"{role}/{layer.layer_id}/{kind}/"
                              + ("path" if include_current else "history"),
                              cache.index_select(0, slots))

    def record_prefixes(self, request_ids, prefixes, logits, *, samples=None):
        prefixes = list(prefixes)
        super().record_prefixes(request_ids, prefixes, logits, samples=samples)
        for rid, prefix, row in zip(request_ids, prefixes, logits, strict=True):
            self._capture(self._key(rid, prefix), "target_logits", row)

    @contextmanager
    def attach(self):
        e, bridge = self.executor, self.executor.bridge
        if e.audit is not None or getattr(e, "_prompt_leases", None) is not None:
            raise ValueError("Coda audit requires independent prompts and an unused audit hook")
        self.inverse = {int(slot): i for i, slot in enumerate(e._slot_ids)}
        core, coda, prefill = bridge.core_lanes, bridge.coda, e._prefill_batch
        previous = e.audit

        def prefill_traced(batch):
            result = prefill(batch)
            for item in batch:
                rid = item.request.request_id
                for depth in item.stored_readout_depths:
                    group = e.coda_group[depth]
                    for slot in e.sequences[rid].prefix:
                        self.writers[e._slot_ids[group * e.capacity + slot]] = (rid, depth)
            return result

        def core_traced(lanes, rows, hidden, injected=None):
            self.decode_rows = {}
            selected = []
            for i, (lane, row) in enumerate(zip(lanes, rows, strict=True)):
                self.decode_rows[self.inverse[int(row.kv_path[-1])] % e.capacity] = lane
                if lane.loop + 1 == e.depth:
                    _, prefix = self._path(row.kv_path)
                    key = self._key(lane.key[0], prefix)
                    if key in self.witnesses:
                        self._capture(key, "recurrent_hidden_input", hidden[i])
                        if injected is not None:
                            self._capture(key, "injected", injected[i])
                        # Historical final-loop KV must be captured before this forward.
                        self._kv(key, "recurrent", row.kv_path, include_current=False)
                        selected.append((i, key, row))
            result = core(lanes, rows, hidden, injected)
            for i, key, row in selected:
                self._capture(key, "recurrent_hidden_output", result.hidden[i])
                self._kv(key, "recurrent", row.kv_path, include_current=True)
            return result

        def coda_traced(hidden, *, rows=None, batch=None, logit_indices=None):
            selected = []
            if rows is not None:
                # All coda writes of one forward precede attention reads.
                for row in rows:
                    slot = self.inverse[int(row.kv_path[-1])] % e.capacity
                    lane = self.decode_rows[slot]
                    self.writers[int(row.kv_path[-1])] = (row.request_id, lane.loop + 1)
                for i, row in enumerate(rows):
                    slot = self.inverse[int(row.kv_path[-1])] % e.capacity
                    lane = self.decode_rows[slot]
                    if lane.loop + 1 != e.depth:
                        continue
                    self.target_paths += 1
                    for offset, physical in enumerate(row.kv_path):
                        writer = self.writers.get(int(physical))
                        if writer != (row.request_id, e.depth):
                            self.violations.append(dict(request=row.request_id, position=row.position,
                                path_offset=offset, expected_depth=e.depth,
                                observed_writer=writer, physical_slot=int(physical)))
                    _, prefix = self._path(row.kv_path)
                    key = self._key(row.request_id, prefix)
                    if key in self.witnesses:
                        self._capture(key, "coda_hidden_input", hidden[i])
                        self._kv(key, "post", row.kv_path, include_current=False)
                        selected.append((key, row))
            result = coda(hidden, rows=rows, batch=batch, logit_indices=logit_indices)
            for key, row in selected:
                self._kv(key, "post", row.kv_path, include_current=True)
            return result

        try:
            e.audit = self
            with (patch.object(bridge, "core_lanes", core_traced),
                  patch.object(bridge, "coda", coda_traced),
                  patch.object(e, "_prefill_batch", prefill_traced)):
                yield
        finally:
            e.audit = previous

    def receipt(self):
        fields = self.values if self.reference is None else self.comparisons
        found = {key[:2] for key in fields if key[2] == "target_logits"}
        missing = sorted(self.witnesses - found)
        required = {"target_logits", "recurrent_hidden_input", "recurrent_hidden_output",
                    "injected", "coda_hidden_input"}
        for role in ("recurrent", "post"):
            for layer in self.executor.model.attention_layers[role]:
                required.update(f"{role}/{layer.layer_id}/{kind}/{scope}"
                                for kind in ("k", "v") for scope in ("history", "path"))
        missing_fields = [dict(request_id=rid, prefix_sha256=prefix, field=name)
                          for rid, prefix in sorted(self.witnesses) for name in sorted(required)
                          if (rid, prefix, name) not in fields]
        entries = [dict(request_id=rid, prefix_sha256=prefix, field=name,
                        **(tensor_summary(value) if self.reference is None else value))
                   for (rid, prefix, name), value in sorted(fields.items())]
        expected = len(self.positions) if self.positions else len(self.witnesses)
        return dict(kind="huginn-coda-same-prefix-target-audit-v1",
                    target_paths_checked=self.target_paths, coda_writer_violations=self.violations,
                    witness_count=expected, captured_witnesses=len(found),
                    missing_witnesses=missing, missing_tensor_fields=missing_fields, tensors=entries,
                    repeated_captures=self.repetitions,
                    structural_pass=bool(self.target_paths) and not self.violations and not missing
                        and not missing_fields and len(found) == expected,
                    numerical_exact=(None if self.reference is None else
                                     bool(entries) and all(row.get("exact", False) for row in entries + self.repetitions)),
                    kernel_attributed=False, universal_equivalence_established=False)
