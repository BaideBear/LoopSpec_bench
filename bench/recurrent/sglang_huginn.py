"""Huginn P/R/C on the shared SGLang arena with per-request coda routing."""
import hashlib
from pathlib import Path

import torch

from bench.common import digest, read_json
from bench.huginn_state import state_bank

from .ouro import _readout_batch
from .sglang_compat import DecodeRow
from .sglang_ouro import SGLangArena, load_recurrent_runner


def verify_huginn_backend(root, *, loopspec_commit, copyloop_commit):
    root = Path(root).resolve()
    path = root / "benchmark_backend_manifest.json"
    manifest = read_json(path)
    actual = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in (root / "sglang_recurrent").rglob("*.py") if p.resolve().is_relative_to(root)}
    if (manifest["method"] != "loopspec" or manifest["upstream_commit"] != loopspec_commit
            or manifest["huginn_layers_from_copyloop_commit"] != copyloop_commit
            or manifest["initial_state"] != "position_bank_fp32_truncated_then_cast"
            or not actual or actual != manifest["files_sha256"]):
        raise ValueError("Huginn backend differs from the pinned prepared LoopSpec backport")
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TargetLogitAudit:
    """Diagnostics only: associate target logits with the actual visible KV path."""

    def begin(self):
        self.tokens = {}
        self.events = []

    def write(self, slots, tokens):
        self.tokens.update(zip(slots, tokens, strict=True))

    def record(self, request_ids, paths, logits):
        self.record_prefixes(request_ids, ([self.tokens[slot] for slot in path] for path in paths), logits)

    def record_prefixes(self, request_ids, prefixes, logits):
        best = logits.argmax(dim=-1).tolist()
        ids = logits.float().argsort(descending=True, stable=True)[:, :4]
        candidates = ids.tolist()
        values = logits.gather(1, ids).float().tolist()
        for request, prefix, token, top_ids, top_values in zip(
            request_ids, prefixes, best, candidates, values, strict=True,
        ):
            self.events.append(dict(request_id=request, prefix_tokens=len(prefix), prefix_sha256=digest(prefix),
                                    argmax=token, top=list(zip(top_ids, top_values, strict=True))))


class SGLangHuginnExecutor(SGLangArena):
    prelude_timeline = 0

    def __init__(self, runner, depth, capacity, max_rows, make_state, coda_depths, context, seed):
        model = runner.model
        if (model.spec.block_layout != "huginn_sandwich"
                or not all(model.attention_layers.values())):
            raise ValueError("Expected the Huginn sandwich model with attention in every role")
        layer_ids = [layer.layer_id for layers in model.attention_layers.values() for layer in layers]
        if len(layer_ids) != len(set(layer_ids)):
            raise ValueError("Huginn KV timelines require disjoint physical layers for each role")
        depths = sorted(set(coda_depths) | {depth})
        if not 1 <= depths[0] <= depths[-1] == depth:
            raise ValueError("Coda depths must be within the target recurrence")
        # Slot IDs address each physical layer independently. Alternate codas
        # must be distinct from one another, but can reuse recurrent addresses.
        super().__init__(runner, depth, capacity, max_rows, make_state, timelines=depth)
        self.coda_group = {d: i for i, d in enumerate(depths)}
        self.request_coda_groups = {}
        self.audit = None
        parameter = next(model.parameters())
        pre = model.pre_executor
        # Match the archived HF AR's initial state without making it depend on
        # lane order, rejections, concurrent admissions or warmup calls.
        pre._bench_state_bank = state_bank(context, model.config.hidden_size, pre.init_std,
                                           pre.embed_scale, seed, self.device, parameter.dtype)

    def _row(self, lane, path, timeline=None):
        if timeline is not None:
            offset = timeline * self.capacity
            path = [offset + slot % self.capacity for slot in path]
        return DecodeRow(lane.key[0], lane.token, lane.position, self._phys(path))

    @torch.inference_mode()
    def prefill(self, batch):
        prompts, prefixes = self._open_prompts(batch)
        return self._prefill_prompt_rows(batch, prompts, prefixes, None, list(range(len(batch))))

    @torch.inference_mode()
    def prefill_chunks(self, chunks):
        prompts, prefixes = self._open_chunks(chunks)
        return self._prefill_prompt_rows([c.prefill for c in chunks], prompts, prefixes,
                                         [c.start for c in chunks], [i for i, c in enumerate(chunks) if c.final])

    def _prefill_prompt_rows(self, batch, prompts, prefixes, offsets, finalized):
        audit = getattr(self, "audit", None)
        if audit is not None:
            for prefix, prompt in zip(prefixes, prompts, strict=True):
                audit.write(prefix[-len(prompt):], prompt)
        buckets = {}
        for i, p in enumerate(batch):
            depths = (*p.draft_depths, self.depth)
            stored = set(p.stored_readout_depths)
            if not stored <= self.coda_group.keys() or any(not 1 <= d <= self.depth for d in depths):
                raise ValueError("Request uses an undeclared coda depth")
            self.request_coda_groups[p.request.request_id] = {
                d: self.coda_group[self.depth if p.share_readout_cache else d] for d in depths
            }
            for depth in stored:
                buckets.setdefault(depth, []).append(i)

        pre = self.bridge.prelude(batch=self._prompt(prompts, prefixes, self.prelude_timeline, offsets))
        hidden, injected = pre.hidden, pre.injected
        starts = [0]
        for prompt in prompts:
            starts.append(starts[-1] + len(prompt))
        for stage in range(self.depth):
            core = self._prompt(prompts, prefixes, stage, offsets)
            hidden = self.bridge.core_prefill(core, hidden, injected).hidden
            depth = stage + 1
            if depth in buckets:
                selected = buckets[depth]
                post = self._prompt([prompts[i] for i in selected], [prefixes[i] for i in selected],
                                    self.coda_group[depth], [offsets[i] for i in selected] if offsets is not None else None)
                active = hidden if len(selected) == len(batch) else torch.cat(
                    [hidden[starts[i]:starts[i + 1]] for i in selected]
                )
                logits = self.bridge.coda(active, batch=post)
        if not finalized:
            return {}
        if audit is not None:
            audit.record([batch[i].request.request_id for i in finalized], [prefixes[i] for i in finalized],
                         logits if len(finalized) == len(batch) else logits.index_select(0, self._indices(finalized)))
        return self._prefill_selected(logits, batch, finalized)

    @torch.inference_mode()
    def advance(self, batch):
        states, paths = self._decode_plan(batch)
        audit = getattr(self, "audit", None)
        if audit is not None:
            audit.write([state.slot for state in states], [lane.token for lane in batch])
        timer = self.pass_timer
        if timer is not None:
            timer.begin()
        new = [i for i, state in enumerate(states) if state.hidden is None]
        if new:
            pre = self.bridge.prelude(rows=[self._row(batch[i], paths[i], self.prelude_timeline) for i in new])
            for i, hidden, injected in zip(new, pre.hidden, pre.injected, strict=True):
                states[i].hidden, states[i].injected = hidden, injected
        core = self.bridge.core_lanes(
            batch, [self._row(lane, path) for lane, path in zip(batch, paths, strict=True)],
            torch.stack([state.hidden for state in states]),
            torch.stack([state.injected for state in states]),
        )
        coda_rows, coda_indices, readout_indices = [], [], []
        for i, (lane, state, hidden) in enumerate(zip(batch, states, core.hidden, strict=True)):
            state.hidden = hidden
            state.completed += 1
            timeline = self.request_coda_groups[lane.key[0]].get(state.completed)
            if timeline is not None:
                # M1's due lanes form a causal prefix of its frontier. Their
                # writes replace the old coda values before any coda read.
                # Other policies keep a cache per depth, including ancestor
                # writes at that depth even when no logits were requested.
                if lane.readout is not None:
                    readout_indices.append(len(coda_indices))
                coda_indices.append(i)
                coda_rows.append(self._row(lane, paths[i], timeline))
            elif lane.readout is not None:
                raise ValueError("Readout is missing its coda timeline")
        if not coda_indices:
            if timer is not None:
                timer.end()
            return {}
        hidden = core.hidden if len(coda_indices) == len(batch) else core.hidden.index_select(0, self._indices(coda_indices))
        logits = self.bridge.coda(hidden, rows=coda_rows)
        if timer is not None:
            timer.end()
        if not readout_indices:
            return {}
        if len(readout_indices) != len(coda_indices):
            logits = logits.index_select(0, self._indices(readout_indices))
        selected = [coda_indices[i] for i in readout_indices]
        if audit is not None:
            final = [i for i, row in enumerate(selected) if batch[row].readout == "target"]
            audit.record([batch[selected[i]].key[0] for i in final],
                         [[slot % self.capacity for slot in paths[selected[i]]] for i in final],
                         logits.index_select(0, self._indices(final)))
        return _readout_batch(logits, [batch[i] for i in selected])

    def close(self, request_id):
        super().close(request_id)
        self.request_coda_groups.pop(request_id, None)


def load_sglang_huginn(path, depth, capacity, max_rows, *, coda_depths, context, seed, deterministic=False,
                       mem_fraction_static=None):
    runner, make_state = load_recurrent_runner(path, depth * capacity, max_rows,
                                              dtype="bfloat16", context=context, seed=seed,
                                              deterministic=deterministic, mem_fraction_static=mem_fraction_static)
    return SGLangHuginnExecutor(runner, depth, capacity, max_rows, make_state, coda_depths, context, seed)
