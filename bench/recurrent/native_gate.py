"""Explicit Ouro R1/R2 Extend/Wait research; never gate a target or invent a token."""
from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

import torch

from .forest import ForestController, ForestTree
from .runtime import DeferredDraft


class NativeGateForestTree(ForestTree):
    def step(self, lanes, readouts):
        deferred = {lane.key: readouts[lane.key] for lane in lanes
                    if lane.readout is not None and isinstance(readouts[lane.key], DeferredDraft)}
        for lane in lanes:
            if lane.key in deferred and (
                lane.readout != "draft" or lane.loop + 1 != deferred[lane.key].checkpoint
            ):
                raise ValueError("A deferred draft cannot replace a target or another checkpoint")
        if not hasattr(self, "native_gate_counts"):
            self.native_gate_counts = dict(received=0, settled_same_step=0)
        self.native_gate_counts["received"] += len(deferred)
        # The executor already advanced the true hidden/KV state. Only omit
        # consuming feedback for these exact lanes; super still advances them.
        feedback_lanes = (tuple(replace(lane, readout=None, topk=1, compare_token=None)
                                if lane.key in deferred else lane for lane in lanes)
                          if deferred else lanes)
        delta = super().step(feedback_lanes, readouts)
        self.native_gate_counts["settled_same_step"] += len(
            set(deferred) & set((*delta.verified, *delta.discarded)))
        return delta


class NativeGateForestController(ForestController):
    tree_type = NativeGateForestTree

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if (self.depth != 4 or self.draft_depths != (1, 2, 3)
            or not self.config.unit_winner_scores or self.config.incumbent_compare
            or self.config.readout_bands):
            raise ValueError("Native gate qualification requires the unchanged Ouro unary R123 control")

    def diagnostics(self):
        result = super().diagnostics()
        result["native_gate_feedback"] = {
            key: dict(getattr(tree, "native_gate_counts", dict(received=0, settled_same_step=0)))
            for key, tree in self.trees.items()}
        return result


class NativeDraftGate:
    def __init__(self, gate, threshold, *, provenance):
        if (type(threshold) not in (int, float) or not isfinite(threshold)
            or not 0 <= threshold <= 1 or not provenance):
            raise ValueError("Native gate needs a finite probability threshold and explicit weight provenance")
        self.gate, self.threshold, self.provenance = gate, threshold, provenance
        self.calls = self.eligible = self.deferred = self.readout_rows = 0

    def __call__(self, hidden, lanes, selected):
        if hidden.ndim != 2 or hidden.shape[0] != len(lanes):
            raise ValueError("Gate hidden rows must match the actual core lanes")
        eligible = [i for i in selected if lanes[i].readout == "draft" and lanes[i].loop + 1 in (1, 2)]
        self.readout_rows += len(selected)
        if not eligible:
            return selected, {}
        indices = torch.tensor(eligible, device=hidden.device, dtype=torch.long)
        values = self.gate(hidden.index_select(0, indices))
        if isinstance(values, tuple):  # SGLang ReplicatedLinear returns (output, bias).
            values, bias = values
            if bias is not None:
                raise ValueError("Native gate needs the checkpoint's already-applied bias")
        if values.shape != (len(eligible), 1):
            raise ValueError("Native gate must emit one logit per eligible core row")
        # The host transfer, projection, sigmoid, indexing and decision all
        # execute within the measured runtime. This is not an offline oracle.
        raw = values.detach().float()
        scores = raw.sigmoid().masked_fill(~torch.isfinite(raw), float("nan")).flatten().cpu().tolist()
        if any(not isfinite(score) for score in scores):
            raise ValueError("Native gate emitted a nonfinite score")
        deferred = {lanes[i].key: DeferredDraft(lanes[i].loop + 1)
                    for i, score in zip(eligible, scores, strict=True) if score < self.threshold}
        self.calls += 1
        self.eligible += len(eligible)
        self.deferred += len(deferred)
        return [i for i in selected if lanes[i].key not in deferred], deferred

    def diagnostics(self):
        return dict(threshold=self.threshold, eligible_checkpoints=[1, 2],
                    protected_checkpoints=[3, 4], calls=self.calls, eligible=self.eligible,
                    deferred=self.deferred, requested_readout_rows=self.readout_rows,
                    executed_readout_rows=self.readout_rows-self.deferred,
                    signal="sigmoid_of_native_checkpoint_gate_float32",
                    calibrated_acceptance_probability=False, provenance=self.provenance)


def verified_checkpoint_gate(executor):
    """Compare loaded native head tensors with the manifest-bound safetensors."""
    from safetensors import safe_open

    runner = getattr(getattr(executor, "bridge", None), "runner", None)
    config = getattr(runner, "model_config", None)
    model_path = getattr(config, "model_path", None)
    native = getattr(executor.model, "recurrent_executor", None)
    gate = getattr(native, "early_exit_gate", None)
    if model_path is None or gate is None or executor.depth != 4:
        raise ValueError("Native gate experiment requires the actual Ouro SGLang checkpoint head")
    root = Path(model_path)
    manifest = root/"benchmark_manifest.json"
    if not manifest.is_file() or json.loads(manifest.read_text()).get("weights_verified") is not True:
        raise ValueError("Native gate requires an already verified model manifest")
    index = root/"model.safetensors.index.json"
    if index.is_file():
        mapping = json.loads(index.read_text())["weight_map"]
        if any("model.early_exit_gate."+field not in mapping for field in ("weight", "bias")):
            raise ValueError("Native gate checkpoint index is missing weight or bias")
        paths = {field: root/mapping["model.early_exit_gate."+field] for field in ("weight", "bias")}
    else:
        files = list(root.glob("*.safetensors"))
        paths = {}
        for file in files:
            with safe_open(file, framework="pt", device="cpu") as handle:
                for field in ("weight", "bias"):
                    if "model.early_exit_gate."+field in handle.keys():
                        if field in paths:
                            raise ValueError("Ambiguous native gate checkpoint")
                        paths[field] = file
    checksums = {}
    for field in ("weight", "bias"):
        if field not in paths or getattr(gate, field, None) is None:
            raise ValueError("Native gate checkpoint is missing weight or bias")
        key = "model.early_exit_gate."+field
        with safe_open(paths[field], framework="pt", device="cpu") as handle:
            tensor = handle.get_tensor(key)
        live = getattr(gate, field).detach().cpu()
        expected = tensor.to(dtype=live.dtype)
        if (live.shape != expected.shape or not torch.isfinite(expected).all()
            or not torch.equal(live, expected)):
            raise ValueError("Loaded native gate differs from the manifest-bound checkpoint")
        checksums[field] = sha256(expected.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
    return gate, dict(model_manifest_sha256=sha256(manifest.read_bytes()).hexdigest(),
                      tensor_sha256=checksums, exact_loaded_tensor_match=True)


@contextmanager
def draft_gate_scope(executor, adapter):
    missing = object()
    previous = getattr(executor, "draft_readout_gate", missing)
    executor.draft_readout_gate = adapter
    try:
        yield adapter
    finally:
        if previous is missing:
            del executor.draft_readout_gate
        else:
            executor.draft_readout_gate = previous


@contextmanager
def native_gate_readout(executor, threshold):
    gate, proof = verified_checkpoint_gate(executor)
    with draft_gate_scope(executor, NativeDraftGate(gate, threshold, provenance=proof)) as adapter:
        yield adapter
