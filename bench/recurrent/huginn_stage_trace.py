"""Opt-in tensor fingerprints at matching HF and shared Huginn operator boundaries."""
from collections import Counter
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from unittest.mock import patch


def tensor_sha256(value):
    return sha256(value.detach().float().cpu().numpy().tobytes()).hexdigest()


def stage_modules(model, shared):
    if shared:
        pre, core, post = model.pre_executor, model.recurrent_executor, model.post_executor
        roles = (pre.blocks, core.blocks, post.blocks)
        adapter, final_norm = core.adapter, post.final_norm
    else:
        t = model.transformer
        roles = (t.prelude, t.core_block, t.coda)
        adapter, final_norm = t.adapter, t.ln_f
    yield "adapter/input", adapter, True
    yield "adapter/output", adapter, False
    yield "coda_norm/output", final_norm, False
    for role, blocks in zip(("pre", "recurrent", "coda"), roles, strict=True):
        for i, block in enumerate(blocks):
            root = f"{role}/{i}"
            attn = block.self_attn if shared else block.attn
            attn_qkv = attn.qkv_proj if shared else attn.Wqkv
            attn_out = attn.o_proj if shared else attn.proj
            mlp_up = block.mlp.gate_up_proj if shared else block.mlp.fc
            mlp_down = block.mlp.down_proj if shared else block.mlp.proj
            for label, module, pre in (
                ("input", block.norm_1, True),
                ("norm1", block.norm_1, False),
                ("qkv", attn_qkv, False),
                ("attention", attn_out, True),
                ("attention_projected", attn_out, False),
                ("norm2", block.norm_2, False),
                ("norm3", block.norm_3, False),
                ("mlp_up", mlp_up, False),
                ("mlp_gated", mlp_down, True),
                ("mlp_down", mlp_down, False),
                ("output", block.norm_4, False),
            ):
                yield f"{root}/{label}", module, pre


class StageTrace:
    def __init__(self, index):
        self.index = index
        self.row = None
        self.tensors = []
        self.expected_names = set()

    def take(self, name, value):
        if self.row is None:
            return
        value = value[0] if isinstance(value, tuple) else value
        if value.ndim == 3 and value.shape[0] == 1:
            value = value[0]
        if value.ndim != 2 or not -len(value) <= self.row < len(value):
            raise ValueError(f"Unexpected Huginn rows at {name}: {tuple(value.shape)}")
        self.tensors.append((name, value[self.row].detach().clone()))

    @contextmanager
    def install(self, model, *, executor=None, request=None):
        with ExitStack() as hooks:
            for name, module, pre in stage_modules(model, executor is not None):
                self.expected_names.add(name)
                if pre:
                    def capture_input(_module, inputs, name=name):
                        self.take(name, inputs[0])

                    handle = module.register_forward_pre_hook(capture_input)
                else:
                    def capture_output(_module, _inputs, output, name=name):
                        self.take(name, output)

                    handle = module.register_forward_hook(capture_output)
                hooks.callback(handle.remove)
            if executor is None:
                step = -1

                def begin_hf(_module, _inputs):
                    nonlocal step
                    step += 1
                    self.row = -1 if step == self.index else None

                hooks.callback(model.register_forward_pre_hook(begin_hf).remove)
            else:
                prefill, advance = executor.prefill, executor.advance

                def prefill_trace(items):
                    self.row = None
                    if self.index == 0:
                        offset = 0
                        for item in items:
                            offset += len(item.request.prompt)
                            if item.request.request_id == request.request_id:
                                self.row = offset - 1
                                break
                    try:
                        return prefill(items)
                    finally:
                        self.row = None

                def advance_trace(lanes):
                    position = len(request.prompt) + self.index - 1
                    rows = [i for i, lane in enumerate(lanes)
                            if lane.position == position and lane.key[0] == request.request_id]
                    if len(rows) > 1:
                        raise ValueError("AR trace found more than one candidate for a request")
                    self.row = rows[0] if rows and self.index > 0 else None
                    try:
                        return advance(lanes)
                    finally:
                        self.row = None

                hooks.enter_context(patch.object(executor, "prefill", prefill_trace))
                hooks.enter_context(patch.object(executor, "advance", advance_trace))
            yield

    def report(self, depth):
        counts = Counter()
        cuts = []
        for name, value in self.tensors:
            counts[name] += 1
            cuts.append(dict(name=f"{name}@{counts[name]}", shape=list(value.shape), dtype=str(value.dtype),
                             sha256=tensor_sha256(value)))
        if (counts.keys() != self.expected_names
                or counts["adapter/input"] != depth or counts["adapter/output"] != depth
                or counts["coda_norm/output"] != 2
                or any(n != (depth if name.startswith("recurrent/") else 1) for name, n in counts.items()
                       if name.startswith(("pre/", "recurrent/", "coda/")))):
            raise ValueError("The Huginn stage trace missed its expected role/recurrence schedule")
        return dict(index=self.index, request_row=0, cuts=cuts)


def compare_stage_traces(hf, shared, hf_prefix, shared_prefix):
    if (hf["index"], hf["request_row"]) != (shared["index"], shared["request_row"]):
        raise ValueError("Stage captures target different output positions or request rows")
    if hf_prefix != shared_prefix:
        return dict(status="different_token_prefix")
    mismatches = []
    for a, b in zip(hf["cuts"], shared["cuts"], strict=True):
        if (a["name"], a["shape"]) != (b["name"], b["shape"]):
            raise ValueError("HF and shared traces have different operator order or tensor geometry")
        if a["sha256"] != b["sha256"] or a["dtype"] != b["dtype"]:
            mismatches.append(a["name"])
    return dict(status="comparable", matched_prefix_sha256=hf_prefix, stages=len(hf["cuts"]),
                differing_stages=len(mismatches), first_observed_difference=mismatches[0] if mismatches else None)


class QKVReplay(StageTrace):
    """Capture the first real prelude projection after matching the HF RMSNorm cast."""

    def __init__(self, index):
        super().__init__(index)
        self.capture = None

    @contextmanager
    def install(self, model, *, executor, request):
        from sglang.srt.layers.layernorm import RMSNorm

        projection = model.pre_executor.blocks[0].self_attn.qkv_proj

        def capture(module, inputs, output):
            if self.row is None:
                return
            if (self.capture is not None or module.bias is not None or inputs[0].shape[0] != 1
                    or output[1] is not None or self.row != 0):
                raise ValueError("QKV replay needs one unquantized, bias-free decode row")
            self.capture = (inputs[0].detach().clone(), module.weight.detach(), output[0].detach().clone())

        with ExitStack() as hooks:
            handle = projection.register_forward_hook(capture)
            hooks.callback(handle.remove)
            for norm in {module for _, module, _ in stage_modules(model, shared=True)
                         if isinstance(module, RMSNorm)}:
                hooks.enter_context(patch.object(norm, "cast_x_before_out_mul", True))
            hooks.enter_context(super().install(model, executor=executor, request=request))
            yield

    def replay(self, path, hf_stage, matched_prefix):
        import torch
        from safetensors import safe_open
        from sglang.srt.batch_invariant_ops.batch_invariant_ops import (
            disable_batch_invariant_mode,
            is_batch_invariant_mode_enabled,
        )

        from bench.common import read_json

        if self.capture is None or not is_batch_invariant_mode_enabled():
            raise ValueError("QKV replay requires a deterministic shared decode capture")
        if not matched_prefix:
            return dict(status="different_token_prefix")
        x, weight, actual = self.capture
        hx, ref = (next(c for c in hf_stage["cuts"] if c["name"] == key) for key in
                   ("pre/0/norm1@1", "pre/0/qkv@1"))
        if (tensor_sha256(x[0]), str(x.dtype)) != (hx["sha256"], hx["dtype"]):
            return dict(status="different_projection_input")
        if (list(actual.shape[1:]), str(actual.dtype)) != (ref["shape"], ref["dtype"]):
            raise ValueError("HF and shared QKV projections use different shapes or dtypes")
        name = "transformer.prelude.0.attn.Wqkv.weight"
        shard = read_json(path / "model.safetensors.index.json")["weight_map"][name]
        with safe_open(path / shard, framework="pt") as model_file:
            checkpoint = model_file.get_tensor(name).to(dtype=weight.dtype, device=weight.device)
        if not torch.equal(weight, checkpoint):
            raise ValueError("QKV replay found different shared and checkpoint projection weights")

        results = {}

        def record(name, value):
            if value.shape != actual.shape[1:] or value.dtype != actual.dtype:
                raise ValueError("QKV replay produced a different projection shape or dtype")
            digest = tensor_sha256(value)
            delta = (value.float() - actual[0].float()).abs()
            results[name] = dict(sha256=digest, matches_hf=digest == ref["sha256"],
                                 changed_vs_sglang=int((delta != 0).sum().item()),
                                 max_abs_vs_sglang=float(delta.max().item()))

        def linear_trials(prefix):
            for size in (1, 4, 32):
                rows = x.expand(size, -1).contiguous()
                record(f"{prefix}/linear/B={size}", torch.nn.functional.linear(rows, weight)[0])
            record(f"{prefix}/linear/HF-rank3", torch.nn.functional.linear(x[None], weight)[0, 0])

        with torch.inference_mode():
            linear_trials("batch_invariant")
            if results["batch_invariant/linear/B=1"]["changed_vs_sglang"]:
                raise ValueError("Identical-input linear replay did not reproduce the shared QKV projection")
            # Nothing else runs through the model after this process-wide change.
            disable_batch_invariant_mode()
            linear_trials("torch")
            record("torch/mv", torch.mv(weight, x[0]))
            record("torch/bmm", torch.bmm(x[None], weight.T[None])[0, 0])
        return dict(status="comparable", input_sha256=hx["sha256"], hf_output_sha256=ref["sha256"],
                    weight_sha256=tensor_sha256(weight), dtype=str(weight.dtype),
                    weight_shape=list(weight.shape), variants=results)
