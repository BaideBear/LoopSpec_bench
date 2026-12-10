"""Replace a single Huginn decode RMSNorm without changing the model schedule."""
from contextlib import contextmanager
from hashlib import sha256
from unittest.mock import patch

from bench.common import digest


def fingerprint(value):
    import torch

    if not bool(torch.isfinite(value).all()):
        raise ValueError("Nonfinite tensor in RMSNorm counterfactual")
    return dict(shape=list(value.shape), stride=list(value.stride()), dtype=str(value.dtype),
                sha256=sha256(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest())


def checkpoint_norm(x, weight, eps):
    import torch

    with torch.autocast(device_type=x.device.type, enabled=False):
        f32 = x.float()
        return (f32 * torch.rsqrt(f32.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype) * weight


def history_fingerprint(executor, rows, stage, *, recurrent_loop=None):
    """Hash the committed KV read by the full-depth AR step, not just its addresses."""
    import torch

    ex = executor
    prefixes = [ex.sequences[row.request_id].prefix for row in rows]
    codas = [ex.request_coda_groups[row.request_id][ex.depth] for row in rows]

    def paths(timelines):
        return [ex._phys(t * ex.capacity + slot for slot in prefix)
                for t, prefix in zip(timelines, prefixes, strict=True)]

    if stage == "prelude":
        operator_timelines = [ex.prelude_timeline] * len(rows)
    elif stage == "recurrent":
        operator_timelines = [recurrent_loop] * len(rows)
    else:
        operator_timelines = codas
    operator_paths = paths(operator_timelines)
    if any(not prefix or len(prefix) != row.position or tuple(row.kv_path[:-1]) != path
           or row.kv_path[-1] in path for prefix, row, path in zip(prefixes, rows, operator_paths, strict=True)):
        raise ValueError("Expected one AR token after the committed history in each request")
    work = {
        "pre": [paths([ex.prelude_timeline] * len(rows))],
        "recurrent": (paths([step] * len(rows)) for step in range(ex.depth)),
        "post": [paths(codas)],
    }
    pool = ex.bridge.runner.token_to_kv_pool
    route_hash = digest([(row.request_id, len(prefix)) for row, prefix in zip(rows, prefixes, strict=True)])
    hashes, counts = {}, {}
    for role, steps in work.items():
        layers = ex.model.attention_layers[role]
        if not layers:
            raise ValueError("Expected Huginn attention layers in every role")
        hash_ = sha256()
        counts[role] = 0
        for batch_paths in steps:
            slots = tuple(dict.fromkeys(slot for path in batch_paths for slot in path))
            hash_.update(bytes.fromhex(digest(batch_paths)))
            for layer in layers:
                keys, values = pool.get_kv_buffer(layer.layer_id)
                for kind, operand in (("k", keys), ("v", values)):
                    hash_.update(bytes.fromhex(digest((layer.layer_id, kind, str(operand.dtype), operand.shape[1:]))))
                    for i in range(0, len(slots), 256):
                        indices = torch.tensor(slots[i:i + 256], device=operand.device, dtype=torch.long)
                        raw = operand.index_select(0, indices).detach().cpu().contiguous().view(torch.uint8)
                        hash_.update(raw.numpy())
                counts[role] += 1
        hashes[role] = hash_.hexdigest()
    return dict(request_positions_sha256=route_hash, layer_timelines=counts, sha256_by_role=hashes)


class NormCounterfactual:
    def __init__(self, executor, request, difference, role, *, replace, recurrent_loop=None, recurrent_block=None):
        if difference["index"] < 1 or role not in ("prelude", "coda", "recurrent"):
            raise ValueError("RMSNorm counterfactual requires a decode witness")
        if role == "recurrent":
            if (type(recurrent_loop) is not int or not 0 <= recurrent_loop < executor.depth
                    or type(recurrent_block) is not int
                    or not 0 <= recurrent_block < len(executor.model.recurrent_executor.blocks)):
                raise ValueError("Recurrent RMSNorm requires an explicit valid loop and block")
        elif recurrent_loop is not None or recurrent_block is not None:
            raise ValueError("Loop and block only apply to recurrent RMSNorm")
        self.executor, self.role, self.replace = executor, role, replace
        self.recurrent_loop, self.recurrent_block = recurrent_loop, recurrent_block
        self.request_id, self.position = request.request_id, difference["prefix_tokens"] - 1
        self.calls = self.hit = 0
        self.rows = self.record = None
        self.history = None
        self.tensors = {}

    @contextmanager
    def install(self):
        ex = self.executor
        stage, bridge_method, expected_calls = self.role, self.role, 1
        if stage == "prelude":
            module = ex.model.pre_executor.blocks[0].norm_1
        elif stage == "recurrent":
            module = ex.model.recurrent_executor.blocks[self.recurrent_block].norm_4
            bridge_method = "core_lanes"
        else:
            post = ex.model.post_executor
            if not post.huginn_pre_norm:
                raise ValueError("Expected two Huginn coda normalization calls")
            module, expected_calls = post.final_norm, 2
        original = getattr(ex.bridge, bridge_method)

        def capture(norm, args, native):
            if self.rows is None:
                return
            self.calls += 1
            if self.calls != expected_calls:
                return
            (x,) = args
            weight, eps = norm.weight, norm.variance_epsilon
            if (x.ndim != 2 or len(x) != len(self.rows) or native.shape != x.shape
                    or weight.shape != x.shape[-1:] or weight.dtype != x.dtype or native.dtype != x.dtype):
                raise ValueError("Unexpected Huginn RMSNorm operands")
            self.record = dict(role=stage, calls=expected_calls, eps=eps, routes=self.rows,
                               inputs={k: fingerprint(v) for k, v in
                                       (("norm_input", x), ("norm_weight", weight), ("norm_native", native))})
            if stage == "recurrent":
                self.record.update(loop=self.recurrent_loop, block=self.recurrent_block, module="norm_4")
            self.tensors = {k: v.detach().cpu().contiguous() for k, v in
                            (("norm_input", x), ("norm_weight", weight), ("norm_native", native))}
            if self.replace:
                changed = checkpoint_norm(x, weight, eps)
                if (changed.shape, changed.stride(), changed.dtype) != (native.shape, native.stride(), native.dtype):
                    raise ValueError("Counterfactual must preserve native norm output geometry")
                self.tensors["norm_replacement"] = changed.detach().cpu().contiguous()
                return changed

        def target(rows):
            return rows is not None and any(
                r.request_id == self.request_id and r.position == self.position for r in rows
            )

        def capture_stage(rows, run):
            if self.hit:
                raise ValueError("Ambiguous RMSNorm counterfactual route")
            self.hit += 1
            self.history = history_fingerprint(ex, rows, stage, recurrent_loop=self.recurrent_loop)
            self.rows = [dict(request_id=r.request_id, token=r.token, position=r.position, kv_path=list(r.kv_path))
                         for r in rows]
            try:
                result = run()
                if self.calls != expected_calls or self.record is None:
                    raise ValueError("RMSNorm occurs at an unexpected point in the stage")
                return result
            finally:
                self.rows = None

        def observe(*args, rows=None, batch=None):
            def run():
                return original(*args, rows=rows, batch=batch)

            if not target(rows):
                return run()
            if batch is not None:
                raise ValueError("Ambiguous RMSNorm counterfactual route")
            return capture_stage(rows, run)

        def observe_recurrent(lanes, rows, hidden, injected=None):
            def run():
                return original(lanes, rows, hidden, injected)

            if not target(rows) or all(lane.loop != self.recurrent_loop for lane in lanes):
                return run()
            if any(lane.loop != self.recurrent_loop or lane.pack or
                   (lane.key[0], lane.position, lane.token) != (row.request_id, row.position, row.token)
                   for lane, row in zip(lanes, rows, strict=True)):
                raise ValueError("Recurrent RMSNorm expected the archived native AR lane order")
            return capture_stage(rows, run)

        handle = module.register_forward_hook(capture)
        try:
            with patch.object(ex.bridge, bridge_method, observe_recurrent if stage == "recurrent" else observe):
                yield
        finally:
            handle.remove()


def compare_norms(native, counterfactual, baseline_readout, alternate_readout, expected):
    if (native.record is None or native.record != counterfactual.record
            or any(baseline_readout.result[k] != alternate_readout.result[k] for k in
                   ("prefix_sha256", "prefix_tokens", "physical_slots", "logits_dtype"))):
        raise ValueError("RMSNorm counterfactual changed its operands, batch or causal route")
    if native.history is None or native.history != counterfactual.history:
        raise ValueError("RMSNorm counterfactual changed the cached historical KV")
    left, right = baseline_readout.logits, alternate_readout.logits
    if (left.shape, left.dtype) != (right.shape, right.dtype):
        raise ValueError("Counterfactual changed target logit geometry")
    fingerprint(left)
    fingerprint(right)
    baseline, alternate = baseline_readout.result["actual"], alternate_readout.result["actual"]
    norm_changed = int((native.tensors["norm_native"] != counterfactual.tensors["norm_replacement"]).sum())
    changed = int((left != right).sum())
    if not norm_changed and changed:
        raise ValueError("Logits differ despite identical RMSNorm output")
    status = ("restored_reference_token" if alternate == expected else
              "changed_to_other_token" if alternate != baseline else "same_token")
    return dict(status=status, operator=native.record, native_argmax=baseline, counterfactual_argmax=alternate,
                historical_kv=dict(native=native.history, counterfactual=counterfactual.history),
                reference_token=expected, norm_changed_elements=norm_changed, logits_changed_elements=changed,
                native_margin=float(left[baseline].float() - left[expected].float()),
                counterfactual_margin=float(right[baseline].float() - right[expected].float()))
