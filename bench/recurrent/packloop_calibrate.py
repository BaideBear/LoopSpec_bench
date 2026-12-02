"""Build an independent, synthetic PackLoop attention timing artifact on CUDA."""
import argparse
from contextlib import nullcontext
from importlib.metadata import version
from inspect import getfile
from itertools import islice
from pathlib import Path
import sys

from bench.common import MODELS, ROOT, UPSTREAM, digest, git_revision, read_json, write_json

from .matrix import HUGINN_DEPTH, OURO_DEPTH, sha256_file
from .packloop_calibration import LAYOUT_SCHEMA, LAYOUTS, _axis, calibration_rows, layout_costs


def probe_rows(slots, capacity, stride, requests, context, first, end, width, layout):
    from .sglang_compat import DecodeRow, PackedRow

    if layout not in LAYOUTS:
        raise ValueError("Unknown PackLoop calibration layout")
    rows = []
    for request in range(requests):
        for loop in range(first, end):
            base = loop * capacity + request * stride
            visible = tuple(slots[base:base + context + width])
            if len(visible) != context + width:
                raise ValueError("Calibration row exceeds the leased KV arena")
            if layout == "packed":
                rows.append(PackedRow((0,) * width, visible[:context], visible[context:]))
            else:
                rows.extend(DecodeRow(f"probe-{request}", 0, context + i, visible[:context + i + 1])
                            for i in range(width))
    return rows


class AttentionProbe:
    """Replay the native EXTEND and DECODE kernels without projections or KV writes."""

    def __init__(self, executor, batch, context, max_width, repeats, seed):
        import torch

        if executor.device.type != "cuda" or executor.sequences:
            raise ValueError("Calibration needs an idle CUDA arena")
        self.torch = torch
        self.device = executor.device
        self.depth = executor.depth
        self.bridge = executor.bridge
        self.backend = self.bridge.runner.attn_backend
        self.layers = tuple(executor.model.attention_layers["recurrent"])
        self.row_stride, self.batch, self.repeats = context + max_width, batch, repeats
        self.capacity, self.max_context, self.max_width = executor.capacity, context, max_width
        if (not self.layers or min(batch, context, max_width, repeats) < 1
                or self.row_stride * batch > self.capacity
                or self.bridge.row_ids.numel() < batch * self.depth * max_width):
            raise ValueError("The calibration arena is too small for its declared grid")
        self.slots = executor._slot_ids
        self.dtype = next(executor.model.parameters()).dtype
        if self.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("The probe supports unquantized FP16 and BF16")
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        self.stream = torch.cuda.Stream(device=self.device)
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        self._initialize_cache()

    def _random(self, shape, dtype):
        return self.torch.randn(shape, dtype=dtype, device=self.device, generator=self.generator) * 0.125

    def _initialize_cache(self):
        torch = self.torch
        pool = self.bridge.runner.token_to_kv_pool
        with torch.cuda.stream(self.stream):
            for layer in self.layers:
                keys, values = pool.get_kv_buffer(layer.layer_id)
                for buffer in (keys, values):
                    if buffer.dtype != self.dtype or buffer.ndim != 3:
                        raise ValueError("Calibration requires the unquantized SGLang MHA KV pool")
                    for loop in range(self.depth):
                        start = loop * self.capacity
                        slots = islice(self.slots, start, start + self.batch * self.row_stride)
                        while indices := tuple(islice(slots, 1024)):
                            index = torch.tensor(indices, dtype=torch.long, device=self.device)
                            buffer.index_copy_(0, index, self._random((len(indices), *buffer.shape[1:]),
                                                                      buffer.dtype))
        self.stream.synchronize()

    def __call__(self, n, context, first, end, width, *, layout):
        if not (1 <= n <= self.batch and 1 <= width <= self.max_width and 1 <= context <= self.max_context
                and 0 <= first < end <= self.depth):
            raise ValueError("Attention probe shape outside its reserved arena")
        rows = probe_rows(self.slots, self.capacity, self.row_stride, n, context, first, end, width, layout)
        packed = layout == "packed"
        torch = self.torch
        pool = self.bridge.runner.token_to_kv_pool
        with torch.cuda.stream(self.stream):
            batch = self.bridge._stage_extend(rows) if packed else self.bridge._stage(rows)
            self.backend.init_forward_metadata(batch)
            queries = n * (end - first) * width
            forward = self.backend.forward_extend if packed else self.backend.forward_decode
            adapter = getattr(self.backend, "native_packloop", None) if packed else None
            plan = adapter.prepare(rows, self.device) if adapter is not None else None
            tensors = []
            for layer in self.layers:
                q = self._random((queries, layer.tp_q_head_num * layer.qk_head_dim), self.dtype)
                k = v = None
                if packed and adapter is None:
                    keys, values = pool.get_kv_buffer(layer.layer_id)
                    k = keys.index_select(0, batch.out_cache_loc)
                    v = values.index_select(0, batch.out_cache_loc)
                tensors.append((q, k, v, layer))

            def attend():
                with adapter.scope(plan, expected_calls=len(tensors)) if adapter is not None else nullcontext():
                    for q, k, v, layer in tensors:
                        forward(q, k, v, layer, batch, save_kv_cache=False)

            for _ in range(3):
                attend()
        self.stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        # Eager metadata is fixed for this shape; replay does not plan rows.
        with torch.cuda.graph(graph, stream=self.stream):
            attend()
        start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        with torch.cuda.stream(self.stream):
            graph.replay()
            start.record()
            for _ in range(self.repeats):
                graph.replay()
            stop.record()
        stop.synchronize()
        return start.elapsed_time(stop) / (1000 * self.repeats)


def engine_identity(executor, model, manifest_hash, huginn_backend_hash):
    """Identify the hardware and native attention implementation being calibrated."""
    import torch

    runner = executor.bridge.runner
    device = torch.cuda.get_device_properties(executor.device)
    identity = dict(model=model, model_manifest_sha256=manifest_hash, gpu=device.name,
                    gpu_uuid=str(device.uuid), capability=[device.major, device.minor],
                    dtype=str(next(executor.model.parameters()).dtype),
                    cuda=torch.version.cuda, torch=version("torch"), triton=version("triton"),
                    sglang=version("sglang"), attention_backend=runner.server_args.attention_backend,
                    page_size=runner.server_args.page_size,
                    deterministic=runner.server_args.enable_deterministic_inference,
                    backend_sha256=sha256_file(Path(getfile(type(runner.attn_backend)))),
                    loopspec_commit=git_revision(UPSTREAM["loopspec"]),
                    huginn_backend_sha256=huginn_backend_hash)
    if getattr(runner, "compact_layer_slots", None) is not None:
        identity["kv_layout"] = "huginn_role_compact"
    if unified := getattr(runner.attn_backend, "unified_decode", None):
        from sglang.srt.layers.attention.triton_ops.extend_attention import extend_attention_fwd_unified

        identity["unified_decode_sha256"] = digest([
            sha256_file(Path(getfile(obj))) for obj in (type(unified), extend_attention_fwd_unified)
        ])
    if adapter := getattr(runner.attn_backend, "native_packloop", None):
        from sglang.srt.layers.attention.triton_ops.decode_attention import decode_attention_fwd_normal

        identity["native_packloop_sha256"] = digest([
            sha256_file(Path(getfile(obj))) for obj in (type(adapter), adapter.launch, decode_attention_fwd_normal)
        ])
    return identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=tuple(MODELS), required=True)
    parser.add_argument("--model-root", required=True, type=Path)
    parser.add_argument("--dtype", choices=("float16", "bfloat16"),
                        help="Ouro defaults to FP16; use BF16 for the separate GSM8K continuous workload")
    parser.add_argument("--huginn-backend-root", type=Path)
    parser.add_argument("--batches", nargs="+", type=int, required=True)
    parser.add_argument("--contexts", nargs="+", type=int, required=True)
    parser.add_argument("--widths", nargs="+", type=int, default=[3, 8])
    parser.add_argument("--block", type=int, default=8)
    parser.add_argument("--draft-depth", type=int)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261125)
    parser.add_argument("--deterministic", action="store_true")
    attention = parser.add_mutually_exclusive_group()
    attention.add_argument("--unified-decode-attention", action="store_true")
    attention.add_argument("--native-packloop-attention", action="store_true")
    parser.add_argument("--huginn-compact-kv", action="store_true")
    parser.add_argument("--sglang-memory-fraction", type=float)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sizes, contexts, widths = (_axis(values, label) for values, label in
                               ((args.batches, "Batches"), (args.contexts, "Contexts"), (args.widths, "Widths")))
    huginn = args.model == "huginn-3.5b"
    dtype = args.dtype or ("bfloat16" if huginn else "float16")
    depth = HUGINN_DEPTH if huginn else OURO_DEPTH
    draft = args.draft_depth if args.draft_depth is not None else (8 if huginn else 1)
    if not 1 <= draft < depth or min(args.block, args.repeats) < 1:
        parser.error("Invalid draft depth, block or repeat count")
    if huginn and args.huginn_backend_root is None:
        parser.error("Huginn calibration requires --huginn-backend-root")
    if huginn and dtype != "bfloat16":
        parser.error("Huginn calibration requires BF16")
    if args.huginn_compact_kv and not huginn:
        parser.error("--huginn-compact-kv requires Huginn")
    if (args.unified_decode_attention or args.native_packloop_attention) and not args.deterministic:
        parser.error("Alternative attention profiles require --deterministic")
    if args.sglang_memory_fraction is not None and not 0 < args.sglang_memory_fraction < 1:
        parser.error("--sglang-memory-fraction requires a fraction in (0, 1)")
    path = args.model_root / MODELS[args.model]
    manifest = read_json(path / "benchmark_manifest.json")
    if not manifest["weights_verified"]:
        raise ValueError("Calibration requires a verified model manifest")

    import torch

    if torch.cuda.device_count() != 1:
        raise ValueError("Pin one physical GPU before calibration")
    from .sglang_ouro import load_recurrent_runner, SGLangArena

    backend_hash = None
    if huginn:
        from .sglang_huginn import verify_huginn_backend

        backend_hash = verify_huginn_backend(args.huginn_backend_root,
                                             loopspec_commit=git_revision(UPSTREAM["loopspec"]),
                                             copyloop_commit=git_revision(UPSTREAM["copyloop"]))
    width = max(*widths, args.block)
    context = contexts[-1] + width
    capacity = sizes[-1] * context
    max_rows = sizes[-1] * depth * width
    compact = None
    if args.huginn_compact_kv:
        from .sglang_compact_kv import HuginnKVLayout

        # The attention probe only touches recurrent layers; coda is idle.
        compact = HuginnKVLayout(depth, capacity, ())
    sys.path.insert(0, str(args.huginn_backend_root if huginn else UPSTREAM["loopspec"]))
    try:
        runner, make_state = load_recurrent_runner(
            path, depth * capacity, max_rows, dtype=dtype,
            seed=args.seed, context=context, deterministic=args.deterministic,
            mem_fraction_static=args.sglang_memory_fraction, compact_huginn_layout=compact,
            unified_decode=args.unified_decode_attention, native_packloop=args.native_packloop_attention,
        )
    finally:
        sys.path.pop(0)
    executor = SGLangArena(runner, depth, capacity, max_rows, make_state, timelines=depth)
    identity = engine_identity(executor, args.model, manifest["manifest_sha256"], backend_hash)
    with torch.inference_mode():
        probe = AttentionProbe(executor, sizes[-1], contexts[-1], width, args.repeats, args.seed)
        rows = {}
        for layout in LAYOUTS:
            try:
                rows[layout] = calibration_rows(
                    sizes, contexts, widths, depth, draft, args.block,
                    lambda *shape: probe(*shape, layout=layout),
                )
            except ValueError as exc:
                raise ValueError(f"{layout} attention calibration failed: {exc}") from exc
    artifact = dict(schema=LAYOUT_SCHEMA, identity=identity, git_commit=git_revision(ROOT),
                    input="synthetic_kv_and_queries", seed=args.seed, repeats=args.repeats,
                    sglang_memory_fraction=args.sglang_memory_fraction,
                    depth=depth, draft_depth=draft, block=args.block,
                    batches=sizes, contexts=contexts, widths=widths, rows_by_layout=rows)
    layout_costs(artifact, identity=identity, depth=depth, draft_depth=draft, block=args.block,
                 require_measured_layouts=True)
    write_json(args.output, artifact)


if __name__ == "__main__":
    main()
