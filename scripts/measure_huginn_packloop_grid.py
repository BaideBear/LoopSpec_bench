"""Measure synthetic Huginn PackLoop geometry on the shared SGLang backend."""
import argparse
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from hashlib import sha256
from math import fsum, isclose, isfinite, sqrt
import os
from pathlib import Path
from statistics import median
import sys

from bench.common import MODELS, ROOT, decode_json_bytes, digest, git_revision, project_path, write_json
from bench.recurrent.matrix import HUGINN_DEPTH, sha256_file
from bench.recurrent.packloop_calibrate import engine_identity
from bench.recurrent.packloop_calibration import LAYOUTS
from bench.recurrent.sglang_compact_kv import HuginnKVLayout, layer_kv_bytes
from scripts.audit_shared_a800 import A800
from scripts.huginn_packloop_cost_surface import build_envelope_plan
from scripts.plan_huginn_packloop_holdout import HOLDOUT_KIND, build_holdout_plan, frozen_shape
from scripts.plan_huginn_packloop_grid import BATCH, DRAFT_DEPTHS, WIDTHS, WIDTH, SyntheticShape, build_plan
from scripts.run_shared_a800_cell import lease_directory, lease_idle_gpu, query_gpu, query_gpu_capacity, verify_upstream


CANDIDATE_KIND = "huginn_packloop_cost_surface_plan"


@dataclass(frozen=True, order=True)
class Component:
    first: int
    end: int
    width: int


def components():
    return tuple(sorted(
        {Component(0, end, w) for end in (*DRAFT_DEPTHS, HUGINN_DEPTH) for w in WIDTHS}
        | {Component(d, HUGINN_DEPTH, WIDTH) for d in DRAFT_DEPTHS}
    ))


def verified_plan(path, expected_sha, assets, reference, *, cohort=None, mixed64_plan=None):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected_sha:
        raise ValueError("Synthetic PackLoop plan digest differs")
    plan = decode_json_bytes(path, raw)
    rebuild = {CANDIDATE_KIND: build_envelope_plan, HOLDOUT_KIND: build_holdout_plan}.get(plan.get("kind"), build_plan)
    if cohort is not None and (plan.get("kind") not in (HOLDOUT_KIND, CANDIDATE_KIND) or mixed64_plan is None):
        raise ValueError("Input-only measurement requires a mixed-batch holdout or cost surface plan")
    if cohort is None and mixed64_plan is not None:
        raise ValueError("A mixed-batch timing plan requires the input-only cohort")
    canonical = (rebuild(assets, reference) if cohort is None else
                 rebuild(assets, reference, cohort=cohort, mixed64_plan=mixed64_plan))
    if digest(plan) != digest(canonical):
        raise ValueError("Synthetic PackLoop plan differs from the frozen inputs")
    return plan


def measure_panel(plan, workload):
    panel = plan["panels"][workload]
    if plan.get("kind") == HOLDOUT_KIND:
        return dict(panel, grid=panel["points"]), plan["batch"]
    if plan.get("kind") != CANDIDATE_KIND:
        return panel, plan["batch"]
    points = []
    for point in panel["points"]:
        count, shared = point["active"], point["shared_prompt_length"]
        slots = shared + sum(length - shared + WIDTH for length in point["contexts"])
        points.append(dict(point, logical_slots=slots))
    return dict(panel, grid=points, max_context=max(max(p["contexts"]) for p in points)), BATCH


def selected_points(points, *, smoke=False, start=None, stop=None, supplemental=False):
    if not points:
        raise ValueError("The calibration grid is empty")
    if supplemental and any("reusable_grid_index" not in point for point in points):
        raise ValueError("Supplemental measurement requires a cost surface plan")
    eligible = [i for i, point in enumerate(points)
                if not supplemental or point["reusable_grid_index"] is None]
    if not eligible:
        raise ValueError("No supplemental calibration points exist in this panel")
    if smoke:
        if start is not None or stop is not None:
            raise ValueError("Choose either smoke shapes or an explicit grid range")
        lo = min(eligible, key=lambda i: (points[i]["active"], sum(points[i]["contexts"])))
        full_count = max(points[i]["active"] for i in eligible)
        full = [i for i in eligible if points[i]["active"] == full_count]
        max_working_set = max(full, key=lambda i: points[i]["logical_slots"])
        longest = max(full, key=lambda i: (max(points[i]["contexts"]), sum(points[i]["contexts"])))
        indices = tuple(sorted({lo, max_working_set, longest}))
    else:
        start = 0 if start is None else start
        stop = len(points) if stop is None else stop
        if not 0 <= start < stop <= len(points):
            raise ValueError("Invalid half-open grid range")
        indices = [i for i in eligible if start <= i < stop]
        if not indices:
            raise ValueError("No eligible calibration points in this range")
    return [(i, points[i]) for i in indices]


def measurement_plan(plan, panel, batch, workload, plan_sha, work, *, commit, source_sha, seed, repeats, replays):
    report = dict(kind="huginn_packloop_four_bank_grid_measurement", diagnostic_only=True, status="plan",
                  panel=workload, depth=HUGINN_DEPTH, grid_sha256=plan_sha,
                  checkpoint_sha256=plan["checkpoint_sha256"], matrix_sha256=plan["matrix_sha256"],
                  commit=commit, source_sha256=source_sha, seed=seed, repeats=repeats, graph_replays=replays,
                  logical_slots=panel["logical_slots"], kv_bytes=panel["kv_bytes"], max_context=panel["max_context"],
                  mapping_rows=batch * HUGINN_DEPTH * WIDTH, requested_indices=[index for index, _ in work])
    if plan["kind"] == HOLDOUT_KIND:
        report["holdout_validation"] = True
    return report


class FourBankLayout(HuginnKVLayout):
    def layer_slots(self, role_layers, physical_layers):
        physical = tuple(physical_layers)
        super().layer_slots(role_layers, physical)
        recurrent = {layer.layer_id for layer in role_layers["recurrent"]}
        if len(recurrent) != 4:
            raise ValueError("The calibration needs four distinct recurrent banks")
        return tuple(self.slots if idx in recurrent else 1 for idx in physical)


def attention_rows(shape, capacity, component, layout):
    from bench.recurrent.sglang_compat import DecodeRow, PackedRow

    first, end, width = component.first, component.end, component.width
    if layout not in LAYOUTS or not 0 <= first < end <= HUGINN_DEPTH:
        raise ValueError("Invalid calibration component")
    loop_paths = [tuple(shape.paths(capacity, loop, width)) for loop in range(first, end)]
    rows = []
    for request, chains in enumerate(zip(*loop_paths, strict=True)):
        for loop, (prefix, writes) in enumerate(chains, first):
            if layout == "packed":
                rows.append(PackedRow((0,) * width, prefix, writes))
            else:
                identity = f"probe-{request}-{loop}"
                rows.extend(DecodeRow(identity, 0, len(prefix) + i, prefix + writes[:i + 1])
                            for i in range(width))
    return rows


class GridProbe:
    def __init__(self, executor, *, seed, repeats, replays):
        import torch

        self.torch, self.executor = torch, executor
        self.seed, self.repeats, self.replays = seed, repeats, replays
        self.stream = torch.cuda.Stream(device=executor.device)
        self.stream.wait_stream(torch.cuda.current_stream(executor.device))
        self.layers = tuple(executor.model.attention_layers["recurrent"])
        self.bridge = executor.bridge
        self.backend = self.bridge.runner.attn_backend
        self.adapter = self.backend.native_packloop
        pool = self.bridge.runner.token_to_kv_pool
        banks = tuple(t for layer in self.layers for t in pool.get_kv_buffer(layer.layer_id))
        if len(banks) != 8 or len({t.data_ptr() for t in banks}) != 8:
            raise ValueError("The calibration needs eight independent key/value tensors")
        if any(t.dtype != torch.bfloat16 or t.shape[0] != HUGINN_DEPTH * executor.capacity + 1 for t in banks):
            raise ValueError("Unexpected BF16 recurrent KV pool")
        with torch.cuda.stream(self.stream):
            generator = torch.Generator(device=executor.device).manual_seed(seed)
            for tensor in banks:
                # Chunk the initialization without allocating a second KV bank.
                for chunk in tensor.split(1024):
                    chunk.normal_(std=.125, generator=generator)
        self.stream.synchronize()

    def measure(self, shape, component, *, reverse):
        torch = self.torch
        queries = len(shape.contexts) * (component.end - component.first) * component.width
        with torch.cuda.stream(self.stream):
            generator = torch.Generator(device=self.executor.device).manual_seed(self.seed)
            q = [torch.empty((queries, layer.tp_q_head_num * layer.qk_head_dim), dtype=torch.bfloat16,
                             device=self.executor.device).normal_(std=.125, generator=generator)
                 for layer in self.layers]
        order = tuple(reversed(LAYOUTS)) if reverse else LAYOUTS
        seconds, reference, parity = {}, None, None
        for layout in order:
            # Do not hold two graphs over backend metadata buffers that the next layout may overwrite.
            time, outputs = self._measure_layout(shape, component, layout, q)
            seconds[layout] = time
            if reference is None:
                reference = outputs
            else:
                with torch.cuda.stream(self.stream):
                    parity = [bool(torch.equal(a, b)) for a, b in zip(reference, outputs, strict=True)]
        return dict(**asdict(component), queries=queries, layout_order=order, seconds=seconds,
                    per_layer_bit_equal=parity)

    def _measure_layout(self, shape, component, layout, q):
        torch, stream = self.torch, self.stream
        packed = layout == "packed"
        rows = attention_rows(shape, self.executor.capacity, component, layout)
        backend = self.backend
        adapter = self.adapter if packed else None
        forward = backend.forward_extend if packed else backend.forward_decode
        with torch.cuda.stream(stream):
            batch = self.bridge._stage_extend(rows) if packed else self.bridge._stage(rows)
            if batch.input_ids.numel() != len(q[0]):
                raise ValueError("Staged CUDA query count differs from the synthetic shape")
            backend.init_forward_metadata(batch)
            plan = adapter.prepare(rows, self.executor.device) if packed else None

            def attend(collect=False):
                outputs = []
                with adapter.scope(plan, expected_calls=len(q)) if packed else nullcontext():
                    for query, layer in zip(q, self.layers, strict=True):
                        output = forward(query, None, None, layer, batch, save_kv_cache=False)
                        if collect:
                            outputs.append(output)
                return outputs

            outputs = attend(collect=True)
            if any(not bool(output.isfinite().all()) for output in outputs):
                raise ValueError("Non-finite Huginn calibration output")
            for _ in range(2):
                attend()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            attend()
        start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        seconds = []
        for _ in range(self.repeats):
            with torch.cuda.stream(stream):
                graph.replay()
                start.record()
                for _ in range(self.replays):
                    graph.replay()
                stop.record()
            stop.synchronize()
            value = start.elapsed_time(stop) / (1000 * self.replays)
            if not isfinite(value) or value <= 0:
                raise ValueError("Invalid CUDA graph timing")
            seconds.append(value)
        return seconds, outputs


def cost_deltas(rows):
    measurements = {(row["first"], row["end"], row["width"]): row["seconds"] for row in rows}
    return [
        dict(layout=layout, draft=draft, width=width,
             overflow_seconds=median(measurements[0, HUGINN_DEPTH, width][layout])
             - median(measurements[0, draft, width][layout]),
             wide_seconds=median(measurements[draft, HUGINN_DEPTH, WIDTH][layout]))
        for layout in LAYOUTS for draft in DRAFT_DEPTHS for width in WIDTHS
    ]


def heldout_errors(work, rows):
    """Evaluate only after verifying the full anchor+holdout measurement receipt."""
    anchors, tests = {}, []
    for (_, point), measured in zip(work, rows, strict=True):
        costs = {(r["layout"], r["draft"], r["width"]): (r["overflow_seconds"], r["wide_seconds"])
                 for r in measured["cost_deltas"]}
        if point["role"] == "anchor":
            key = tuple(point["key"])
            if key in anchors:
                raise ValueError("Duplicate holdout interpolation anchor")
            anchors[key] = costs
        else:
            tests.append((point, costs))
    if not anchors or not tests:
        raise ValueError("Holdout audit requires measured anchors and independent controls")
    errors = []
    for point, actual in tests:
        keys, weights = zip(*((tuple(r["key"]), r["weight"]) for r in point["weights"]), strict=True)
        if (len(keys) < 2 or len(set(keys)) != len(keys) or not set(keys) <= anchors.keys()
                or any(not isfinite(w) or w <= 0 for w in weights)
                or not isclose(fsum(weights), 1, rel_tol=0, abs_tol=1e-12)):
            raise ValueError("Holdout interpolation needs distinct measured anchors and convex weights")
        for config, (fn, fw) in sorted(actual.items()):
            estimated_fn, estimated_fw = (fsum(anchors[k][config][i] * w for k, w in zip(keys, weights, strict=True))
                                          for i in (0, 1))
            if not all(isfinite(x) and x > 0 for x in (fn, fw, estimated_fn, estimated_fw)):
                raise ValueError("Invalid measured or interpolated attention costs")
            layout, draft, width = config
            errors.append(dict(case_sha256=point["case_sha256"], first_sample=point["first_sample"],
                               active=point["active"], phase=point["phase"], layout=layout, draft=draft, width=width,
                               measured_seconds=[fn, fw], estimated_seconds=[estimated_fn, estimated_fw],
                               relative_error=[abs(estimated_fn / fn - 1), abs(estimated_fw / fw - 1)],
                               pipeline_threshold_seconds=[fn / .4, estimated_fn / .4],
                               normalized_eoq_threshold=[sqrt(fw), sqrt(estimated_fw)]))
    return errors


def verify_receipt(plan, work, receipt, *, gpu, gpu_uuid, capacity_bytes):
    """Check recorded kernel measurements without allocating a GPU."""
    if any(receipt.get(field) != value for field, value in plan.items() if field != "status"):
        raise ValueError("Measurement does not match the pinned grid plan")
    if (receipt.get("gpu"), receipt.get("gpu_uuid")) != (gpu, gpu_uuid):
        raise ValueError("Measurement did not use the expected physical GPU")
    expected_identity = dict(model="huginn-3.5b", model_manifest_sha256=plan["checkpoint_sha256"],
                             gpu=A800, gpu_uuid=gpu_uuid.removeprefix("GPU-"), dtype="torch.bfloat16",
                             attention_backend="triton", page_size=1, deterministic=True,
                             kv_layout="huginn_role_compact")
    identity = receipt["identity"]
    if (any(identity.get(key) != value for key, value in expected_identity.items())
            or not identity.get("native_packloop_sha256")):
        raise ValueError("Measurement used a different SGLang engine")
    if [index for index, _ in work] != plan["requested_indices"]:
        raise ValueError("The audited work differs from the requested grid indices")
    rows = receipt["measured"]
    running = receipt["status"] == "running"
    if not isinstance(rows, list) or len(rows) > len(work) or (not running and len(rows) != len(work)):
        raise ValueError("Incomplete or overfilled measurement grid")
    if rows:
        allocated, reserved = receipt["peak_allocated_bytes"], receipt["peak_reserved_bytes"]
        if (type(allocated) is not int or type(reserved) is not int
                or not plan["kv_bytes"] <= allocated <= reserved <= capacity_bytes):
            raise ValueError("Recorded memory does not fit the planned KV pool and physical GPU")
    all_equal, all_positive = True, True
    for measurement, (index, point) in zip(rows, work[:len(rows)], strict=True):
        if measurement["index"] != index or digest(measurement["point"]) != digest(point):
            raise ValueError("Measurement changed grid order or geometry")
        timing = measurement["components"]
        expected_components = components()
        if not isinstance(timing, list) or len(timing) != len(expected_components):
            raise ValueError("Measurement does not cover all kernel components")
        for i, (row, part) in enumerate(zip(timing, expected_components, strict=True)):
            order = tuple(reversed(LAYOUTS)) if (index + i) % 2 else LAYOUTS
            queries = point["active"] * (part.end - part.first) * part.width
            if (any(row[key] != value for key, value in asdict(part).items())
                    or tuple(row["layout_order"]) != order or row["queries"] != queries
                    or set(row["seconds"]) != set(LAYOUTS)):
                raise ValueError("Component layout, query count or measurement order differs")
            repeats = row["seconds"].values()
            if any(not isinstance(values, list) or len(values) != plan["repeats"]
                   or any(type(t) not in (int, float) or not isfinite(t) or t <= 0 for t in values)
                   for values in repeats):
                raise ValueError("Invalid per-layout CUDA timing samples")
            parity = row["per_layer_bit_equal"]
            if not isinstance(parity, list) or len(parity) != 4 or any(type(bit) is not bool for bit in parity):
                raise ValueError("Missing output comparison for one or more recurrent layers")
            all_equal &= all(parity)
        deltas = cost_deltas(timing)
        if measurement["cost_deltas"] != deltas:
            raise ValueError("Reported costs differ from recomputed CUDA timings")
        all_positive &= all(row["overflow_seconds"] > 0 for row in deltas)
    expected = "mismatch" if not all_equal else "invalid_cost" if not all_positive else "ok"
    if not running and (receipt["status"] != expected or receipt["all_outputs_bit_equal"] is not all_equal
                        or receipt["positive_costs"] is not all_positive):
        raise ValueError("Terminal status contradicts measured parity or costs")
    result = dict(kind="huginn_packloop_four_bank_grid_receipt_audit", diagnostic_only=True,
                  status=receipt["status"], gpu_uuid=gpu_uuid, panel=plan["panel"], grid_sha256=plan["grid_sha256"],
                  measured_points=len(rows), requested_points=len(work), all_measured_outputs_bit_equal=all_equal,
                  positive_measured_costs=all_positive)
    if receipt["status"] == "ok" and plan.get("holdout_validation"):
        result["holdout_errors"] = heldout_errors(work, rows)
    return result


def run_cuda(args, report, work, uuid, output):
    import torch

    from bench.recurrent.sglang_huginn import verify_huginn_backend
    from bench.recurrent.sglang_ouro import SGLangArena, load_recurrent_runner

    if torch.cuda.device_count() != 1:
        raise ValueError("Pin one A800 before loading the Huginn calibration")
    device = torch.cuda.get_device_properties(0)
    if (device.name, str(device.uuid)) != (A800, uuid.removeprefix("GPU-")):
        raise ValueError("CUDA device differs from the leased A800")
    pins = verify_upstream(True)
    backend_path = args.huginn_backend_root.resolve()
    backend = verify_huginn_backend(backend_path, loopspec_commit=pins["loopspec"], copyloop_commit=pins["copyloop"])
    capacity, rows = report["logical_slots"], report["mapping_rows"]
    layout = FourBankLayout(HUGINN_DEPTH, capacity, ())
    sys.path.insert(0, str(backend_path))
    try:
        runner, make_state = load_recurrent_runner(
            args.assets / "models" / MODELS["huginn-3.5b"], layout.slots, rows, dtype="bfloat16",
            context=report["max_context"] + WIDTH, seed=args.seed, deterministic=True, mem_fraction_static=.86,
            compact_huginn_layout=layout, native_packloop=True,
        )
    finally:
        sys.path.pop(0)
    if layer_kv_bytes(runner.compact_layer_slots, **runner.compact_pool_geometry) != report["kv_bytes"]:
        raise ValueError("Physical allocation disagrees with the sealed KV plan")
    executor = SGLangArena(runner, HUGINN_DEPTH, capacity, rows, make_state, timelines=HUGINN_DEPTH)
    report.update(status="running", identity=engine_identity(executor, "huginn-3.5b",
                                                            report["checkpoint_sha256"], backend), measured=[])
    write_json(output, report)
    mismatch, invalid = False, False
    with torch.inference_mode():
        probe = GridProbe(executor, seed=args.seed, repeats=args.repeats, replays=args.replays)
        for index, point in work:
            shape = frozen_shape(point) if point.get("role") == "holdout" else SyntheticShape(
                tuple(point["contexts"]), point["shared_prompt_length"],
            )
            timing = [probe.measure(shape, component, reverse=(index + i) % 2 != 0)
                      for i, component in enumerate(components())]
            deltas = cost_deltas(timing)
            mismatch |= not all(all(row["per_layer_bit_equal"]) for row in timing)
            invalid |= not all(row["overflow_seconds"] > 0 for row in deltas)
            report["measured"].append(dict(index=index, point=point, components=timing, cost_deltas=deltas))
            report.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                          peak_reserved_bytes=torch.cuda.max_memory_reserved())
            write_json(output, report)
            print(f"Grid {args.panel} index {index} sealed", flush=True)
    report.update(status="mismatch" if mismatch else "invalid_cost" if invalid else "ok",
                  all_outputs_bit_equal=not mismatch, positive_costs=not invalid)
    write_json(output, report)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", required=True, type=Path)
    inputs = cli.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--reference", type=Path)
    inputs.add_argument("--single-pass-cohort", type=Path)
    cli.add_argument("--mixed64-plan", nargs=2, metavar=("PATH", "SHA256"))
    cli.add_argument("--plan", required=True, type=Path)
    cli.add_argument("--plan-sha256", required=True)
    cli.add_argument("--panel", choices=("historical", "independent"), required=True)
    cli.add_argument("--smoke", action="store_true")
    cli.add_argument("--start-index", type=int)
    cli.add_argument("--stop-index", type=int)
    cli.add_argument("--supplemental", action="store_true", help="Measure candidate knots absent from the archived grid")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--plan-only", action="store_true")
    mode.add_argument("--audit-receipt", type=Path, help="Verify an existing CUDA receipt without loading the model")
    cli.add_argument("--gpu", type=int, choices=(4, 5, 6, 7))
    cli.add_argument("--huginn-backend-root", type=Path)
    cli.add_argument("--seed", type=int, default=20261125)
    cli.add_argument("--repeats", type=int, default=3)
    cli.add_argument("--replays", type=int, default=5)
    cli.add_argument("--output", required=True, type=project_path)
    args = cli.parse_args()
    if (args.repeats < 2 or args.replays < 1 or not args.plan_only and args.gpu is None
            or not (args.plan_only or args.audit_receipt) and args.huginn_backend_root is None):
        cli.error("Use at least two repeats, specify the assigned GPU for measure/audit and the backend for CUDA")
    plan = verified_plan(args.plan, args.plan_sha256, args.assets, args.reference,
                         cohort=args.single_pass_cohort, mixed64_plan=args.mixed64_plan)
    panel, batch = measure_panel(plan, args.panel)
    holdout = plan.get("kind") == HOLDOUT_KIND
    if holdout and (args.smoke or args.supplemental or args.start_index is not None or args.stop_index is not None):
        cli.error("Measure the complete holdout plan with all interpolation anchors")
    work = selected_points(panel["grid"], smoke=args.smoke, start=args.start_index, stop=args.stop_index,
                           supplemental=args.supplemental)
    report = measurement_plan(plan, panel, batch, args.panel, args.plan_sha256, work,
                              commit=git_revision(ROOT), source_sha=sha256_file(Path(__file__)),
                              seed=args.seed, repeats=args.repeats, replays=args.replays)
    with lease_directory(args.output.parent):
        if args.output.exists():
            cli.error("Choose a new measurement output path")
        if args.plan_only:
            write_json(args.output, report)
            return 0
        if args.audit_receipt:
            uuid, _, _ = query_gpu(args.gpu)
            raw = args.audit_receipt.read_bytes()
            verified = verify_receipt(report, work, decode_json_bytes(args.audit_receipt, raw),
                                      gpu=args.gpu, gpu_uuid=uuid, capacity_bytes=query_gpu_capacity(uuid))
            write_json(args.output, dict(verified, receipt_sha256=sha256(raw).hexdigest()))
            return 0 if verified["status"] == "ok" else 1
        with lease_idle_gpu(args.gpu) as (uuid, _):
            if panel["kv_bytes"] >= query_gpu_capacity(uuid):
                raise ValueError("Planned recurrent KV alone exceeds this GPU")
            os.environ.update(CUDA_VISIBLE_DEVICES=uuid, HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
            report.update(gpu=args.gpu, gpu_uuid=uuid)
            run_cuda(args, report, work, uuid, args.output)
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
