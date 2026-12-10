"""Finite tree-free segment-graph qualification on one original frozen group."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
from types import SimpleNamespace

from bench.common import ROOT, digest, git_revision, read_json, write_json
from bench.recurrent import paired64
from bench.recurrent.benchmark import measure_fixed_arm, run_arm, token_difference
from bench.recurrent.matrix import CONFIG
from bench.recurrent.runtime import Request, Runtime
from scripts.plan_forest_mixed64 import ORIGINAL_FROZEN_SHA
from scripts.probe_forest import canonical_free_slot_placement
from scripts.run_forest_mixed64 import load_executor
from scripts.run_shared_a800_cell import lease_directory, lease_idle_gpu


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source-run", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--batch", required=True, type=int)
    cli.add_argument("--gpu", required=True, type=int)
    cli.add_argument("--measure", action="store_true")
    cli.add_argument("--graph-span", choices=("segment", "single", "affine"), default="segment")
    cli.add_argument("--graph-entries", type=int, default=16)
    args = cli.parse_args()
    if args.output.exists():
        raise ValueError("Keep existing graph qualification evidence")
    launch = read_json(args.source_run / "launch.json")
    job = next(j for j in launch["jobs"] if j["batch"] == args.batch and j.get("role", "speed") == "speed")
    command = job["command"]

    def option(name):
        return Path(command[command.index(name) + 1])

    plan = read_json(option("--plan"))
    cell = next(c for c in plan["cells"] if
                (c["model"], c["draft"], c["workload"], c["batch"])
                == ("huginn-3.5b", 8, "independent", args.batch))
    config = read_json(CONFIG)
    assets, cohort = option("--assets"), option("--cohort")
    records, cases = paired64.load_cases(config, assets, cohort, cell["model"], "independent", args.batch)
    slots = paired64.frozen_slots((option("--mixed64-plan"), ORIGINAL_FROZEN_SHA), config,
                                 cell["model"], "independent", args.batch, records, cases)
    keys = slots[0]
    args.output.mkdir(parents=True)
    write_json(args.output / "input.json", dict(kind="tree-free-core-graph-development",
        source=git_revision(ROOT), frozen_plan_sha256=ORIGINAL_FROZEN_SHA,
        samples=keys, tokens=[records[k][0] for k in keys], formal64=False,
        diagnostic_output_budget=4, timed_speed_measurements=3 if args.measure else 0,
        tree_algorithm_used=False, graph_span=args.graph_span, graph_entries=args.graph_entries))
    with lease_directory(args.output.with_name(args.output.name + ".lease")), lease_idle_gpu(args.gpu, wait_seconds=30) as (gpu, _):
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu
        import torch
        executor, backend = load_executor(SimpleNamespace(assets=assets,
            huginn_backend_root=option("--huginn-backend-root"), mem_fraction_static=.94), plan, cell)
        from bench.recurrent.sglang_core_graph import CoreSegmentGraphs
        executor.bridge.core_segment_graphs = CoreSegmentGraphs(executor.bridge,
            max_entries=args.graph_entries, replay_span=args.graph_span)
        requests = [Request(f"qualify/{i}/{k}", records[k][0], 4) for i, k in enumerate(keys)]
        outputs, traces, work = {}, {}, {}
        ordinary = executor.bridge.core_quiet
        for mode in ("metadata", "graph"):
            canonical_free_slot_placement(executor)
            executor.use_quiet_execution(mode)
            seen = []

            def observe(rows, hidden, injected, iterations, stride, **kwargs):
                inputs = hidden.clone()
                result = (ordinary(rows, hidden, injected, iterations, stride, reuse_metadata=True)
                          if mode == "metadata" else executor.bridge.core_segment_graphs.run(
                              rows, hidden, injected, iterations, stride))
                if not seen:
                    locations = torch.tensor([row.kv_path[-1] + offset * stride
                        for offset in range(iterations) for row in rows], device=hidden.device)
                    pool = executor.bridge.runner.token_to_kv_pool
                    layers = executor.bridge.runner.model.attention_layers["recurrent"]
                    seen.append(dict(rows=[asdict(r) for r in rows], iterations=iterations,
                        hidden_input=inputs.cpu(), hidden_output=result.hidden.cpu(),
                        keys=[pool.get_key_buffer(layer.layer_id)[locations].cpu() for layer in layers],
                        values=[pool.get_value_buffer(layer.layer_id)[locations].cpu() for layer in layers]))
                return result

            if mode == "metadata":
                executor.bridge.core_quiet = observe
            else:
                graph_run = executor.bridge.core_segment_graphs.run
                # Avoid recursion through the observer.
                def graph_observe(rows, hidden, injected, iterations, stride):
                    result = graph_run(rows, hidden, injected, iterations, stride)
                    if not seen:
                        pool = executor.bridge.runner.token_to_kv_pool
                        locations = torch.tensor([row.kv_path[-1] + o * stride
                            for o in range(iterations) for row in rows], device=hidden.device)
                        layers = executor.bridge.runner.model.attention_layers["recurrent"]
                        seen.append(dict(rows=[asdict(r) for r in rows], iterations=iterations,
                            hidden_input=hidden.cpu(), hidden_output=result.hidden.cpu(),
                            keys=[pool.get_key_buffer(l.layer_id)[locations].cpu() for l in layers],
                            values=[pool.get_value_buffer(l.layer_id)[locations].cpu() for l in layers]))
                    return result
                executor.bridge.core_segment_graphs.run = graph_observe
            result = run_arm(Runtime(executor, args.batch, cell["arena"]["rows"], quiet_window=8),
                             requests, "wavefront", 8, target_depth=32)
            executor.bridge.core_quiet = ordinary
            if mode == "graph":
                executor.bridge.core_segment_graphs.run = graph_run
            outputs[mode] = result[0]
            traces[mode] = seen
            work[mode] = executor.quiet_execution_snapshot()
            torch.save(seen, args.output / f"{mode}-first-segment.pt")
            write_json(args.output / f"{mode}.json", dict(result=asdict(result[0]),
                                                        diagnostics=result[1], quiet=work[mode]))
        if not all(traces.values()):
            raise ValueError("No quiet graph segments observed")
        a, b = traces["metadata"][0], traces["graph"][0]
        comparisons = {}
        for field in ("hidden_input", "hidden_output", "keys", "values"):
            left = a[field] if isinstance(a[field], list) else [a[field]]
            right = b[field] if isinstance(b[field], list) else [b[field]]
            comparisons[field] = [dict(exact=torch.equal(x, y),
                max_absolute=float((x.float()-y.float()).abs().max()),
                finite=bool(torch.isfinite(x).all() and torch.isfinite(y).all()))
                for x, y in zip(left, right, strict=True)]
        write_json(args.output / "qualification.json", dict(status="complete",
            source=git_revision(ROOT), gpu_uuid=gpu, backend=backend,
            first_segment_rows_match=a["rows"] == b["rows"],
            first_segment_iterations_match=a["iterations"] == b["iterations"],
            tensor_comparisons=comparisons, graph=executor.bridge.core_segment_graphs.work,
            tokens_match={k:v.tokens for k,v in outputs["metadata"].requests.items()}
                         == {k:v.tokens for k,v in outputs["graph"].requests.items()},
            work_match=[(r.forwards, r.mixed_forwards, r.max_width,
                         {k:(v.loop_steps, v.loop_rows) for k,v in r.requests.items()})
                        for r in outputs.values()][0]
                       == [(r.forwards, r.mixed_forwards, r.max_width,
                            {k:(v.loop_steps, v.loop_rows) for k,v in r.requests.items()})
                           for r in outputs.values()][1],
            qualification_only=True, speedup_claim=False))
        if args.measure:
            if (a["rows"] != b["rows"] or any(not c["exact"]
                    for values in comparisons.values() for c in values)
                    or {k:v.tokens for k,v in outputs["metadata"].requests.items()}
                       != {k:v.tokens for k,v in outputs["graph"].requests.items()}):
                raise ValueError("Graph speed screening requires the exact first-segment gate")
            requests = [Request(f"speed/{i}/{k}", records[k][0], plan["tokens"])
                        for i,k in enumerate(keys)]
            speed = {}
            for mode in ("metadata", "graph", "ar"):
                executor.use_quiet_execution(None if mode == "ar" else mode)
                canonical_free_slot_placement(executor)
                before = dict(executor.bridge.core_segment_graphs.work)
                packet, sequences = measure_fixed_arm(
                    Runtime(executor, args.batch, cell["arena"]["rows"],
                            quiet_window=1 if mode == "ar" else 8),
                    requests, None, "ar" if mode == "ar" else "wavefront", 8,
                    torch.cuda.synchronize, torch.cuda.max_memory_allocated,
                    torch.cuda.reset_peak_memory_stats, target_depth=32,
                    require_full_batch=True, formal=True, shared_ar_only=True)
                after = executor.bridge.core_segment_graphs.work
                speed[mode] = dict(timing=packet, sequences=sequences,
                    graph_work={k:after[k]-before[k] for k in before})
                write_json(args.output / f"speed-{mode}.json", speed[mode])
            differences = {mode:token_difference(speed[mode]["sequences"], speed["ar"]["sequences"])
                           for mode in ("metadata", "graph")}
            write_json(args.output / "speed-screen.json", dict(
                status="complete", source=git_revision(ROOT), gpu_uuid=gpu,
                one_original_group=True, timings_per_arm=1, tokens=plan["tokens"],
                new_calibration=False, source_slot=0, formal64=False,
                first_shared_ar_difference=differences, graph_capture_time_included=True,
                snapshots=speed))
        print(json.dumps(dict(stage="complete", output=str(args.output)), ensure_ascii=False))


if __name__ == "__main__":
    main()
