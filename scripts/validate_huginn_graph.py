"""Check real graph replay against identical adapter math and original eager."""
from collections import defaultdict
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.common import read_json, write_json


def main():
    wait_for = ROOT / "results/huginn_humaneval_20261126/ouro_math_batches"
    while True:
        statuses = [read_json(p) for p in wait_for.glob("*.status.json")]
        if len(statuses) == 8 and all(s["status"] == "ok" for s in statuses):
            break
        if any(s["status"] in ("failed", "oom", "timeout") for s in statuses):
            raise RuntimeError("Inspect the batch jobs before using their GPU")
        print("Waiting for GPU 0 batch jobs", flush=True)
        time.sleep(30)
    import torch
    from bench.worker import WfdRuntime
    from bench.report import reference_records
    base = ROOT / "results/huginn_humaneval_20261126/huginn_bank_v2/full"
    refs = reference_records(base / "reference")
    destination = ROOT / "results/huginn_humaneval_20261126/huginn_graph_validation"
    destination.mkdir(parents=True, exist_ok=True)
    output = destination / "requests.jsonl"
    if output.exists():
        raise FileExistsError("Do not overwrite graph validation")
    job = read_json(ROOT / "configs/latency_huginn.json")
    job.update(model="huginn-3.5b", method="wfd", batch_size=1, mode="greedy",
               max_context_tokens=2048, measure_latency=False, draft_depth=8)
    path = ROOT / "models/Huginn-3.5B"
    assert read_json(path / "benchmark_manifest.json")["weights_verified"]
    runtime = WfdRuntime(job, path)
    from bench.huginn_wfd import ControlledHuginnBlocks, HuginnBlocksCudaGraph
    groups = defaultdict(dict)
    with output.open("x") as stream, torch.inference_mode():
        for depth in (8, 16):
            rows = [json.loads(line) for line in (base / "main" / f"wfd_huginn-3.5b_d{depth}_b1_greedy.jsonl").read_text().splitlines()]
            selected = {}
            for row in rows:
                if row["repeat"] != 0:
                    continue
                key = row["model"], row["sample_id"], row["input_sha256"], row["model_manifest_sha256"]
                if row["token_ids"][0] != refs[key]:
                    selected.setdefault(row["dataset"], row)
            assert len(selected) == 3
            for engine in ("eager", "graph_adapter_eager", "cuda_graph"):
                runtime.job.update(wfd_engine=engine, draft_depth=depth)
                cls = ControlledHuginnBlocks if engine == "eager" else HuginnBlocksCudaGraph
                kwargs = {} if engine == "eager" else dict(replay_enabled=engine == "cuda_graph")
                runtime.blocks = cls(runtime.model, T_total=32, max_seq_len=2048,
                                     seed=job["seed"], **kwargs)
                for dataset, source in selected.items():
                    generated = runtime.generate(source["input_ids"])
                    key = source["model"], source["sample_id"], source["input_sha256"], source["model_manifest_sha256"]
                    row = dict(engine=engine, draft_depth=depth, dataset=dataset,
                        sample_id=source["sample_id"], reference_exact=generated["token_ids"][0] == refs[key],
                        reproduces_full_run=generated["token_ids"] == source["token_ids"], **generated)
                    groups[depth, dataset][engine] = row
                    stream.write(json.dumps(row) + "\n")
                    stream.flush()
                    print(depth, dataset, engine, "reference", row["reference_exact"], flush=True)
                runtime.blocks = None
                torch.cuda.empty_cache()
    differences = []
    for key, engines in groups.items():
        a, b = engines["graph_adapter_eager"], engines["cuda_graph"]
        for field in ("token_ids", "n_drafts_proposed", "n_drafts_accepted", "n_drafts_rejected", "n_rollback_events", "n_r_calls"):
            if a[field] != b[field]:
                differences.append(dict(case=key, field=field))
    summary = dict(requests=18, graph_control_pairs=len(groups), differences=differences,
        graph_reproduces_full_run=all(g["cuda_graph"]["reproduces_full_run"] for g in groups.values()),
        reference_exact_by_engine={engine:sum(g[engine]["reference_exact"] for g in groups.values())
                                   for engine in ("eager", "graph_adapter_eager", "cuda_graph")},
        note="Selected one full-run reference-mismatching sample per depth and dataset. This is a correctness diagnostic, not a timing experiment.")
    write_json(destination / "summary.json", summary)
    print(json.dumps(summary), flush=True)
    assert not differences
    assert summary["graph_reproduces_full_run"]


if __name__ == "__main__":
    main()
