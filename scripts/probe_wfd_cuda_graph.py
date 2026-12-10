"""Short same-model A/B gate for the genuine WFD scheduler with captured R."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.common import read_json, write_json
from bench.worker import WfdRuntime


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="ouro-1.4b", choices=["ouro-1.4b", "ouro-2.6b"])
    parser.add_argument("--depth", type=int, choices=[1, 2], default=1)
    parser.add_argument("--tokens", type=int, default=16)
    args = parser.parse_args()
    import torch
    torch.set_num_threads(4)
    status = read_json(ROOT / f"results/a800_20261125/full_wfd_torch/main/wfd_{args.model}_d{args.depth}_b1_greedy.status.json")
    assert status["status"] == "ok" and status["model_identity"]["weights_verified"]
    job = {**status["job"], "wfd_engine": "eager", "max_new_tokens": args.tokens}
    runtime = WfdRuntime(job, Path(job["model_root"]) / job["model_directories"][args.model])
    eager_blocks = runtime.blocks
    from bench.wfd_cuda_graph import OuroBlocksCudaGraph
    graph_blocks = OuroBlocksCudaGraph(runtime.model, T_total=4, max_seq_len=job["max_context_tokens"])
    sample = read_json(ROOT / "data/loopspec_bench/fixed_samples.json")["records"][0]
    ids = runtime.tokenizer.encode(sample["prompt"], add_special_tokens=True)
    records = []
    with torch.inference_mode():
        for engine, blocks in (("eager", eager_blocks), ("cuda_graph", graph_blocks)):
            runtime.job["wfd_engine"] = engine
            runtime.blocks = blocks
            started = time.perf_counter()
            warm = runtime.generate(ids, budget=8)
            torch.cuda.synchronize()
            warm_seconds = time.perf_counter() - started
            started = time.perf_counter()
            result = runtime.generate(ids)
            torch.cuda.synchronize()
            result.update(request_seconds=time.perf_counter() - started,
                          warmup_seconds=warm_seconds, sample_id=sample["id"], model=args.model,
                          draft_depth=args.depth, output_tokens=args.tokens)
            records.append(result)
            print(json.dumps({key:value for key,value in result.items() if key != "token_ids"}), flush=True)
    equal = records[0]["token_ids"] == records[1]["token_ids"]
    output = ROOT / f"results/wfd_cuda_graph_probe/{args.model}_d{args.depth}_{args.tokens}tokens.json"
    write_json(output, {"eager_graph_exact_match": equal,
                       "graph_over_eager_speedup": records[0]["request_seconds"] / records[1]["request_seconds"],
                       "records": records})
    print(f"Exact tokens: {equal}; wrote {output}", flush=True)


if __name__ == "__main__":
    main()
