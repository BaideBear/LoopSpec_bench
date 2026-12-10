"""Interleaved, real-acceptance WFD eager / graph-adapter-eager / graph A/B."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.common import digest, read_json, write_json
from bench.report import reference_records
from bench.worker import WfdRuntime


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["ouro-1.4b", "ouro-2.6b"])
    parser.add_argument("--depth", required=True, type=int, choices=[1, 2])
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    import torch
    torch.set_num_threads(4)
    torch.manual_seed(20261125)
    directory = ROOT / f"results/wfd_cuda_graph_ab_20261125/{args.model}_d{args.depth}"
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / "requests.jsonl"
    if output.exists():
        raise FileExistsError(f"Keep previous measurements; choose a separate run: {output}")
    previous = read_json(ROOT / f"results/a800_20261125/full_wfd_torch/main/wfd_{args.model}_d{args.depth}_b1_greedy.status.json")
    assert previous["status"] == "ok" and previous["model_identity"]["weights_verified"]
    job = {**previous["job"], "wfd_engine": "eager", "max_new_tokens": args.tokens, "repeats": args.repeats}
    samples = read_json(ROOT / "data/loopspec_bench/fixed_samples.json")["records"]
    refs = reference_records(ROOT / "results/a800_20261125/full/reference")
    metadata = {"status": "running", "model": args.model, "draft_depth": args.depth,
                "max_new_tokens": args.tokens, "repeats": args.repeats, "batch_size": 1,
                "gpu": torch.cuda.get_device_name(), "compute_capability": torch.cuda.get_device_capability(),
                "seed": 20261125, "warmup_tokens": 8,
                "order": "three-engine rotation across samples/repeats, seeded permutation per sample",
                "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in (ROOT/"bench/wfd_cuda_graph.py", ROOT/"bench/worker.py", Path(__file__).resolve())}}
    write_json(directory / "status.json", metadata)
    try:
        runtime = WfdRuntime(job, Path(job["model_root"]) / job["model_directories"][args.model])
        from bench.wfd_cuda_graph import OuroBlocksCudaGraph
        engines = {"eager": runtime.blocks}
        for name in ("graph_adapter_eager", "cuda_graph"):
            engines[name] = OuroBlocksCudaGraph(runtime.model, T_total=4,
                max_seq_len=job["max_context_tokens"], replay_enabled=name == "cuda_graph")
        with torch.inference_mode():
            warmups = {}
            warm_ids = runtime.tokenizer.encode(samples[0]["prompt"], add_special_tokens=True)
            for name, blocks in engines.items():
                runtime.blocks, job["wfd_engine"] = blocks, name
                started = time.perf_counter()
                result = runtime.generate(warm_ids, budget=8)
                torch.cuda.synchronize()
                warmups[name] = {"seconds": time.perf_counter() - started,
                                  "capture_seconds": result["graph_setup_seconds_this_request"],
                                  "graph_count": result.get("graph_count", 0)}
                print("warmup", name, warmups[name], flush=True)
            metadata["warmups"] = warmups
            write_json(directory / "status.json", metadata)
            with output.open("x") as stream:
                count = 0
                for repeat in range(args.repeats):
                    for index, sample in enumerate(samples):
                        ids = runtime.tokenizer.encode(sample["prompt"], add_special_tokens=True)
                        reference = refs[(args.model, sample["id"], digest(ids), previous["model_identity"]["manifest_sha256"])][:args.tokens]
                        assert len(reference) == args.tokens
                        order = list(engines)
                        random.Random(20261125 + index).shuffle(order)
                        offset = repeat % len(order)
                        order = order[offset:] + order[:offset]
                        for order_index, name in enumerate(order):
                            blocks = engines[name]
                            runtime.blocks, job["wfd_engine"] = blocks, name
                            before = getattr(blocks, "graph_replays", 0)
                            torch.cuda.synchronize()
                            started = time.perf_counter()
                            result = runtime.generate(ids)
                            torch.cuda.synchronize()
                            elapsed = time.perf_counter() - started
                            assert len(result["token_ids"]) == 1 and len(result["token_ids"][0]) == args.tokens
                            assert result["graph_setup_seconds_this_request"] == 0, "Capture occurred inside measured request"
                            result.update(engine=name, model=args.model, draft_depth=args.depth, batch_size=1,
                                sample_id=sample["id"], dataset=sample["dataset"], repeat=repeat,
                                order_index=order_index, request_seconds=elapsed, timing_scope="engine_request",
                                input_sha256=digest(ids), output_tokens=args.tokens,
                                model_manifest_sha256=previous["model_identity"]["manifest_sha256"],
                                reference_exact_match=result["token_ids"][0] == reference,
                                graph_replays_this_request=getattr(blocks, "graph_replays", 0) - before)
                            stream.write(json.dumps(result, allow_nan=False) + "\n")
                            stream.flush()
                            count += 1
                            print(f"{count}/90 {name} {sample['id']} r{repeat} {elapsed:.4f}s ref={result['reference_exact_match']} rejects={result['n_drafts_rejected']}", flush=True)
                assert count == len(engines) * len(samples) * args.repeats
        metadata.update(status="ok", records=count)
    except BaseException as error:
        metadata.update(status="failed", error=repr(error))
        raise
    finally:
        write_json(directory / "status.json", metadata)


if __name__ == "__main__":
    main()
