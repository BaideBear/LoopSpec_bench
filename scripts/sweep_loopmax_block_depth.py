"""Run fixed Block=1/2 LoopMax server cases for a small batch sweep."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time

import requests


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--drafter", required=True)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--fewshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batches", nargs="+", type=int, default=[4, 16])
    parser.add_argument("--blocks", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--tokens", type=int, default=512)
    args = parser.parse_args()

    work = args.root / "loopmax-20261210"
    python = args.root / "runtime/.venvs/loopmax/bin/python"
    args.output.mkdir(parents=True, exist_ok=True)
    results = {}
    port = 30100
    for batch in args.batches:
        for blocks in args.blocks:
            name = f"b{batch}-blocks{blocks}"
            port += 1
            log = work / f"{name}.log"
            env = os.environ.copy()
            env.update(
                TMPDIR=str(work / "tmp"),
                TRITON_CACHE_DIR=str(work / "tmp/triton"),
                CUDA_CACHE_PATH=str(work / "tmp/cuda"),
                LOOPMAX_CACHE=str(work / "loopmax-cache"),
                LOOPMAX_BLOCKS=str(blocks),
                HF_HUB_OFFLINE="1",
                TRANSFORMERS_OFFLINE="1",
                PATH=f"{args.root}/toolchains/cuda-13.0.88/bin:{args.root}/runtime/.venvs/loopmax/bin:/usr/bin:/bin",
                LD_LIBRARY_PATH=f"{args.root}/cuda-13.0/compat",
                CUDA_VISIBLE_DEVICES="5",
            )
            with log.open("w") as stream:
                server = subprocess.Popen(
                    ["bash", "scripts/serve_sglang.sh", "loopmax", args.target, args.drafter,
                     "--port", str(port), "--max-running-requests", str(batch),
                     "--mem-fraction-static", "0.72"],
                    cwd=work, env=env, stdout=stream, stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            try:
                deadline = time.monotonic() + 180
                while time.monotonic() < deadline:
                    try:
                        if requests.get(f"http://127.0.0.1:{port}/model_info", timeout=2).ok:
                            break
                    except requests.RequestException:
                        pass
                    time.sleep(1)
                else:
                    raise RuntimeError(f"{name}: server did not become ready")
                out = args.output / f"{name}.json"
                subprocess.run(
                    [str(python), str(work / "bench_server_concurrent.py"),
                     "--port", str(port), "--target", args.target,
                     "--cohort", str(args.cohort), "--fewshot", str(args.fewshot),
                     "--output", str(out), "--requests", str(batch),
                     "--tokens", str(args.tokens)],
                    cwd=work, check=True, env=env,
                )
                results[name] = json.loads(out.read_text())["tokens_per_second"]
                (args.output / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
            finally:
                try:
                    os.killpg(server.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    server.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(server.pid, signal.SIGKILL)
                time.sleep(8)
    (args.output / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
