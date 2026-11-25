import argparse
from concurrent.futures import ThreadPoolExecutor
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys

from .common import ROOT, job_digest, read_json, unsupported_reason, write_json


def plan(config, model_root, samples, run_root):
    jobs = []
    axes = itertools.product(config["methods"], config["models"], config["draft_depths"],
                             config["batch_sizes"], config["modes"])
    for method, model, depth, batch, mode in axes:
        identity = f"{method}_{model}_d{depth}_b{batch}_{mode}"
        job = {**config, "id": identity, "method": method, "model": model,
               "draft_depth": depth, "batch_size": batch, "mode": mode,
               "model_root": str(model_root.resolve()), "samples": str(samples.resolve()),
               "max_context_tokens": 2048, "output": str((run_root / (identity + ".jsonl")).resolve()),
               "server_log": str((run_root / (identity + ".server.log")).resolve())}
        job["config_hash"] = job_digest(job)
        jobs.append(job)
    return jobs


def worker_command(job_path, job, gpu, container):
    environment = "wfd" if job["method"] == "reference" else job["method"]
    python = ROOT / ".venvs" / environment / "bin/python"
    command = [str(python), "-m", "bench.worker", "--job", str(job_path)]
    if not container:
        return command
    mounts = ["-v", "/data1:/data1", "-v", "/home/bjh/.local/bin:/home/bjh/.local/bin:ro"]
    (ROOT / "local/container-home").mkdir(parents=True, exist_ok=True)
    return ["docker", "run", "--rm", "--init", "--gpus", f"device={gpu}", "--ipc=host",
            "--network=host", "--user", f"{os.getuid()}:{os.getgid()}", *mounts,
            "-w", str(ROOT), "-e", "CUDA_VISIBLE_DEVICES=0", "-e", "OMP_NUM_THREADS=4",
            "-e", "MKL_NUM_THREADS=4", "-e", "TOKENIZERS_PARALLELISM=false",
            "-e", "HF_HUB_OFFLINE=1", "-e", "HF_HOME=" + job["model_root"] + "/hf-cache",
            "-e", "TRITON_CACHE_DIR=" + str(ROOT / "local/triton"),
            "-e", "HOME=" + str(ROOT / "local/container-home"), "-e", "USER=benchmark", "-e", "LOGNAME=benchmark",
            "-e", "TORCHINDUCTOR_CACHE_DIR=" + str(ROOT / "local/inductor"),
            "-e", "XDG_CACHE_HOME=" + str(ROOT / "local/cache"),
            "-e", "NO_PROXY=127.0.0.1,localhost", "-e", "no_proxy=127.0.0.1,localhost",
            "--entrypoint", "/bin/bash", container, "-c", 'exec "$@"', "bench", *command]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/matrix.json")
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpus", default="1")
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--batches", nargs="+", type=int)
    parser.add_argument("--depths", nargs="+", type=int)
    parser.add_argument("--container", default="")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--timeout", type=int, default=7200)
    parser.add_argument("--tokens", type=int)
    parser.add_argument("--repeats", type=int)
    args = parser.parse_args()
    config = read_json(args.config)
    for option, key in ((args.methods, "methods"), (args.models, "models"),
                        (args.batches, "batch_sizes"), (args.depths, "draft_depths")):
        if option:
            config[key] = option
    for option, key in ((args.tokens, "max_new_tokens"), (args.repeats, "repeats")):
        if option is not None:
            if option < 1:
                parser.error("tokens and repeats must be positive")
            config[key] = option
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = plan(config, args.model_root, args.samples, args.output)
    write_json(args.output / "plan.json", jobs)
    pending = []
    for job in jobs:
        job_path = args.output / (job["id"] + ".job.json")
        status_path = Path(job["output"]).with_suffix(".status.json")
        if status_path.exists():
            status = read_json(status_path)
            if job_digest(status["job"]) != job["config_hash"]:
                raise ValueError("Existing output uses a different configuration; choose a new output directory")
            if status["status"] in ("ok", "unsupported") or not args.retry_failed:
                continue
        write_json(job_path, job)
        reason = unsupported_reason(job["method"], job["batch_size"], job["mode"], job["draft_depth"])
        if reason:
            write_json(status_path, {"job": job, "status": "unsupported", "reason": reason})
        else:
            pending.append((job_path, job))
    print(f"Matrix: {len(jobs)} jobs; {len(pending)} runnable/pending", flush=True)
    if not args.execute:
        return
    devices = args.gpus.split(",")

    def execute_queue(item):
        index, gpu = item
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
                   TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1",
                   HF_HOME=str(args.model_root / "hf-cache"), no_proxy="127.0.0.1,localhost",
                   NO_PROXY="127.0.0.1,localhost")
        for job_path, job in pending[index::len(devices)]:
            job["port"] = 32000 + int(gpu)
            write_json(job_path, job)
            command = worker_command(job_path.resolve(), job, gpu, args.container)
            print(f"GPU {gpu}: {job['id']}", flush=True)
            with (args.output / (job["id"] + ".worker.log")).open("w") as log:
                try:
                    result = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                            timeout=args.timeout)
                    status_path = Path(job["output"]).with_suffix(".status.json")
                    if result.returncode != 0:
                        write_json(status_path, {"job": job, "status": "failed",
                                                "reason": f"Worker exit code {result.returncode}; see worker log"})
                except subprocess.TimeoutExpired:
                    write_json(Path(job["output"]).with_suffix(".status.json"),
                               {"job": job, "status": "timeout", "reason": f"Worker timeout {args.timeout}s"})

    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        list(pool.map(execute_queue, enumerate(devices)))


if __name__ == "__main__":
    main()
