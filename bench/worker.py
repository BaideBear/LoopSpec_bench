import argparse
import dataclasses
import fcntl
import gc
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from urllib.request import Request, urlopen

from .common import MODELS, ROOT, UPSTREAM, digest, git_revision, job_digest, project_path, read_json, unsupported_reason, write_json


class WfdRuntime:
    def __init__(self, job, model_path):
        import torch
        sys.path.insert(0, str(UPSTREAM["wfd"]))
        from src.recursive_models.ouro_wrapper import OuroWrapper
        from src.decoding import fa4_attention
        from src.decoding.ouro_blocks import OuroBlocks
        from src.decoding.ouro_blocks_batch import OuroBlocksBatch

        self.job = job
        self.total_depth = job.get("total_depth", 4)
        fa4_attention.set_backend(job.get("wfd_attention", "sdpa"))
        if job["model"] == "huginn-3.5b":
            from src.recursive_models.huginn_wrapper import HuginnWrapper
            from .huginn_wfd import ControlledHuginnBlocks, HuginnBlocksCudaGraph
            if job["batch_size"] != 1:
                raise NotImplementedError("Huginn WFD graph benchmark currently supports batch=1")
            wrapper = HuginnWrapper.from_pretrained(str(model_path), dtype=getattr(torch, job["dtype"]), device="cuda")
            self.model, self.tokenizer = wrapper.model, wrapper.tokenizer
            engine = job.get("wfd_engine", "cuda_graph")
            cls = ControlledHuginnBlocks if engine == "eager" else HuginnBlocksCudaGraph
            kwargs = {} if engine == "eager" else {"replay_enabled": engine == "cuda_graph"}
            self.blocks = cls(self.model, T_total=self.total_depth, max_seq_len=job["max_context_tokens"],
                              seed=job["seed"], **kwargs)
            return
        wrapper = OuroWrapper.from_pretrained(str(model_path), dtype=torch.float16, device="cuda")
        self.model = wrapper.model
        self.tokenizer = wrapper.tokenizer
        capacity = job["max_context_tokens"]
        engine = job.get("wfd_engine", "eager")
        if engine not in ("eager", "cuda_graph", "graph_adapter_eager"):
            raise ValueError(f"Unknown WFD engine: {engine}")
        if engine in ("cuda_graph", "graph_adapter_eager"):
            if job["batch_size"] != 1:
                raise NotImplementedError("Real WFD CUDA Graph prototype currently supports batch=1")
            from .wfd_cuda_graph import OuroBlocksCudaGraph
            self.blocks = OuroBlocksCudaGraph(self.model, T_total=4, max_seq_len=capacity,
                                               replay_enabled=engine == "cuda_graph")
            return
        if job["batch_size"] == 1:
            self.blocks = OuroBlocks(self.model, T_total=4, max_seq_len=capacity)
        else:
            self.blocks = OuroBlocksBatch(self.model, T_total=4, batch_size=job["batch_size"], max_seq_len=capacity)

    def generate(self, ids, baseline=False, budget=None):
        import torch
        from src.decoding.policy import SsdPolicy
        from src.decoding.scheduler import generate_wavefront_dynamic
        from src.decoding.scheduler_batch import ar_generate_batch, generate_wavefront_batch

        job = self.job
        latency_start = time.perf_counter()
        budget = budget or job["max_new_tokens"]
        if job.get("wfd_engine", "eager") == "eager":
            self.blocks.max_seq_len = min(job["max_context_tokens"], len(ids) + budget + 8)
        policy = SsdPolicy(T_total=self.total_depth, T_draft=job["draft_depth"],
                           mode="greedy" if job["mode"] == "greedy" else "temperature",
                           temperature=job["temperature"], sample_seed=job["seed"])
        first_token = None
        if job.get("measure_latency") and job["batch_size"] == 1:
            from .latency import FirstTokenSampler
            first_token = FirstTokenSampler(policy.make_sampler(), latency_start)
            policy.make_sampler = lambda: first_token
        inputs = torch.tensor(ids, device="cuda", dtype=torch.long)
        if job["batch_size"] == 1:
            setup_before = getattr(self.blocks, "graph_setup_seconds", 0.0)
            if baseline:
                tokens, native_time = self.blocks.ar_generate(inputs, budget, eos_token_id=None,
                                                               sampler=policy.make_sampler())
            else:
                tokens, trace = generate_wavefront_dynamic(self.blocks, inputs, max_new_tokens=budget,
                                                           policy=policy, eos_token_id=None)
                native_time = trace.walltime_s
            statistics = (self.blocks.graph_statistics() if hasattr(self.blocks, "graph_statistics")
                          else {"wfd_engine": "eager", "cuda_graph": False})
            statistics["graph_setup_seconds_this_request"] = getattr(self.blocks, "graph_setup_seconds", 0.0) - setup_before
            if not baseline:
                statistics.update(n_drafts_proposed=trace.n_drafts_proposed,
                                  n_drafts_accepted=trace.n_drafts_accepted,
                                  n_drafts_rejected=trace.n_drafts_rejected,
                                  n_rollback_events=trace.n_rollback_events,
                                  n_r_calls=trace.n_r_calls)
            if first_token is not None:
                from .latency import latency_fields
                torch.cuda.synchronize()
                statistics.update(latency_fields(time.perf_counter() - latency_start,
                    first_token.ttft_seconds, len(tokens), "engine_first_token"))
            return {"token_ids": [tokens], "native_total_seconds": native_time,
                    "decode_seconds": None, "timing_note": "Single-sequence native timer includes prefill.",
                    **statistics}
        inputs = inputs.unsqueeze(0).repeat(job["batch_size"], 1)
        if baseline:
            trace = ar_generate_batch(self.blocks, inputs, budget)
        else:
            trace = generate_wavefront_batch(self.blocks, inputs, budget, policy, emus=None)
        return {"token_ids": [entry.tokens for entry in trace.per_seq],
                "native_total_seconds": trace.walltime_s, "prefill_seconds": trace.prefill_s,
                "decode_seconds": trace.walltime_decode_s,
                "decode_tokens": sum(max(len(entry.tokens) - 1, 0) for entry in trace.per_seq),
                "emulated_acceptance": False}


class LoopCacheRuntime:
    def __init__(self, job, model_path):
        import torch
        from loopcache.batching.model import BatchModel
        self.job = job
        self.model = BatchModel(job["model"], str(model_path), devices=["cuda:0"],
                                batch_size=job["batch_size"], dtype=getattr(torch, job.get("dtype", "float16")),
                                attention=job.get("loopcache_attention", "flash"),
                                total_depth=job.get("total_depth", 4))
        self.tokenizer = self.model.tokenizer
        if job["model"] == "huginn-3.5b":
            from types import MethodType
            from loopcache.cache import StaticKV
            from .huginn_state import state_bank
            config = self.model.config
            bank = state_bank(job["max_context_tokens"], config.n_embd, config.init_values["std"],
                              self.model.model.emb_scale, job["seed"], self.model.device, self.model.dtype)

            def prepare_request(model, capacity, seed, allow_context_extension=False):
                if seed != job["seed"] or capacity > job["max_context_tokens"]:
                    raise ValueError("Huginn state bank seed or capacity differs")
                model.prepare_context(capacity, allow_context_extension)
                model.state_bank = bank[:, :capacity]
                return StaticKV(capacity)

            self.model.prepare_request = MethodType(prepare_request, self.model)

    def generate(self, ids, baseline=False, budget=None):
        from loopcache.batching import generate_batch
        if baseline:
            raise NotImplementedError("No native paired AR in public LoopCache batch API")
        if self.job.get("measure_latency"):
            from unittest.mock import patch
            import loopcache.batching as batching
            from .latency import latency_fields
            import torch
            torch.cuda.synchronize()
            started = time.perf_counter()
            first = []
            original_capture = batching.capture
            def capture(model, decoder):
                # generate_batch has already evaluated decoder.finished.all(),
                # synchronizing first-token selection before invoking capture.
                first.append(time.perf_counter() - started)
                return original_capture(model, decoder)
            with patch.object(batching, "capture", capture):
                result = generate_batch(self.model, [ids[:] for _ in range(self.job["batch_size"])],
                    budget or self.job["max_new_tokens"], method=self.job["loopcache_method"],
                    options={"draft_depth": self.job["draft_depth"]}, eos_ids=(), seed=self.job["seed"])
            torch.cuda.synchronize()
            result.update(latency_fields(time.perf_counter() - started, first[0] if first else None,
                len(result["token_ids"][0]), "engine_first_token"))
        else:
            result = generate_batch(self.model, [ids[:] for _ in range(self.job["batch_size"])],
                                budget or self.job["max_new_tokens"], method=self.job["loopcache_method"],
                                options={"draft_depth": self.job["draft_depth"]}, eos_ids=(), seed=self.job["seed"])
        result["native_method"] = result.pop("method")
        return result


class ReferenceRuntime:
    def __init__(self, job, model_path):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.job = job
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if job["model"] == "huginn-3.5b":
            sys.path.insert(0, str(UPSTREAM["wfd"]))
            from src.recursive_models.huginn_wrapper import HuginnWrapper
            # The WFD package path is required only for its model loading compatibility hook.
            HuginnWrapper._patch_tied_weights_keys(str(model_path))
        self.model = AutoModelForCausalLM.from_pretrained(model_path, trust_remote_code=True,
                                                        torch_dtype=getattr(torch, job.get("dtype", "float16")), attn_implementation="eager").cuda().eval()
        if job["model"] == "huginn-3.5b":
            from .huginn_state import state_bank
            config = self.model.config
            self.initial_bank = state_bank(job["max_context_tokens"], config.n_embd,
                config.init_values["std"], self.model.emb_scale, job["seed"], "cuda", self.model.dtype)
        else:
            self.model.model.total_ut_steps = 4

    def generate(self, ids, baseline=False, budget=None, *, on_logits=None, choose_token=None, eos_ids=()):
        import torch
        from transformers import DynamicCache
        inputs = torch.tensor([ids], device="cuda")
        tokens = []

        def next_token(logits):
            if on_logits is not None:
                on_logits(logits)
            token = logits.argmax(-1) if choose_token is None else choose_token(logits, len(tokens))
            tokens.append(int(token))
            return token.reshape(1, 1)

        if self.job["model"] == "huginn-3.5b":
            import sys
            module = sys.modules[type(self.model).__module__]
            cache = module.HuginnDynamicCache()
            position = 0
            for _ in range(budget or self.job["max_new_tokens"]):
                length = inputs.shape[1]
                result = self.model(input_ids=inputs, past_key_values=cache, use_cache=True,
                    num_steps=self.job["total_depth"],
                    cache_position=torch.arange(position, position + length, device="cuda"),
                    input_states=self.initial_bank[:, position:position + length].clone())
                inputs = next_token(result.logits[:, -1])
                if tokens[-1] in eos_ids:
                    break
                position += length
                cache = result.past_key_values
            return {"token_ids": [tokens], "decode_seconds": None, "reference_only": True,
                    "initial_state": "position_bank_fp32_truncated_then_cast"}
        cache = DynamicCache()
        for _ in range(budget or self.job["max_new_tokens"]):
            result = self.model(input_ids=inputs, past_key_values=cache, use_cache=True,
                                exit_at_step=3, logits_to_keep=1)
            inputs = next_token(result.logits[:, -1])
            if tokens[-1] in eos_ids:
                break
            cache = result.past_key_values
        return {"token_ids": [tokens], "decode_seconds": None, "reference_only": True}


class ServerRuntime:
    def __init__(self, job, model_path, baseline=False):
        from transformers import AutoTokenizer
        self.job = job
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.process = None
        method = job["method"]
        env = os.environ.copy()
        env.update(MAX_JOBS="4")
        import torch
        if torch.cuda.get_device_capability()[0] < 8:
            env["FLASHINFER_USE_CUDA_NORM"] = "1"
        toolkit = Path(sys.prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages/nvidia/cu13"
        if (toolkit / "bin/nvcc").exists():
            env["CUDA_HOME"] = str(toolkit)
            env["PATH"] = str(toolkit / "bin") + os.pathsep + env["PATH"]
        if method == "loopspec":
            backend = UPSTREAM[method]
            env["PYTHONPATH"] = str(backend)
        else:
            package = UPSTREAM[method] / "src/copyloop"
            backend = package / "_backends" / ("huginn" if job["model"] == "huginn-3.5b" else "ouro14" if job["model"] == "ouro-1.4b" else "ouro26")
            env["PYTHONPATH"] = os.pathsep.join([str(backend), str(package / "_support")])
            env.update(LOOPSPEC_BUCKET_GRAPHS="0" if baseline else "1",
                       LOOPSPEC_CHAIN_FLATTEN="0" if baseline else "1", LOOPSPEC_CHAIN_W_CAP="80",
                       LOOPSPEC_WAVEFRONT="0", CHAIN_TRACE="0")
        if job["model"] == "huginn-3.5b":
            backend = project_path(ROOT / "local/huginn_backends" / method)
            if not (backend / "benchmark_backend_manifest.json").is_file():
                raise FileNotFoundError("Prepare the Huginn comparison backends first")
            env["PYTHONPATH"] = os.pathsep.join([str(backend), str(ROOT), env["PYTHONPATH"]])
            env.update(BENCH_HUGINN_CAPACITY=str(job["max_context_tokens"]), BENCH_HUGINN_SEED=str(job["seed"]))
        if job.get("diagnostic_counters"):
            label = "loopspec" if method == "loopspec" else "copyloop_" + ("ouro14" if job["model"] == "ouro-1.4b" else "ouro26")
            backend = project_path(job.get("counter_backend_root", ROOT / "local/speculation_audit_backends" / label))
            if not (backend / "audit_manifest.json").is_file():
                raise FileNotFoundError("Run scripts/prepare_speculation_audit.py before diagnostic counter runs")
            env["PYTHONPATH"] = str(backend) + os.pathsep + env["PYTHONPATH"]
        self.port = int(job.get("port", 31000))
        command = [sys.executable, "-m", "sglang_recurrent.server", "--model", str(model_path),
                   "--host", "127.0.0.1", "--port", str(self.port), "--dtype", job.get("dtype", "float16"),
                   "--attention-backend", "triton", "--max-running-requests", "1",
                   "--context-length", str(job["max_context_tokens"]),
                   "--max-total-tokens", str(job.get("server_max_total_tokens", 2048)),
                   "--mem-fraction-static", str(job.get("server_mem_fraction", 0.65)), "--cuda-graph-max-bs", "1",
                   "--disable-radix-cache", "--disable-overlap-schedule", "--chunked-prefill-size", "-1",
                   "--random-seed", str(job["seed"])]
        if not baseline:
            command += ["--loopspec", "--first", str(job["draft_depth"])]
            if method == "loopspec" and job.get("second_draft_depth") is not None:
                command += ["--second", str(job["second_draft_depth"])]
            if method == "copyloop":
                command += ["--chain-k", "6", "--chain-truncate", "shallow", "--chain-flatten"]
        log_path = Path(job["server_log"] + (".ar" if baseline else ".spec"))
        if log_path.exists():
            log_path.rename(log_path.with_name(log_path.name + f".previous-{time.time_ns()}"))
        self.log = log_path.open("w")
        self.process = subprocess.Popen(command, cwd=backend, env=env, stdout=self.log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 900
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                self.close()
                raise RuntimeError(f"Native server exited {self.process.returncode}; see server log")
            try:
                with urlopen(f"http://127.0.0.1:{self.port}/health", timeout=3) as response:
                    if response.status == 200:
                        return
            except OSError:
                time.sleep(1)
        self.close()
        raise TimeoutError("Native server did not become healthy in 900 seconds")

    def generate(self, ids, baseline=False, budget=None):
        params = {"max_new_tokens": budget or self.job["max_new_tokens"], "ignore_eos": True,
                  "temperature": 0 if self.job["mode"] == "greedy" else self.job["temperature"],
                  "top_p": 1.0, "top_k": -1, "sampling_seed": self.job["seed"]}
        log_path = Path(self.log.name)
        offset = log_path.stat().st_size
        started = time.perf_counter()
        request = Request(f"http://127.0.0.1:{self.port}/generate",
                          data=json.dumps({"input_ids": ids, "sampling_params": params,
                                           "stream": bool(self.job.get("measure_latency"))}).encode(),
                          headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=1800) as response:
            if self.job.get("measure_latency"):
                from .latency import receive_stream
                result = receive_stream(response, started, budget or self.job["max_new_tokens"])
            else:
                result = json.load(response)
        request_seconds = (result["request_seconds"] if self.job.get("measure_latency")
                           else time.perf_counter() - started)
        if "output_ids" not in result:
            raise ValueError("Native server did not return output_ids; cannot verify token correctness")
        metrics = []
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            with log_path.open("rb") as stream:
                stream.seek(offset)
                lines = stream.read().decode(errors="replace").splitlines()
            metrics = []
            for line in lines:
                if "generation_metrics " in line:
                    try:
                        metrics.append(json.loads(line.split("generation_metrics ", 1)[1]))
                    except json.JSONDecodeError:
                        pass
            if metrics:
                break
            time.sleep(0.01)
        native = metrics[0] if len(metrics) == 1 else {}
        if native and native["decode_tokens"] != len(result["output_ids"]) - 1:
            raise ValueError("Native decode token count differs from output")
        latency = ({key: result[key] for key in ("ttft_seconds", "tpot_seconds", "latency_scope", "latency_definition", "stream_events")}
                   if self.job.get("measure_latency") else {})
        return {"token_ids": [result["output_ids"]], "decode_seconds": native.get("decode_seconds"),
                "decode_tokens": native.get("decode_tokens"), "native_decode_metrics": native,
                "request_seconds": request_seconds, "timing_scope": "client_request",
                "native_meta": result.get("meta_info", {}), **latency}

    def close(self):
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.log.close()


def resume_records(output, job, model_manifest_sha256=None):
    if not output.exists():
        return {}
    completed = {}
    lines = output.read_text().splitlines()
    valid_lines = []
    for index, line in enumerate(lines):
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            if index != len(lines) - 1:
                raise
            break
        for field in ("job_id", "model", "draft_depth", "batch_size", "mode"):
            expected = job["id"] if field == "job_id" else job[field]
            if record[field] != expected:
                raise ValueError(f"Existing output differs in {field}")
        if model_manifest_sha256 is not None and record.get("model_manifest_sha256") != model_manifest_sha256:
            raise ValueError("Existing output uses a different or unverified model manifest")
        if len(record["token_ids"]) != job["batch_size"] or any(
            len(tokens) != job["max_new_tokens"] for tokens in record["token_ids"]
        ):
            raise ValueError("Existing output differs in token budget")
        key = record["baseline"], record["repeat"], record["sample_id"]
        if key in completed:
            raise ValueError("Duplicate request in existing output")
        if digest(record["input_ids"]) != record["input_sha256"]:
            raise ValueError("Existing input token hash is invalid")
        completed[key] = record["input_sha256"]
        valid_lines.append(line)
    temporary = output.with_suffix(".resume.tmp")
    temporary.write_text("".join(line + "\n" for line in valid_lines))
    temporary.replace(output)
    return completed


def run_job(job):
    output = project_path(job["output"])
    job["server_log"] = str(project_path(job["server_log"]))
    output.parent.mkdir(parents=True, exist_ok=True)
    metadata = {"job": job, "schema_version": 1, "status": "running", "pid": os.getpid(),
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "worker_log": str(project_path(os.environ.get("BENCH_WORKER_LOG", str(output.with_suffix(".worker.log")))))}
    write_json(output.with_suffix(".status.json"), metadata)
    runtime = None
    try:
        reason = unsupported_reason(job["method"], job["batch_size"], job["mode"], job["draft_depth"])
        if reason:
            metadata.update(status="unsupported", reason=reason)
            return
        import torch
        metadata["runtime"] = {package: importlib.metadata.version(package)
                                for package in ("torch", "transformers", "triton")}
        metadata.update(upstream_commit=git_revision(UPSTREAM[job["method"]]) if job["method"] in UPSTREAM else None,
                        gpu=torch.cuda.get_device_name(), capability=torch.cuda.get_device_capability(),
                        baseline_available=job["method"] not in ("loopcache", "reference"), dtype=job.get("dtype", "float16"))
        directory = job.get("model_directories", {}).get(job["model"], MODELS[job["model"]])
        model_path = Path(job["model_root"]) / directory
        frozen_reference = job.get("reference_protocol") is not None
        if frozen_reference:
            from .recurrent.matrix import EXPANDED_REFERENCE_PROTOCOL, sha256_file, verify_reference_job

            if (job["reference_protocol"] != EXPANDED_REFERENCE_PROTOCOL or not job.get("canonical_input_ids")
                    or job.get("model_directories") or not job.get("expected_model_manifest_sha256")
                    or verify_reference_job(output, job["model"], job["dtype"], job["max_new_tokens"]) != job
                    or sha256_file(Path(job["samples"])) != job["expected_samples_sha256"]):
                raise ValueError("Expanded reference job does not match the frozen inputs")
            model_path = model_path.resolve()  # Read-only external checkpoint, verified below.
        else:
            model_path = project_path(model_path)
        metadata["model_identity"] = read_json(model_path / "benchmark_manifest.json")
        if frozen_reference and metadata["model_identity"]["manifest_sha256"] != job["expected_model_manifest_sha256"]:
            raise ValueError("Expanded reference model manifest differs")
        if job["model"] == "huginn-3.5b":
            import hashlib
            metadata["comparison_adapters"] = {
                str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in (ROOT / "bench").glob("*.py")}
            metadata["initial_state"] = job["initial_state"]
            if job["method"] in ("loopspec", "copyloop"):
                metadata["backend_manifest"] = read_json(ROOT / "local/huginn_backends" /
                    job["method"] / "benchmark_backend_manifest.json")
        if not metadata["model_identity"].get("weights_verified"):
            raise ValueError("Model weights must pass SHA-256 verification before inference")
        samples = read_json(job["samples"])["records"]
        samples = [sample for sample in samples if sample["dataset"] in job["datasets"]]
        def input_ids(sample):
            if job.get("canonical_input_ids"):
                values = sample["input_ids_by_model"][job["model"]]
                if digest(values) != sample["input_sha256_by_model"][job["model"]]:
                    raise ValueError("Canonical sample token hash differs")
                return values[:]
            return runtime.tokenizer.encode(sample["prompt"], add_special_tokens=True)
        factory = {"wfd": WfdRuntime, "loopcache": LoopCacheRuntime, "reference": ReferenceRuntime,
                   "loopspec": ServerRuntime, "copyloop": ServerRuntime}[job["method"]]
        baselines = [True, False] if job["method"] not in ("loopcache", "reference") else [False]
        if not job.get("measure_ar", True):
            baselines = [False]
        completed = resume_records(output, job, metadata["model_identity"]["manifest_sha256"])
        expected_keys = {(baseline, repeat, sample["id"]) for baseline in baselines
                         for repeat in range(job["repeats"]) for sample in samples}
        if not completed.keys() <= expected_keys:
            raise ValueError("Existing records do not belong to the configured sample/repeat set")
        metadata["resumed_requests"] = len(completed)
        with output.open("a") as stream:
            for baseline in baselines:
                if all((baseline, repeat, sample["id"]) in completed
                       for repeat in range(job["repeats"]) for sample in samples):
                    continue
                if runtime is None or job["method"] in ("loopspec", "copyloop"):
                    runtime = factory(job, model_path, baseline=baseline) if factory is ServerRuntime else factory(job, model_path)
                warmup_samples = samples if job["model"] == "huginn-3.5b" and job["method"] == "wfd" else samples[:1]
                for warmup in range(job["warmup"]):
                    for sample in warmup_samples:
                        ids = input_ids(sample)
                        with torch.inference_mode():
                            runtime.generate(ids, baseline=baseline)
                for repeat in range(job["repeats"]):
                    for sample in samples:
                        ids = input_ids(sample)
                        key = baseline, repeat, sample["id"]
                        if key in completed:
                            if completed[key] != digest(ids):
                                raise ValueError("Resumed request uses different input tokens")
                            continue
                        if len(ids) + job["max_new_tokens"] > job["max_context_tokens"]:
                            raise ValueError("Input exceeds declared context budget; no silent truncation")
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                        start = time.perf_counter()
                        with torch.inference_mode():
                            generated = runtime.generate(ids, baseline=baseline)
                        if job.get("require_zero_capture") and generated.get("graph_setup_seconds_this_request", 0) != 0:
                            raise ValueError("Measured WFD request captured a new graph; extend warmup before publishing")
                        torch.cuda.synchronize()
                        elapsed = time.perf_counter() - start
                        tokens = generated["token_ids"]
                        if len(tokens) != job["batch_size"] or any(len(row) != job["max_new_tokens"] for row in tokens):
                            raise ValueError("Actual batch/output budget differs from requested fixed-token workload")
                        record = {"schema_version": 1, "job_id": job["id"], "method": job["method"],
                                  "model": job["model"], "draft_depth": job["draft_depth"],
                                  "batch_size": job["batch_size"], "mode": job["mode"],
                                  "sample_id": sample["id"], "dataset": sample["dataset"], "repeat": repeat,
                                  "model_manifest_sha256": metadata["model_identity"]["manifest_sha256"],
                                  "baseline": baseline, "input_sha256": digest(ids), "input_tokens": len(ids),
                                  "input_ids": ids, "output_tokens": sum(map(len, tokens)),
                                  "request_seconds": elapsed,
                                  "timing_scope": generated.get("timing_scope", "engine_request"),
                                  "peak_allocated_bytes": None if factory is ServerRuntime else torch.cuda.max_memory_allocated(),
                                  "peak_reserved_bytes": None if factory is ServerRuntime else torch.cuda.max_memory_reserved(), **generated}
                        stream.write(json.dumps(record, allow_nan=False) + "\n")
                        stream.flush()
                        print(f'{job["id"]} {"ar" if baseline else "spec"} {sample["id"]} r{repeat} {elapsed:.3f}s', flush=True)
                        gc.collect()
                if factory is ServerRuntime:
                    runtime.close()
                    runtime = None
        metadata["status"] = "ok"
    except Exception as error:
        metadata.update(status="oom" if "out of memory" in str(error).lower() else "failed",
                        error_type=type(error).__name__, reason=str(error), traceback=traceback.format_exc())
        traceback.print_exc()
    finally:
        if runtime is not None and hasattr(runtime, "close"):
            runtime.close()
        write_json(output.with_suffix(".status.json"), metadata)


def execute_once(job):
    output = project_path(job["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_suffix(".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"Already owned by another worker: {job['id']}", flush=True)
            return False
        status_path = output.with_suffix(".status.json")
        if status_path.exists():
            status = read_json(status_path)
            if job_digest(status["job"]) != job_digest(job):
                raise ValueError("Existing worker result uses a different configuration")
            if status["status"] in ("ok", "unsupported"):
                print(f"Existing {status['status']} result; skipping duplicate: {job['id']}", flush=True)
                return False
            if status["status"] == "running":
                pid = status.get("pid")
                if pid is None:
                    print(f"Running legacy worker has no PID; skipping duplicate: {job['id']}", flush=True)
                    return False
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    pass  # The previous process died; its completed requests can be resumed.
                except PermissionError:
                    return False
                else:
                    print(f"Existing running process {pid}; skipping duplicate: {job['id']}", flush=True)
                    return False
        run_job(job)
        return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", type=Path, required=True)
    args = parser.parse_args()
    execute_once(read_json(args.job))


if __name__ == "__main__":
    main()
