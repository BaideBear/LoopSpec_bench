"""Run one BF16 PackLoop model/context band on a single A800."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from bench.common import MODELS, ROOT, digest, git_revision, project_path, read_json, write_json
from bench.recurrent.matrix import CONFIG, OURO_DEPTH, sha256_file
from bench.recurrent.packloop_controls import PAPER_WAVEFRONT_TAIL
from bench.recurrent.sglang_compact_kv import layer_kv_bytes
from scripts.freeze_packloop_gsm8k import CONCURRENCIES, CONTEXTS, MODEL_KEYS, OUTPUT_TOKENS, SET_SIZE
from scripts.run_packloop_gsm8k_hf import load_workload
from scripts.run_shared_a800_cell import (
    CALIBRATE, WIDTH, lease_directory, lease_idle_gpu, query_gpu, query_gpu_capacity, run_steps,
    verify_upstream,
)


def plan_band(assets, cohort, cohort_sha, model, context, max_batch, gpu_bytes, directory, *, paper_baselines=False,
              memory_fraction=None, wavefront_tail=0):
    if memory_fraction is not None and (type(memory_fraction) not in (float, int) or not 0 < memory_fraction < 1):
        raise ValueError("SGLang memory fraction must be in (0, 1)")
    if type(wavefront_tail) is not int or wavefront_tail not in ((0, PAPER_WAVEFRONT_TAIL) if paper_baselines else (0,)):
        raise ValueError("Invalid WaveFront tail reserve for the requested controls")
    memory = ["--sglang-memory-fraction", str(memory_fraction)] if memory_fraction is not None else []
    model_root = assets / "models"
    model_path = model_root / MODELS[model]
    shape = read_json(model_path / "config.json")
    layers, heads, dim = (shape[k] for k in ("num_hidden_layers", "num_key_value_heads", "head_dim"))
    if any(type(n) is not int or n < 1 for n in (layers, heads, dim)):
        raise ValueError("Invalid checkpoint KV geometry")
    rows = []
    for batch in CONCURRENCIES:
        if batch > max_batch:
            break
        sets = list(range(2 * batch // SET_SIZE + 1))
        runtime_slots = OURO_DEPTH * batch * (context + OUTPUT_TOKENS + wavefront_tail)
        calibration_slots = OURO_DEPTH * batch * (context + OUTPUT_TOKENS - 1 + 8)

        def budget(slots):
            return layer_kv_bytes((slots,) * layers, heads=heads, key_dim=dim, value_dim=dim, element_bytes=2)

        runtime, calibration = map(budget, (runtime_slots, calibration_slots))
        status = ("kv_capacity_precheck" if max(runtime, calibration) >= gpu_bytes else "planned")
        rows.append(dict(batch=batch, sample_sets=sets, requests=len(sets) * SET_SIZE,
                         runtime_kv_bytes=runtime, calibration_kv_bytes=calibration, status=status))
    eligible = [row for row in rows if row["status"] == "planned"]
    calibration = str(directory / "tuning" / "calibration.json")
    width = str(directory / "tuning" / "width.json")
    config_steps = []
    if eligible:
        batches = [row["batch"] for row in eligible]
        config_steps = [
            ["calibration", CALIBRATE, ["--model", model, "--model-root", str(model_root),
                                        "--dtype", "bfloat16", "--deterministic", "--native-packloop-attention",
                                        "--batches", *map(str, batches), "--contexts", str(context),
                                        str(context + OUTPUT_TOKENS // 2), str(context + OUTPUT_TOKENS - 1), *memory]],
            ["width", WIDTH, ["--assets", str(assets), "--model", model, "--calibration", calibration,
                              "--gsm8k-context", str(context), "--max-batch", str(batches[-1]),
                              "--native-packloop-attention", *memory]],
        ]
    for row in eligible:
        sets = [argument for i in row["sample_sets"] for argument in ("--sample-set", str(i))]
        row["steps"] = [
            ["pair", "scripts.run_packloop_gsm8k_pair",
             ["--assets", str(assets), "--cohort", str(cohort), "--cohort-sha256", cohort_sha,
              "--model", model, "--context", str(context), "--concurrency", str(row["batch"]),
              *sets, "--timing-scope", "backlogged", "--single-pass",
              "--calibration", calibration, "--width-sweep", width, *memory,
              *(["--paper-baselines"] if paper_baselines else [])]],
        ]
    plan = dict(model=model, context=context, output_tokens=OUTPUT_TOKENS, device_bytes=gpu_bytes,
                timing_scope="backlogged", tuning_steps=config_steps, cells=rows)
    if paper_baselines:
        plan["paper_baselines"] = True
    if memory_fraction is not None:
        plan["sglang_memory_fraction"] = memory_fraction
    if wavefront_tail:
        plan["wavefront_tail_slots_per_request"] = wavefront_tail
    return plan


def execute(plan, directory, manifest, run):
    eligible = [row for row in plan["cells"] if row["status"] == "planned"]

    def stage(path, steps, inputs):
        path.mkdir()
        return run_steps(path, steps, dict(manifest, steps=steps, inputs=inputs),
                         lambda name, command: run(path, name, command))

    if eligible:
        tuning = directory / "tuning"
        rc = stage(tuning, plan["tuning_steps"], manifest["inputs"])
        tuning_receipt = tuning / "pipeline.json"
        receipt = read_json(tuning_receipt)
        if rc or receipt["status"] != "ok":
            for row in eligible:
                row.update(status="tuning_failed", failure_stage=receipt["stage"],
                           exit_code=rc, failure=receipt.get("failure"),
                           receipt_sha256=sha256_file(tuning_receipt))
        else:
            inputs = dict(manifest["inputs"])
            for row in receipt["completed"]:
                inputs[str(tuning / f"{row['name']}.json")] = row["sha256"]
            for row in eligible:
                path = directory / f"b{row['batch']}"
                if any(sha256_file(Path(p)) != checksum for p, checksum in inputs.items()):
                    raise ValueError("A bound tuning or input file changed")
                rc = stage(path, row["steps"], inputs)
                outcome = read_json(path / "pipeline.json")
                row.update(status=outcome["status"], exit_code=rc, failure=outcome.get("failure"),
                           receipt_sha256=sha256_file(path / "pipeline.json"))
                if outcome["status"] == "failed":
                    row["failure_stage"] = outcome["stage"]
                write_json(directory / "band.json", plan)
    write_json(directory / "band.json", plan)
    return 0 if all(row["status"] == "ok" for row in plan["cells"]) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--cohort-sha256", required=True)
    parser.add_argument("--model", choices=MODEL_KEYS, required=True)
    parser.add_argument("--context", type=int, choices=CONTEXTS, required=True)
    parser.add_argument("--max-batch", type=int, choices=CONCURRENCIES, required=True)
    parser.add_argument("--gpu", type=int, choices=(4, 5, 6, 7), required=True)
    parser.add_argument("--directory", type=project_path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--paper-baselines", action="store_true")
    parser.add_argument("--sglang-memory-fraction", type=float)
    args = parser.parse_args()
    assets, cohort, directory = args.assets.resolve(), args.cohort.resolve(), args.directory
    try:
        uuid, _, _ = query_gpu(args.gpu)
        plan = plan_band(assets, cohort, args.cohort_sha256, args.model, args.context, args.max_batch,
                         query_gpu_capacity(uuid), directory, paper_baselines=args.paper_baselines,
                         memory_fraction=args.sglang_memory_fraction,
                         wavefront_tail=PAPER_WAVEFRONT_TAIL if args.paper_baselines else 0)
        eligible = [row for row in plan["cells"] if row["status"] == "planned"]
        sets = eligible[-1]["sample_sets"] if eligible else (0,)
        frozen = {}
        for index in sets:
            _, requests = load_workload(assets, cohort, args.cohort_sha256, args.model, args.context, index)
            frozen[index] = digest([(r.request_id, r.prompt) for r in requests])
        plan.update(kind="packloop-gsm8k-a800-single-pass-band", schema_version=1, gpu_uuid=uuid,
                    model_inputs_sha256=frozen, cohort_sha256=args.cohort_sha256)
        if args.dry_run:
            print(json.dumps(plan, indent=2))
            return 0
        upstream = verify_upstream(False)
        manifest = dict(gpu_uuid=uuid, git_commit=git_revision(ROOT), upstream=upstream,
                        driver_sha256=sha256_file(Path(__file__)), matrix_sha256=sha256_file(CONFIG),
                        inputs={str(cohort): args.cohort_sha256})
        with lease_directory(directory) as output_fd:
            if any(directory.iterdir()):
                raise ValueError("Use a new directory for this band")
            if not eligible:
                write_json(directory / "band.json", plan)
                return 1
            with lease_idle_gpu(args.gpu) as (admitted, gpu_fd):
                if admitted != uuid or sha256_file(cohort) != args.cohort_sha256:
                    raise ValueError("GPU or cohort changed before admission")
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, HF_HUB_OFFLINE="1",
                           TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
                write_json(directory / "band.json", plan)

                def run(path, name, command):
                    log = path / f"{name}.log"
                    print(f"{uuid} {name}: {log}", flush=True)
                    with log.open("x") as output:
                        return subprocess.run(command, cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT,
                                              pass_fds=(output_fd, gpu_fd)).returncode

                return execute(plan, directory, manifest, run)
    except (KeyError, OSError, TypeError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
