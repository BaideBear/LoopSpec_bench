"""One native B1 compatibility qualification against an existing same-GPU SGLang AR."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

from bench.common import ROOT, digest, git_revision, read_json, write_json
from bench.recurrent.mfh_native import (
    computed_q1_prerequisite, generation_options, huginn_profile, import_native,
    pre_request_profile_probe, profile_record, raven_joint_graph_prerequisite,
    raven_profile_runner_settings, source_identity)
from scripts.probe_huginn_operator_modes import archive_mode, execution_environment, gpu_apps, selected_inputs
from scripts.report_h800_fixed_main import contents, sealed
from scripts.run_mfh_native_qualifier import load_native_runner
from scripts.run_shared_a800_cell import lease_directory, lease_idle_gpu
from scripts.plan_forest_mixed64 import ORIGINAL_FROZEN_SHA


def control(records, case, slot=0):
    path = ROOT / "docs/research/global_speculation_forest/experiments/20261205-huginn-h800-fixed64/group-archives"
    receipt = read_json(path / f"independent-b1-slot-{slot:02d}.json")
    files = contents(path / receipt["archive"], receipt)
    prefix = "repo/results/h80064/independent-b1"
    binding = sealed("binding.json", files[f"{prefix}/binding.json"])
    arm = sealed("arm.json.gz", files[f"{prefix}/slot-{slot:02d}/ar.json.gz"])
    from bench.recurrent.forest_evaluation import validate_arm
    validate_arm(arm, case, records, 128, slot, False)
    if arm["key"]["binding_sha256"] != digest(binding):
        raise ValueError("Archived AR arm differs from its sealed binding")
    if (receipt["identity"]["frozen_plan_sha256"] != ORIGINAL_FROZEN_SHA
            or binding["seed"] != 20261125 or binding["context"] != 2048
            or binding["cell"]["model"] != "huginn-3.5b" or binding["cell"]["batch"] != 1):
        raise ValueError("Native control differs from frozen target")
    return dict(gpu_uuid=binding["gpu_uuid"], archive_sha256=receipt["sha256"],
        binding_sha256=digest(binding), source=receipt["identity"]["execution_source"],
        model_manifest_sha256=binding["cell"]["model_manifest_sha256"],
        output_ids=arm["sequences"][0], timing=arm["timing"])


def worker(args):
    plan, cell, records, slots, option = selected_inputs(args.root, 1)
    reference = control(records, slots[0])
    source = source_identity(args.upstream)
    import_native("loopahead._automaton", args.upstream)
    profile = huginn_profile(paper=True, root=args.upstream)
    if any(k.startswith("LOOPAHEAD_") for k in os.environ):
        raise ValueError("Native worker requires a clean LOOPAHEAD environment")
    profile.apply_environment()
    repair = computed_q1_prerequisite(profile, os.environ, repair=True)
    graph_repair = raven_joint_graph_prerequisite(os.environ, repair=True)
    runner_settings = raven_profile_runner_settings(profile, os.environ)
    os.environ["LOOPAHEAD_RAVEN_POSITION_SEED"] = "20261125"
    manifest = read_json(option("--assets")/"models/Huginn-3.5B/benchmark_manifest.json")
    if (not manifest["weights_verified"]
            or manifest["manifest_sha256"] != reference["model_manifest_sha256"]
            or cell["model_manifest_sha256"] != reference["model_manifest_sha256"]):
        raise ValueError("Native checkpoint differs from the archived control")
    out = args.output / "native"
    with lease_directory(out.with_name("native.lease")), lease_idle_gpu(
            args.gpu, wait_seconds=60) as (uuid, _):
        if uuid != reference["gpu_uuid"]:
            raise ValueError("Native qualification must use the archived AR's physical GPU")
        os.environ["CUDA_VISIBLE_DEVICES"] = uuid
        out.mkdir()
        write_json(out/"setup.json", dict(source=git_revision(ROOT), gpu_uuid=uuid,
            cell=cell, original_frozen_sha256=ORIGINAL_FROZEN_SHA, native_source=source,
            native_profile=profile_record(profile, paper=True), compatibility_repair=repair,
            declared_runner_overrides=runner_settings,
            graph_prerequisite_repair=graph_repair,
            selected_samples=list(slots[0]), input_tokens=list(records[slots[0][0]][0]),
            common_ar=reference, warmup=4, tokens=128, formal64=False,
            shared_batch_port=False, external_native_qualification=True,
            execution_environment=execution_environment(args.root)))
        stage = "native_model_and_graph_load"
        write_json(out/"progress.json", dict(stage=stage, pid=os.getpid()))
        try:
            import torch
            if str(torch.cuda.get_device_properties(0).uuid) != uuid.removeprefix("GPU-"):
                raise ValueError("Native CUDA device differs from archived SGLang control")
            init = []
            runner_args = SimpleNamespace(assets=option("--assets"), upstream=args.upstream,
                                          declared_runner_overrides=runner_settings)
            runner = load_native_runner(runner_args, profile, init)
            if len(init) != 1 or runner.recurrent_stages != 32:
                raise ValueError("Native model did not bind the common initializer and T32")
            if runner_settings.get("draft_raven_parallel_tree") and not getattr(
                    runner.decode_cuda_graph_runner, "raven_q1_tree_parallel", False):
                raise ValueError("Native profile did not capture its required parallel tree graphs")
            if graph_repair["changes"] and not runner.decode_cuda_graph_runner.tree_decode_attention:
                raise ValueError("Native joint graphs lack the declared per-node attention path")
            from bench.huginn_state import state_bank
            pre = runner.model.pre_executor
            bank = pre.initial_hidden_by_position
            expected = state_bank(2048, bank.shape[1], pre.init_std, pre.embed_scale,
                                  20261125, bank.device, bank.dtype)[0]
            if not torch.equal(bank, expected):
                raise ValueError("Native initialization bank differs from the common target")
            bank_digest = sha256(bank.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
            del expected
            generate = import_native("loopahead.engine.executor", args.upstream).generate_loopahead
            options = generation_options(runner, generate)
            write_json(out/"generation-options.json", options)
            prompt = list(records[slots[0][0]][0])
            stage = "warmup4"
            write_json(out/"progress.json", dict(stage=stage, pid=os.getpid()))
            generate(runner, prompt, 4, sampling=None, generator=None,
                     should_stop=lambda ids: len(ids) >= 4, **options)
            torch.cuda.synchronize()
            before = gpu_apps(uuid)
            torch.cuda.reset_peak_memory_stats()
            stage = "measure_once"
            write_json(out/"progress.json", dict(stage=stage, pid=os.getpid()))
            start = time.perf_counter()
            output, statistics = generate(runner, prompt, 128, sampling=None, generator=None,
                                         should_stop=lambda ids: len(ids) >= 128, **options)
            torch.cuda.synchronize()
            elapsed = time.perf_counter()-start
            output = [int(v) for v in output]
            after = gpu_apps(uuid)
            same = output == reference["output_ids"]
            status = "matched" if same else "unclassified_token_mismatch"
            if len(output) != 128:
                status = "length_mismatch"
            write_json(out/"result.json.gz", dict(status=status, output_ids=output,
                output_sha256=digest(output), matches_common_sglang_ar=same,
                batch_seconds=elapsed, output_tokens_per_second=len(output)/elapsed,
                native_statistics=statistics, initializers=init, bank_matches_common=True,
                bank_sha256=bank_digest, effective_environment={
                    k:v for k,v in os.environ.items() if k.startswith("LOOPAHEAD_")},
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                external_gpu_pids_before=before, external_gpu_pids_after=after,
                timed_executions=1, kernel_drift_not_established=not same,
                exact_author_configuration=False, shared_batch_port=False,
                formal64=False, observed_at=datetime.now(timezone.utc).isoformat()))
            write_json(out/"progress.json", dict(stage="complete", result_status=status))
        except BaseException as error:
            from scripts.a800_failure import memory_failure
            text = f"{type(error).__name__}: {error}"
            write_json(out/"failure.json", dict(stage=stage, error=text,
                original_failure_signal=memory_failure(text), traceback=traceback.format_exc()))
            raise


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--upstream", type=Path, required=True)
    cli.add_argument("--gpu", type=int, required=True)
    cli.add_argument("--worker", action="store_true")
    cli.add_argument("--cpu-preflight", action="store_true")
    args = cli.parse_args()
    args.batch = 1
    if ROOT != args.root.resolve()/"research/repo" or not args.output.resolve().is_relative_to(ROOT/"results"):
        raise ValueError("Keep native H800 evidence in the independent research checkout")
    if args.cpu_preflight:
        profile = huginn_profile(paper=True, root=args.upstream)
        _, _, _, _, option = selected_inputs(args.root, 1)
        config = read_json(option("--assets")/"models/Huginn-3.5B/config.json")
        write_json(args.output/"cpu-preflight.json", pre_request_profile_probe(
            profile, args.upstream, pre_layers=config["n_layers_in_prelude"],
            post_layers=config["n_layers_in_coda"]))
        return
    if args.worker:
        return worker(args)
    if args.output.exists():
        raise ValueError("Preserve previous native attempts")
    args.output.mkdir(parents=True)
    write_json(args.output/"inputs.json", dict(source=git_revision(ROOT), formal64=False,
        original_frozen_sha256=ORIGINAL_FROZEN_SHA,
        output_tokens=128, warmup=4, groups=1, timings_per_successful_arm=1,
        no_new_ar_execution=True, no_cost_calibration=True,
        compatibility_variant=True, shared_batch_port=False))
    write_json(args.output/"archive-per-group/catalog.json", dict(groups=[], errors=[]))
    command = [sys.executable, "-u", "-m", "scripts.probe_mfh_h800_qualification",
        "--root", str(args.root), "--output", str(args.output), "--upstream", str(args.upstream),
        "--gpu", str(args.gpu), "--worker"]
    with (args.output/"native.log").open("xb") as log:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
        cpu = subprocess.Popen(command[:-1] + ["--cpu-preflight"], cwd=ROOT, env=env,
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        write_json(args.output/"status.json", dict(stage="cpu_configuration_preflight",
            pid=cpu.pid, controller_pid=os.getpid(), gpu_holders_started=0))
        rc = cpu.wait()
        if rc == 0:
            p = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=subprocess.STDOUT)
            write_json(args.output/"status.json", dict(stage="actual_work", pid=p.pid,
                controller_pid=os.getpid(), gpu_holders_started=0))
            rc = p.wait()
    preflight = args.output/"cpu-preflight.json"
    if preflight.exists():
        write_json(args.output/"native/cpu-preflight.json", read_json(preflight))
    if rc:
        failure_path = args.output/"native/failure.json"
        if not failure_path.exists():
            from scripts.a800_failure import memory_failure
            lines = (args.output/"native.log").read_text(errors="replace").splitlines()
            signals = [signal for line in lines if (signal := memory_failure(line))]
            write_json(failure_path, dict(stage="input_source_or_gpu_admission",
                returncode=rc, original_failure_signal=signals[-1] if signals else None))
    archive_mode(args, "native", "complete" if rc == 0 else "failed")
    write_json(args.output/"status.json", dict(stage="complete" if rc == 0 else "failed",
        returncode=rc, formal64=False))


if __name__ == "__main__":
    main()
