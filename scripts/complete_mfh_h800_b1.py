"""Complete only the remaining nine original B1 slots, carrying qualified slot-00."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time
import traceback
from types import SimpleNamespace
import urllib.request

from bench.common import ROOT, decode_json_bytes, digest, git_revision, read_json, write_json
from bench.recurrent import paired64
from bench.recurrent.matrix import CONFIG
from bench.recurrent.mfh_native import (
    computed_q1_prerequisite, generation_options, huginn_profile, import_native,
    profile_record, raven_joint_graph_prerequisite, raven_profile_runner_settings, source_identity)
from scripts.archive_forest_groups import archive_bytes, atomic_json, durable_upload
from scripts.a800_failure import memory_failure
from scripts.plan_forest_mixed64 import ORIGINAL_FROZEN_SHA
from scripts.probe_huginn_operator_modes import execution_environment, gpu_apps, selected_inputs
from scripts.probe_mfh_h800_qualification import control
from scripts.report_h800_fixed_main import contents
from scripts.run_mfh_native_qualifier import load_native_runner
from scripts.run_shared_a800_cell import lease_directory, lease_idle_gpu


def archive(args, directory, slot, status):
    identity = dict(run=args.output.name, key="native-b1", slot=slot, batch=1,
                    execution_source=git_revision(ROOT), frozen_plan_sha256=ORIGINAL_FROZEN_SHA)
    files = [(str(p.relative_to(args.output)), p.read_bytes())
             for p in sorted(directory.rglob("*")) if p.is_file()]
    files += [(name, (args.output/name).read_bytes()) for name in ("inputs.json", "setup.json")
              if (args.output/name).exists()]
    raw = archive_bytes(files, identity)
    checksum = sha256(raw).hexdigest()
    name = f"native-b1-{slot}-{checksum[:16]}.tar.gz"
    endpoint = (args.root/"archive-endpoint-independent").read_text().strip().rstrip("/")
    durable_upload(urllib.request.build_opener(urllib.request.ProxyHandler({})),
                   endpoint+"/archives/"+name, raw)
    target = args.output/"archive-per-group"
    (target/name).write_bytes(raw)
    receipt = dict(identity=identity, archive=name, sha256=checksum, bytes=len(raw),
        readback_verified=True, status=status,
        backup_prefix="ssh://gx@n32/home/gx/gs/loopspec-h800-evidence-20261206/archives/")
    if (target/(slot+".json")).exists():
        raise ValueError("Keep the existing per-slot receipt")
    atomic_json(target/(slot+".json"), receipt)
    atomic_json(target/"catalog.json", dict(groups=[read_json(p) for p in target.glob("*.json")
        if p.stem not in ("catalog", "github-publication")], errors=[]))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--upstream", required=True, type=Path)
    cli.add_argument("--gpu", required=True, type=int)
    args = cli.parse_args()
    if (ROOT != args.root.resolve()/"research/repo" or args.output.exists()
            or not args.output.resolve().is_relative_to(ROOT/"results")):
        raise ValueError("Preserve prior runs; use a new H800 research output path")
    _, cell, records, first, option = selected_inputs(args.root, 1)
    config = read_json(CONFIG)
    records, cases = paired64.load_cases(config, option("--assets"), option("--cohort"),
                                        "huginn-3.5b", "independent", 1)
    slots = paired64.frozen_slots((option("--mixed64-plan"), ORIGINAL_FROZEN_SHA), config,
                                  "huginn-3.5b", "independent", 1, records, cases)
    if len(slots) != 10 or list(slots[:1]) != list(first):
        raise ValueError("Complete the original ten-slot B1 quota, not a new sample set")
    carry_dir = ROOT/"docs/research/global_speculation_forest/experiments/20261206-huginn-mfh-native-h800/continuation-v3/group-archives"
    carry_receipt = read_json(carry_dir/"b1-native-slot-00.json")
    carry_files = contents(carry_dir/carry_receipt["archive"], carry_receipt)
    carry = decode_json_bytes("result.json.gz", carry_files["native/result.json.gz"])
    carry_setup = json.loads(carry_files["native/setup.json"])
    carry_options = json.loads(carry_files["native/generation-options.json"])
    references = [control(records, case, i) for i, case in enumerate(slots)]
    if (carry["status"] != "matched" or carry["timed_executions"] != 1
            or carry["output_ids"] != references[0]["output_ids"]):
        raise ValueError("Carry only the completed qualified first slot, without rerunning")
    if any(r["gpu_uuid"] != references[0]["gpu_uuid"] for r in references):
        raise ValueError("All original B1 AR references must use the same physical GPU")
    manifest = read_json(option("--assets")/"models/Huginn-3.5B/benchmark_manifest.json")
    if (not manifest["weights_verified"]
            or manifest["manifest_sha256"] != references[0]["model_manifest_sha256"]
            or any(r["model_manifest_sha256"] != manifest["manifest_sha256"] for r in references)):
        raise ValueError("Continuation checkpoint differs from original controls")
    source = source_identity(args.upstream)
    if source["manifest_sha256"] != carry_setup["native_source"]["manifest_sha256"]:
        raise ValueError("Continuation upstream source differs from carried slot-00")
    import_native("loopahead._automaton", args.upstream)
    profile = huginn_profile(paper=True, root=args.upstream)
    if any(k.startswith("LOOPAHEAD_") for k in os.environ):
        raise ValueError("Use a clean native environment")
    profile.apply_environment()
    repair = computed_q1_prerequisite(profile, os.environ, repair=True)
    graph_repair = raven_joint_graph_prerequisite(os.environ, repair=True)
    settings = raven_profile_runner_settings(profile, os.environ)
    os.environ["LOOPAHEAD_RAVEN_POSITION_SEED"] = "20261125"
    for name, value in (("native_profile", profile_record(profile, paper=True)),
                        ("compatibility_repair", repair), ("graph_prerequisite_repair", graph_repair),
                        ("declared_runner_overrides", settings)):
        if carry_setup[name] != value:
            raise ValueError("Native settings changed from carried slot-00: "+name)
    args.output.mkdir(parents=True)
    (args.output/"archive-per-group").mkdir()
    write_json(args.output/"archive-per-group/catalog.json", dict(groups=[], errors=[]))
    write_json(args.output/"inputs.json", dict(source=git_revision(ROOT), formal64=False,
        external_native_b1_quota_only=True, original_frozen_sha256=ORIGINAL_FROZEN_SHA,
        total_b1_slots=10, carried_slots=[0], newly_timed_slots=list(range(1, 10)),
        timings_per_successful_slot=1, tokens=128, warmup=4, no_new_ar=True,
        samples=slots, input_tokens=[[list(records[k][0]) for k in case] for case in slots],
        carry_receipt=carry_receipt, carried_result=carry,
        execution_environment=execution_environment(args.root)))
    stage, active_slot = "gpu_admission", None
    try:
        with lease_directory(args.output.with_name(args.output.name+".lease")), lease_idle_gpu(
                args.gpu, wait_seconds=60) as (uuid, _):
            if uuid != references[0]["gpu_uuid"]:
                raise ValueError("Keep original B1 control and carried qualification GPU")
            os.environ["CUDA_VISIBLE_DEVICES"] = uuid
            import torch
            if str(torch.cuda.get_device_properties(0).uuid) != uuid.removeprefix("GPU-"):
                raise ValueError("Continuation CUDA device differs from the original control")
            stage = "model_graph_load"
            write_json(args.output/"status.json", dict(stage=stage, pid=os.getpid()))
            init = []
            runner = load_native_runner(SimpleNamespace(assets=option("--assets"),
                upstream=args.upstream, declared_runner_overrides=settings), profile, init)
            from bench.huginn_state import state_bank
            pre = runner.model.pre_executor
            expected = state_bank(2048, 5280, pre.init_std, pre.embed_scale, 20261125,
                                  pre.initial_hidden_by_position.device, torch.bfloat16)[0]
            bank = pre.initial_hidden_by_position
            if not torch.equal(bank, expected) or runner.recurrent_stages != 32 or len(init) != 1:
                raise ValueError("Continuation changed full-depth target initialization")
            bank_sha = sha256(bank.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
            del expected
            if bank_sha != carry["bank_sha256"]:
                raise ValueError("Continuation initialization differs from carried measurement")
            graph = runner.decode_cuda_graph_runner
            if not graph.raven_q1_tree_parallel or not graph.tree_decode_attention:
                raise ValueError("Native required graph family did not load")
            generate = import_native("loopahead.engine.executor", args.upstream).generate_loopahead
            options = generation_options(runner, generate)
            if options != carry_options:
                raise ValueError("Continuation changed native generation settings")
            write_json(args.output/"setup.json", dict(source=git_revision(ROOT), gpu_uuid=uuid,
                native_source=source, native_profile=profile_record(profile, paper=True),
                compatibility_repair=repair, graph_prerequisite_repair=graph_repair,
                declared_runner_overrides=settings, initializers=init, bank_sha256=bank_sha,
                generation_options=options, formal64=False))
            stage = "warmup4"
            generate(runner, list(records[slots[0][0]][0]), 4, sampling=None, generator=None,
                     should_stop=lambda ids:len(ids)>=4, **options)
            torch.cuda.synchronize()
            for index, case in enumerate(slots[1:], 1):
                active_slot = index
                directory = args.output/f"slot-{index:02d}"
                directory.mkdir()
                write_json(directory/"binding.json", dict(slot=index, samples=case,
                    common_ar=references[index], setup_sha256=digest(read_json(args.output/"setup.json"))))
                stage = "measure_once"
                write_json(args.output/"status.json", dict(stage=stage, pid=os.getpid(), slot=index))
                before = gpu_apps(uuid)
                torch.cuda.reset_peak_memory_stats()
                started = time.perf_counter()
                output, statistics = generate(runner, list(records[case[0]][0]), 128,
                    sampling=None, generator=None, should_stop=lambda ids:len(ids)>=128, **options)
                torch.cuda.synchronize()
                elapsed = time.perf_counter()-started
                output = [int(v) for v in output]
                same = output == references[index]["output_ids"]
                if len(output) != 128:
                    raise ValueError("Native output budget changed")
                write_json(directory/"result.json.gz", dict(slot=index,
                    status="matched" if same else "unclassified_token_mismatch",
                    output_ids=output, output_sha256=digest(output), matches_common_ar=same,
                    seconds=elapsed, tokens_per_second=128/elapsed, native_statistics=statistics,
                    external_gpu_pids_before=before, external_gpu_pids_after=gpu_apps(uuid),
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(), timed_executions=1))
                stage = "archive"
                archive(args, directory, f"slot-{index:02d}", "complete")
            active_slot = None
            write_json(args.output/"status.json", dict(stage="complete", new_timings=9,
                carried_timings=1, original_b1_quota=10, formal64=False))
    except BaseException as error:
        failed = args.output/("setup-failure" if active_slot is None else f"slot-{active_slot:02d}")
        text = f"{type(error).__name__}: {error}"
        write_json(failed/"failure.json", dict(stage=stage, error=text,
            original_failure_signal=memory_failure(text), traceback=traceback.format_exc()))
        archive(args, failed, "attempt-setup-failed-00" if active_slot is None else
                f"attempt-slot-{active_slot:02d}-failed-00", "failed")
        write_json(args.output/"status.json", dict(stage="failed", slot=active_slot,
                   new_timings_completed=len(list((args.output/"archive-per-group").glob("slot-*.json")))))
        raise


if __name__ == "__main__":
    main()
