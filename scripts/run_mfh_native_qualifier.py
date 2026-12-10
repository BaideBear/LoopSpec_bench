"""Finite native MFH B1 qualification, after the existing fixed64 panel ends.

No shared-batch claim, HF AR, extra calibration or replacement of main timings.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import time
import traceback

from bench.common import MODELS, ROOT, digest, git_revision, project_path, read_json, write_json
from bench.recurrent import paired64
from bench.recurrent.forest_evaluation import seal, unseal
from bench.recurrent.matrix import CONFIG, sha256_file
from bench.recurrent.mfh_native import (
    UPSTREAM, common_initializer, generation_options, huginn_profile, import_native,
    profile_record, source_identity,
)
from scripts.plan_forest_mixed64 import ORIGINAL_FROZEN_SHA

FROZEN = ROOT / "docs/benchmarks/shared_a800_mixed64_20261202/frozen-plan.json.gz"


def input_binding(args, profile, source):
    if sha256_file(FROZEN) != ORIGINAL_FROZEN_SHA:
        raise ValueError("Use the unchanged original fixed64 schedule")
    config = read_json(CONFIG)
    records, cases = paired64.load_cases(
        config, args.assets, args.cohort, "huginn-3.5b", "independent", 1)
    slots = paired64.frozen_slots((FROZEN, ORIGINAL_FROZEN_SHA), config,
                                  "huginn-3.5b", "independent", 1, records, cases)
    case = slots[0]
    if len(case) != 1:
        raise ValueError("This qualification only supports native B1")
    prompt = records[case[0]][0]
    manifest = read_json(args.assets / "models" / MODELS["huginn-3.5b"] / "benchmark_manifest.json")
    if not manifest["weights_verified"] or len(prompt) + 128 > 2048:
        raise ValueError("Require verified existing Huginn weights and original context budget")
    binding = dict(kind="mfh-native-huginn-b1-qualification", code_commit=git_revision(ROOT),
        model="huginn-3.5b", target_depth=32, workload="independent", batch=1, slot=0,
        case=case, prompt_sha256=digest(prompt), tokens=128, benchmark_warmup_tokens=4,
        context=2048, seed=20261125, frozen_sha256=ORIGINAL_FROZEN_SHA,
        matrix_sha256=sha256_file(CONFIG), model_manifest_sha256=manifest["manifest_sha256"],
        native_source=source, native_settings=profile_record(profile, paper=True),
        native_memory_fraction=profile.mem_fraction_static,
        no_main_timing_repeated=True, shared_batch_port=False,
        changes_from_upstream=dict(initializer="benchmark device FP32 bank scaled before BF16 cast",
            seed=20261125, context_bank_positions=2048, output_budget=128, ignore_eos=True),
        scope="External native behavior qualification; not a fixed64 performance panel")
    return binding, prompt, records, slots


def completed_common_reference(args, binding, records, slots):
    status = read_json(args.formal_root / "status.json")
    if status["stage"] != "complete" or status["completed_groups"] != 64:
        raise ValueError("Finish the main fixed64 panel before native GPU qualification")
    launch = read_json(args.formal_root / "launch.json")
    if launch["gpu_uuid"] != args.gpu_uuid or launch["frozen_plan_sha256"] != ORIGINAL_FROZEN_SHA:
        raise ValueError("The common AR must use the same physical card and frozen input")
    cell = args.formal_root / "repo/results/protected64/independent-b1"
    original = unseal(cell / "binding.json")
    saved = unseal(cell / "slot-00/complete.json.gz")
    if saved["binding_sha256"] != digest(original):
        raise ValueError("Common AR slot binding changed")
    if original["gpu_uuid"] != args.gpu_uuid or original["cell"]["model_manifest_sha256"] != binding["model_manifest_sha256"]:
        raise ValueError("Common AR model/device identity differs")
    row = saved["row"]
    valid = paired64.verify_slot(row, slots[0], records, 128, 0, launch["methods"],
                                 share_prompt_kv=False, require_witnesses=True)
    if not all(valid.values()):
        raise ValueError("The qualification reference group has unresolved output mismatches")
    request, = row["arms"]["ar"]["requests"]
    return dict(output_sha256=request["output_sha256"],
                slot_sha256=sha256_file(cell / "slot-00/complete.json.gz"),
                gpu_uuid=original["gpu_uuid"], request_id=request["request_id"],
                output_tokens=row["arms"]["ar"]["output_tokens"])


def load_native_runner(args, profile, initializer_receipts):
    from sglang.srt.server_args import PortArgs, ServerArgs
    integration = import_native("loopahead.integrations.sglang", args.upstream)
    flashinfer = import_native("loopahead.integrations.flashinfer", args.upstream)
    raven = import_native("loopahead.modeling.raven", args.upstream)
    loader = import_native("loopahead.server.runner", args.upstream)
    flashinfer.install_linear_backend(device=0)
    parser = integration.install_sglang_config_compatibility("RecurrentServingModel")
    integration.register_recurrent_models()
    server_args = ServerArgs(
        model_path=str(args.assets / "models" / MODELS["huginn-3.5b"]),
        trust_remote_code=True, attention_backend="triton", dtype="bfloat16",
        context_length=2048, random_seed=20261125, max_running_requests=1,
        mem_fraction_static=profile.mem_fraction_static, page_size=1,
        disable_overlap_schedule=True, enable_deterministic_inference=True,
        triton_attention_num_kv_splits=1, model_config_parser=parser, log_level="warning")
    settings = dict(recurrent_step_size=profile.step_size,
        recurrent_second_step=profile.second_depth // profile.step_size,
        draft_ngram=profile.ngram, draft_max_breadth=profile.max_breadth,
        draft_q1_tree_nodes=profile.tree_nodes, draft_q1_tree_depth=profile.tree_depth,
        draft_q1_tree_warmup_tokens=profile.warmup_tokens,
        draft_q1_tree_min_mean_accepted=profile.yield_threshold)
    overrides = getattr(args, "declared_runner_overrides", {})
    if set(overrides) - {"draft_raven_parallel_tree"}:
        raise ValueError("Undeclared native runner configuration override")
    settings.update(overrides)
    for name, value in settings.items():
        setattr(server_args, name, value)
    with common_initializer(raven.PreExecutor, context=2048, seed=20261125,
                            receipts=initializer_receipts):
        runner, tokenizer = loader.make_runner(server_args, PortArgs.init_new(server_args), 0, 0)
    integration.use_recurrent_tokenizer_special_tokens(runner.model_config, tokenizer)
    return runner


def run(args):
    if (args.output / "attempt.json").exists():
        raise ValueError("A native attempt already exists; preserve it and do not implicitly repeat")
    source = source_identity(args.upstream)
    profile = huginn_profile(paper=True, root=args.upstream)
    # A new worker has no inherited LOOPAHEAD configuration. Profile defaults
    # use setdefault, so reject conflicting ambient values explicitly.
    ambient = {k: v for k, v in os.environ.items() if k.startswith("LOOPAHEAD_")}
    if ambient:
        raise ValueError("Run native qualification in a clean LOOPAHEAD environment")
    profile.apply_environment()
    os.environ["LOOPAHEAD_RAVEN_POSITION_SEED"] = "20261125"
    binding, prompt, records, slots = input_binding(args, profile, source)
    if args.input_only:
        seal(args.output / "input-only.json.gz", binding)
        print(json.dumps(dict(stage="input_only_verified", gpu_executions=0,
                              prompt_sha256=binding["prompt_sha256"])))
        return 0
    reference = completed_common_reference(args, binding, records, slots)
    binding["common_sglang_ar"] = reference
    binding["gpu_uuid"] = args.gpu_uuid
    seal(args.output / "binding.json", binding)
    write_json(args.output / "attempt.json", dict(status="started", timed_executions=0))
    phase = "device_identity"

    def progress(stage):
        nonlocal phase
        phase = stage
        write_json(args.output / "progress.json", dict(stage=stage, pid=os.getpid()))

    try:
        import torch
        if torch.cuda.device_count() != 1:
            raise ValueError("Pin exactly one physical card for native qualification")
        actual_uuid = str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-")
        if actual_uuid != args.gpu_uuid.removeprefix("GPU-"):
            raise ValueError("Native worker device differs from common AR")
        progress("native_model_and_graph_load")
        init = []
        runner = load_native_runner(args, profile, init)
        if len(init) != 1 or runner.recurrent_stages != 32:
            raise ValueError("Require exactly one common Huginn initializer and all 32 target loops")
        pre = runner.model.pre_executor
        initial_bank = pre.initial_hidden_by_position.detach().contiguous().view(torch.uint8).cpu()
        bank_sha256 = sha256(initial_bank.numpy().tobytes()).hexdigest()
        generate = import_native("loopahead.engine.executor", args.upstream).generate_loopahead
        options = generation_options(runner, generate)
        progress("warmup4")
        generate(runner, list(prompt), 4, sampling=None, generator=None,
                 should_stop=lambda ids: len(ids) >= 4, **options)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        progress("measure_once")
        # First token/prefill is inside batch_seconds, matching the fixed64
        # inclusive time contract. Graph/model setup and warmup4 are outside.
        start = time.perf_counter()
        output, statistics = generate(
            runner, list(prompt), 128, sampling=None, generator=None,
            should_stop=lambda ids: len(ids) >= 128, **options)
        torch.cuda.synchronize()
        finish = time.perf_counter()
        elapsed = finish - start
        ids = [int(token) for token in output]
        result = dict(binding=binding, binding_sha256=digest(binding),
            status="matched" if digest(ids) == reference["output_sha256"] else "unclassified_token_mismatch",
            output_ids=ids, output_sha256=digest(ids), common_ar_sha256=reference["output_sha256"],
            expected_tokens=128, actual_tokens=len(ids), batch_seconds=elapsed,
            output_tokens_per_second=len(ids)/elapsed,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            native_statistics=statistics, initializers=init, initial_state_bank_sha256=bank_sha256,
            effective_environment={k: v for k, v in os.environ.items() if k.startswith("LOOPAHEAD_")},
            generation_options=options, timed_executions=1, output_mismatch_is_not_automatically_kernel_drift=True,
            shared_batch_port=False, main_panel_timings_repeated=False,
            performance_scope="Native B1 qualification only; no SOTA or shared-batch throughput claim")
        if len(ids) != 128:
            result["status"] = "length_mismatch"
        seal(args.output / "result.json.gz", result)
        progress("complete")
        print(json.dumps(dict(status=result["status"], tokens=len(ids), seconds=elapsed,
                              tokens_per_second=result["output_tokens_per_second"])))
        return 0 if result["status"] == "matched" else 1
    except BaseException as error:
        write_json(args.output / "failure.json", dict(stage=phase, error_type=type(error).__name__,
            error=str(error), traceback=traceback.format_exc(), main_timings_repeated=False))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--formal-root", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, default=UPSTREAM)
    parser.add_argument("--gpu-uuid", required=True)
    parser.add_argument("--output", type=project_path, required=True)
    parser.add_argument("--input-only", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
