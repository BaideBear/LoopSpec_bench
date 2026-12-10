"""Fixed-batch correctness and paired timing for the shared recurrent runtime."""
import argparse
from collections import Counter
from contextlib import nullcontext
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import socket
import sys

from bench.common import MODELS, ROOT, UPSTREAM, digest, git_revision, job_digest, project_path, read_json, write_json
from bench.latency import latency_fields

from . import acceptance, paired64
from .cell_checkpoint import CellCheckpoint
from .copyloop import AdaptiveCopyLoop, CopyLoop, CopyPriceAllocator, OnlineAdaptiveCopyLoop
from .loopcache import LoopCacheDynamic
from .loopspec import LoopSpec
from .matrix import (
    CONFIG, HUGINN_DEPTH, HUGINN_INITIAL_STATE, OURO_DEPTH, historical_records, independent_batches,
    load_reference, sha256_file, verify_expanded_inputs, verify_reference_job,
)
from .packloop import PackLoopEOQ, PackLoopFixed
from .policies import GreedyPipeline, LoopFill
from .runtime import Prefill, Request, Runtime
from .sampling import PositionSampling, SAMPLING_PROTOCOL
from .suffix import SuffixIndex
from .wavefront import WaveFront


def fixed_batches(records, batch, workload):
    keys = list(records)
    if workload == "historical":
        return [(key,) * batch for key in keys]
    if batch > len(keys):
        raise ValueError("Heterogeneous batch size exceeds the number of reference samples")
    batches = [tuple(keys[i:i + batch]) for i in range(0, len(keys) - batch + 1, batch)]
    if batch > 1 and any(len({len(records[key][0]) for key in case}) < 2 for case in batches):
        raise ValueError("Heterogeneous cases must include more than one prompt length")
    return batches


def first_difference(actual, expected):
    for index, (a, b) in enumerate(zip(actual, expected)):
        if a != b:
            return index
    return min(len(actual), len(expected)) if len(actual) != len(expected) else None


def sampled_requests(case, records, budget, temperature, seed):
    replicas = Counter()
    requests = []
    for key in case:
        stable_id = f"{key}/{replicas[key]}"
        replicas[key] += 1
        requests.append(Request(stable_id, records[key][0], budget,
                                sampling=PositionSampling(temperature, seed, stable_id)))
    return requests


class LoopFillHistory:
    def __init__(self, mode, indexed, frozen=()):
        self.mode = mode
        self.sequences = []
        self.lookup = SuffixIndex() if indexed else self.sequences
        self._digests = []
        for tokens in frozen:
            self._publish(tokens)

    def _publish(self, tokens):
        tokens = tuple(tokens)
        self.sequences.append(tokens)
        self._digests.append(digest(tokens))
        if isinstance(self.lookup, SuffixIndex):
            self.lookup.append_sequence(tokens)

    def complete(self, request, result):
        if self.mode == "online":
            self._publish(result.tokens)

    def fingerprint(self):
        return {"sequences": len(self.sequences), "sha256": digest(self._digests)}


def frozen_outputs(evaluation, holdout):
    if evaluation.keys() & holdout.keys() or (
        {prompt for prompt, _ in evaluation.values()} & {prompt for prompt, _ in holdout.values()}
    ):
        raise ValueError("Frozen history overlaps evaluation sample IDs or prompt tokens")
    return tuple(output for _, output in holdout.values())


def policy_for(method, draft, loopfill=None, *, depth=OURO_DEPTH, copy_price=None):
    huginn = depth == HUGINN_DEPTH
    dual_first = draft if huginn else 1
    fill_depths = (4, 8) if huginn else (1, 2)
    return {
        "ar": lambda r: GreedyPipeline(r, depth),
        "wavefront": lambda r: WaveFront(r, depth, draft),
        "loopspec": lambda r: LoopSpec(r, depth, draft),
        "loopspec_dual": lambda r: LoopSpec(r, depth, dual_first, 2),
        "copyloop": lambda r: CopyLoop(r, depth, draft),
        "copyloop_adaptive": lambda r: AdaptiveCopyLoop(r, depth, draft, price=0.25),
        "copyloop_adaptive_p10": lambda r: AdaptiveCopyLoop(r, depth, draft, price=0.10),
        "copyloop_adaptive_p25": lambda r: AdaptiveCopyLoop(r, depth, draft, price=0.25),
        "copyloop_adaptive_p50": lambda r: AdaptiveCopyLoop(r, depth, draft, price=0.50),
        "copyloop_adaptive_load": lambda r: AdaptiveCopyLoop(
            r, depth, draft, price=0.25 if copy_price is None else copy_price),
        "copyloop_online": lambda r: OnlineAdaptiveCopyLoop(
            r, depth, draft, price=0.25 if copy_price is None else copy_price),
        "copyloop_adaptive_request": lambda r: AdaptiveCopyLoop(r, depth, draft, price=0.25),
        "loopcache1": lambda r: LoopCacheDynamic(r, depth, draft, margin=None if huginn else 0.125),
        "loopfill": lambda r: LoopFill(r, depth, fill_depths, **(loopfill or {})),
        "packloop_fixed_packed": lambda r: PackLoopFixed(r, depth, 8 if huginn else 1, screen_all=not huginn),
        "packloop_fixed_split": lambda r: PackLoopFixed(r, depth, 8 if huginn else 1, packed=False,
                                                        screen_all=not huginn),
    }[method]


DEFAULT_METHODS = ("wavefront", "loopspec", "copyloop", "loopcache1", "loopfill")
ADAPTIVE_PACKLOOP = ("packloop_adaptive_packed", "packloop_adaptive_split")
PACKLOOP_DIAGNOSTICS = ("packloop_fixed_packed", "packloop_fixed_split", *ADAPTIVE_PACKLOOP)
CYCLIC_DIAGNOSTICS = ("loopcache2", "loopcache3")
DIAGNOSTICS = (*PACKLOOP_DIAGNOSTICS, *CYCLIC_DIAGNOSTICS)
MATRIX_READY_METHODS = (*DEFAULT_METHODS, "loopspec_dual")
RESEARCH_METHODS = ("copyloop_adaptive", "copyloop_adaptive_p10",
                    "copyloop_adaptive_p25", "copyloop_adaptive_p50",
                    "copyloop_adaptive_load", "copyloop_online",
                    "copyloop_adaptive_request")
METHODS = (*MATRIX_READY_METHODS, *DIAGNOSTICS, *RESEARCH_METHODS)


def correctness_methods(matrix_methods):
    """Check both calibrated layouts without treating either as the formal PackLoop result."""
    return [arm for method in matrix_methods
            for arm in (ADAPTIVE_PACKLOOP if method == "packloop" else (method,))]


def timing_implementations(matrix_methods):
    return {method: ADAPTIVE_PACKLOOP[0] if method == "packloop" else method for method in matrix_methods}


def arena_geometry(cases, records, *, batch, depth, draft, tokens, methods, loopfill_nodes, share_prompt_kv=False):
    """Plan mapping rows and logical KV slots separately for a fixed cohort."""
    selected = set(methods)
    other = selected.difference(PACKLOOP_DIAGNOSTICS)
    probe = Request("arena-geometry", (1,), tokens)
    loopspec_rows = max(
        (policy_for(method, draft, depth=depth)(probe).max_rows
         for method in other.intersection(("loopspec", "loopspec_dual"))),
        default=0,
    )
    reserve = batch * max(49, loopspec_rows, loopfill_nodes + 1 if "loopfill" in other else 0) if other else 0
    # PackLoop's committed prefix and live candidates form one linear chain.
    # A longer forward does not create additional KV positions.
    pack_rows = batch * min(depth * 8, tokens - 1) if not selected.isdisjoint(PACKLOOP_DIAGNOSTICS) else 0
    max_rows = max(batch, reserve, pack_rows)
    def case_slots(case):
        prompts = [records[key][0] for key in case]
        # Within each benchmark arm every request has the same readout layout.
        prompt_slots = sum(map(len, set(prompts) if share_prompt_kv else prompts))
        return prompt_slots + len(case) * tokens

    capacity = max(map(case_slots, cases)) + reserve
    return max_rows, capacity


def method_prefills(methods, draft, depth, budget):
    probe = Request("method-settings", (1,), budget)
    # Cyclic readouts use transient coda slots and only prefill the target coda.
    adaptive_depths = (draft,) if depth == HUGINN_DEPTH else tuple(range(draft, depth))
    return {method: Prefill(probe, depth, ()) if method in CYCLIC_DIAGNOSTICS else
            Prefill(probe, depth, adaptive_depths) if method in ADAPTIVE_PACKLOOP else
            Prefill.for_policy(policy_for(method, draft, depth=depth)(probe)) for method in methods}


def cyclic_options(method, model, draft, profile):
    """Translate pinned LoopCache presets into the shared cyclic driver."""
    if method not in CYCLIC_DIAGNOSTICS or profile not in ("matrix", "upstream-tuned"):
        raise ValueError("Unknown cyclic LoopCache method or profile")
    huginn = model == "huginn-3.5b"
    tuned = profile == "upstream-tuned"
    confidence = not (tuned and huginn)
    gates = ()
    if method == "loopcache3":
        if not tuned:
            gates = ((1, 1), (1, 1))
        elif huginn:
            gates = ((1, 1),)
        else:
            gates = ((0, 1), (0, 2 if model == "ouro-2.6b" else 1))
    return dict(draft_depth=(4 if huginn else 1) if tuned else draft, width=16 if huginn else 5,
                interval=4 if huginn else 1, policy="confidence" if confidence else "cost",
                margin=0.0 if tuned else 0.125, work_penalty=0.0 if confidence else 0.1,
                draft_gates=gates)


def run_arm(runtime, requests, arm, draft, *, loopfill=None, history=None, cyclic=None, packloop=None,
            target_depth=OURO_DEPTH, trace_admissions=True, prefill_chunk_tokens=None, forest=None,
            native_gate_threshold=None, stage_budget=None, copy_price=None):
    """Dispatch the same model and scheduling path for correctness and timing."""
    if native_gate_threshold is not None and arm != "forest_native_gate":
        raise ValueError("Native gate threshold belongs only to its explicit research arm")
    if (stage_budget is not None) != (arm == "forest_stage_budget"):
        raise ValueError("Execution budget belongs only to its explicit research arm")
    audit = getattr(runtime.executor, "audit", None)
    reused_before = getattr(runtime.executor, "reused_prompt_requests", None)
    layout_before = dict(getattr(getattr(runtime.executor, "bridge", None), "forest_layout_counts", {}))
    if prefill_chunk_tokens is not None and arm not in ("ar", "loopfill"):
        raise ValueError("Chunked prefill is currently a shared AR / LoopFill diagnostic")
    trace = []
    controller = timer = None
    if arm in ADAPTIVE_PACKLOOP:
        from .packloop_ragged import RaggedAttentionCosts
        from .packloop_timing import CudaPassTimer

        if packloop is None or audit is not None or runtime.executor.pass_timer is not None:
            raise ValueError("Adaptive PackLoop requires validated costs and an independent pass timer")
        packed = arm.endswith("_packed")
        timer = CudaPassTimer.for_device(runtime.executor.device)
        attention_cost = packloop["costs"]["packed" if packed else "split"]
        if isinstance(attention_cost, RaggedAttentionCosts):
            attention_cost = attention_cost.for_requests(requests)
        controller = PackLoopEOQ(target_depth, draft, attention_cost,
                                 narrow_at=packloop["narrow_at"], packed=packed,
                                 screen_all=target_depth != HUGINN_DEPTH, device_pass_times=timer.completed,
                                 on_admission=trace.append if trace_admissions else None)
    options = loopfill if arm == "loopfill" else None
    if arm == "loopfill" and history is not None:
        options = dict(options or {}, history=history.lookup)
    if audit is not None:
        audit.begin()
    audited = {}
    forest_controller = None
    shadow_controller = None
    narrow_policies = []
    sparse_policies = []
    narrow_budget = None
    narrow_admission = None
    gap_readout = None
    gate_readout = None
    if arm in ("huginn_sparse_chain", "huginn_progress_chain", "huginn_credit_chain",
               "huginn_birth_chain", "huginn_shared_chain", "huginn_shared_progress_chain"):
        from .sparse_chain import SparseFeedbackChain
        if target_depth != HUGINN_DEPTH or draft != 8 or history is not None or forest is not None:
            raise ValueError("Sparse chain is an explicit Huginn T32/D8 research arm")
        def make_sparse(request):
            if arm == "huginn_birth_chain":
                from .birth_chain import BirthCorrectionChain
                policy = BirthCorrectionChain(request, target_depth, draft)
            elif arm == "huginn_credit_chain":
                from .credit_chain import SparseCreditChain
                policy = SparseCreditChain(request, target_depth, draft)
            elif arm in ("huginn_shared_chain", "huginn_shared_progress_chain"):
                from .sparse_chain import SharedCodaFeedbackChain
                policy = SharedCodaFeedbackChain(request, target_depth, draft,
                    progress_guard=arm == "huginn_shared_progress_chain")
            else:
                policy = SparseFeedbackChain(request, target_depth, draft,
                                             progress_guard=arm == "huginn_progress_chain")
            sparse_policies.append(policy)
            return policy
        result = runtime.run(requests, make_sparse)
    elif arm in ('ouro_unary_split', 'ouro_unary_packed'):
        from .unary import UnaryChain
        if target_depth != OURO_DEPTH or draft != 1 or history is not None or forest is not None:
            raise ValueError('Unary specialization is an explicit Ouro T4/R1 implementation control')
        result = runtime.run(requests, lambda r: UnaryChain(
            r, target_depth, draft, packed=arm == 'ouro_unary_packed'))
    elif arm in ('chain_admit_global3','chain_admit_local3'):
        from .narrow_admission import NarrowAdmissionController
        if target_depth != OURO_DEPTH or history is not None or forest is not None:
            raise ValueError('Narrow admission is an explicit Ouro research arm')
        narrow_admission = NarrowAdmissionController(target_depth,draft,
            allocation='global' if 'global' in arm else 'independent')
        result = runtime.run(requests,narrow_admission.make_policy,batch_policy=narrow_admission)
        narrow_policies = narrow_admission.policies
    elif arm in ("chain_budget_global3", "chain_budget_local3", "chain_budget_protected_global3", "chain_budget_protected_local3"):
        from .narrow_budget import NarrowBudgetController
        if target_depth != OURO_DEPTH or history is not None or forest is not None:
            raise ValueError("Narrow budget is an explicit Ouro research arm")
        narrow_budget = NarrowBudgetController(target_depth, draft,
            allocation="global" if 'global' in arm else "independent", protect_prefix='protected' in arm)
        result = runtime.run(requests, narrow_budget.make_policy, batch_policy=narrow_budget)
        narrow_policies = narrow_budget.policies
    elif arm in ("chain_suffix0", "chain_suffix4"):
        from .narrow_chain import NarrowSuffixChain

        if target_depth != OURO_DEPTH or history is not None or forest is not None:
            raise ValueError("Narrow suffix chain is an explicit Ouro research arm")
        def make_narrow(request):
            policy = NarrowSuffixChain(request, target_depth, draft, lookahead=4 if arm.endswith('4') else 0)
            narrow_policies.append(policy)
            return policy
        result = runtime.run(requests, make_narrow)
    elif arm in ("shadowcache_zero", "shadowcache_global2", "shadowcache_local2"):
        from .shadowcache import ShadowCacheController

        if target_depth != OURO_DEPTH or history is not None or forest is not None:
            raise ValueError("Shadow cache is an Ouro-only research policy with an explicit arm")
        shadow_controller = ShadowCacheController(target_depth, draft,
            cache_per_request=0 if arm == "shadowcache_zero" else 2,
            allocation="independent" if arm == "shadowcache_local2" else "global")
        result = runtime.run(requests, shadow_controller.make_policy, batch_policy=shadow_controller)
    elif arm in ('ambiguity_global3', 'ambiguity_local3', 'ambiguity_zero3'):
        from .ambiguity import AmbiguityController
        if history is not None or forest is not None:
            raise ValueError('Ambiguity controls have their own fixed configuration and no suffix history')
        forest_controller = AmbiguityController(target_depth, margin=0.0 if arm == 'ambiguity_zero3' else .125,
            allocation='independent' if arm == 'ambiguity_local3' else 'global', loopfill=loopfill)
        result = runtime.run(requests, forest_controller.make_policy, batch_policy=forest_controller)
    elif arm == 'forest_gap':
        from .forest import ForestConfig,ForestController
        from .readout_gap import relative_gap_readout
        if forest is None or history is not None or any(r.sampling is not None for r in requests):
            raise ValueError('Relative gap is an explicit greedy Forest research control')
        config=ForestConfig(**forest)
        if config.argmax_winner or config.unit_winner_scores:
            raise ValueError('Gap Top2 is distinct from argmax-only/unit controls')
        forest_controller=ForestController(target_depth,(4,8) if target_depth==HUGINN_DEPTH else (1,2),
            config=config,loopfill=loopfill,batch_capacity=runtime.max_active)
        with relative_gap_readout(runtime.executor) as gap_readout:
            result=runtime.run(requests,forest_controller.make_policy,batch_policy=forest_controller)
        if result.forwards and not gap_readout.calls:
            raise ValueError('Executor did not exercise the relative-gap readout adapter')
    elif arm in ('forest_feedback_raw','forest_feedback_shared','forest_feedback_request'):
        from .forest import ForestConfig
        from .target_feedback import TargetFeedbackController
        if forest is None or history is not None:
            raise ValueError('Target feedback requires an explicit Forest config and local history')
        forest_controller = TargetFeedbackController(
            target_depth,(4,8) if target_depth==HUGINN_DEPTH else (1,2),
            config=ForestConfig(**forest),loopfill=loopfill,batch_capacity=runtime.max_active,
            feedback_scope=arm.removeprefix('forest_feedback_'))
        result = runtime.run(requests,forest_controller.make_policy,batch_policy=forest_controller)
    elif arm == "forest_native_gate":
        from .forest import ForestConfig
        from .native_gate import NativeGateForestController, native_gate_readout
        if (target_depth != 4 or draft != 1 or forest is None or history is not None
            or type(native_gate_threshold) not in (int, float)
            or native_gate_threshold not in (0, .1, .5)
            or any(r.sampling is not None for r in requests)):
            raise ValueError("Native gate is an explicit greedy Ouro control at thresholds 0/.1/.5")
        forest_controller = NativeGateForestController(
            4, (1, 2), config=ForestConfig(**forest), loopfill=loopfill,
            batch_capacity=runtime.max_active)
        with native_gate_readout(runtime.executor, native_gate_threshold) as gate_readout:
            result = runtime.run(requests, forest_controller.make_policy, batch_policy=forest_controller)
        if result.forwards and not gate_readout.calls:
            raise ValueError("Executor did not exercise the native draft gate")
    elif arm in ("forest", "forest_stage_budget"):
        from .forest import ForestConfig, ForestController

        if forest is None or history is not None:
            raise ValueError("Forest experiments require an explicit config and local history")
        controller_type, controller_options = ForestController, {}
        if arm == "forest_stage_budget":
            from .forest_stage_budget import StageBudgetController
            controller_type, controller_options = StageBudgetController, dict(stage_budget=stage_budget)
        forest_controller = controller_type(
            target_depth, (4, 8) if target_depth == HUGINN_DEPTH else (1, 2),
            config=ForestConfig(**forest), loopfill=loopfill,
            batch_capacity=runtime.max_active, **controller_options,
        )
        result = runtime.run(requests, forest_controller.make_policy, batch_policy=forest_controller)
    elif arm == "copyloop_adaptive_request":
        from .copyloop import CopyPriceAllocator

        allocator = CopyPriceAllocator(target_depth, draft)
        result = runtime.run(requests, allocator.make_policy)
    elif arm in CYCLIC_DIAGNOSTICS:
        from .sglang_loopcache import run_cyclic_sglang

        if cyclic is None or audit is not None or len(requests) > runtime.max_active:
            raise ValueError("Cyclic LoopCache requires an explicit profile, fixed batch and no logit audit")
        result = run_cyclic_sglang(runtime.executor, requests, clock=runtime.clock,
                                   max_rows=runtime.max_rows, **cyclic)
    elif controller is not None:
        runtime.executor.pass_timer = timer
        try:
            result = runtime.run(requests, controller.make_policy, batch_policy=controller)
        finally:
            runtime.executor.pass_timer = None
    else:
        make_policy = policy_for(arm, draft, options, depth=target_depth, copy_price=copy_price)
        if arm == "loopfill" and bool((loopfill or {}).get("audit_emissions")):
            def track_policy(request):
                policy = make_policy(request)
                audited[request.request_id] = policy
                return policy
        else:
            track_policy = make_policy
        chunk_options = {} if prefill_chunk_tokens is None else dict(prefill_chunk_tokens=prefill_chunk_tokens)
        result = runtime.run(
            requests, track_policy, on_complete=history.complete if arm == "loopfill" and history is not None else None,
            **chunk_options,
        )
    diagnostics = {}
    if sparse_policies:
        from .sparse_chain import diagnostics as sparse_diagnostics
        diagnostics["sparse_chain"] = sparse_diagnostics(sparse_policies)
        if arm == "huginn_credit_chain":
            diagnostics["progress_credit"] = [p.credit_diagnostics() for p in sparse_policies]
    if gate_readout is not None:
        diagnostics["native_gate_readout"] = gate_readout.diagnostics()
    if gap_readout is not None:
        diagnostics['relative_gap_readout']=dict(score_kind='two_candidate_relative_logit_gap',
            full_vocabulary_probability=False,target_selection='unchanged_native',
            tie_policy='native_argmax_then_native_raw_topk_alternative',calls=gap_readout.calls,rows=gap_readout.rows)
    if arm in ('ouro_unary_split', 'ouro_unary_packed'):
        diagnostics['unary_specialization'] = dict(
            reference='ouro_readout_unit', target_depth=4, readout_depths=[1, 2, 3],
            candidates_beyond_root=3, suffix=False, target_wait=False,
            packed=arm == 'ouro_unary_packed',
            scope='linear implementation control; no cross-request allocation or SOTA verdict')
    if narrow_policies:
        from .narrow_chain import narrow_diagnostics
        diagnostics["narrow_chain"] = narrow_diagnostics(narrow_policies)
    if narrow_budget is not None:
        diagnostics["narrow_budget"] = narrow_budget.diagnostics()
        diagnostics["narrow_chain"]["allocation"] = narrow_budget.allocation + "_execution_per_request_single_path"
    if narrow_admission is not None:
        diagnostics['narrow_admission'] = narrow_admission.diagnostics()
        diagnostics['narrow_chain']['allocation'] = narrow_admission.allocation+'_admission_per_request_single_path'
    if shadow_controller is not None:
        diagnostics["shadow_cache"] = shadow_controller.diagnostics()
    if getattr(runtime, 'atomic_cycles', False):
        diagnostics['atomic_cycles'] = dict(scheduler_steps=result.scheduler_steps,
            phases=result.atomic_phases,
            extra_forwards=result.atomic_extra_forwards, bulk_windows=result.atomic_bulk_windows,
            bulk_forwards=result.atomic_bulk_forwards, max_span=result.max_atomic_span)
    if getattr(runtime, 'quiet_window', 1) > 1:
        diagnostics['quiet_scheduling'] = dict(window=runtime.quiet_window,
            scheduler_steps=result.scheduler_steps, coalesced_forwards=result.coalesced_forwards,
            max_span=result.max_quiet_span)
    if forest_controller is not None:
        diagnostics["forest"] = forest_controller.diagnostics()
        layout_after = getattr(getattr(runtime.executor, "bridge", None), "forest_layout_counts", {})
        diagnostics["forest"]["physical_layout"] = {
            key: value - layout_before.get(key, 0) for key, value in layout_after.items()
        }
    if reused_before is not None:
        reused = runtime.executor.reused_prompt_requests - reused_before
        expected = len(requests) - len({request.prompt for request in requests})
        if reused != expected:
            raise ValueError(f"Expected {expected} prompt KV aliases, observed {reused}")
        diagnostics["reused_prompt_kv_requests"] = reused
    if audit is not None:
        diagnostics["target_logit_audit"] = audit.events
    if controller is not None:
        diagnostics["packloop_admission"] = dict(
            dropped_pass_samples=timer.dropped, final_mean_pass_seconds=controller.mean_pass_seconds,
        )
        if trace_admissions:
            diagnostics["packloop_admission"]["decisions"] = [asdict(decision) for decision in trace]
    if audited:
        diagnostics["loopfill_emissions"] = {key: [asdict(event) for event in policy.emissions]
                                              for key, policy in audited.items()}
    if prefill_chunk_tokens is not None:
        diagnostics["chunked_prefill"] = dict(steps=result.prefill_steps,
                                              interleaved_steps=result.interleaved_prefill_steps,
                                              max_prompt_tokens=result.max_prefill_tokens)
    return result, diagnostics


def measure_fixed_arm(runtime, requests, targets, arm, draft, synchronize, peak_memory, reset_peak,
                      *, loopfill=None, history=None, cyclic=None, packloop=None, target_depth=OURO_DEPTH,
                      require_full_batch=False, formal=False, prefill_chunk_tokens=None, shared_ar_only=False,
                      forest=None, native_gate_threshold=None, stage_budget=None, copy_price=None):
    synchronize()
    reset_peak()
    result, diagnostics = run_arm(runtime, requests, arm, draft, loopfill=loopfill, history=history,
                                  cyclic=cyclic, packloop=packloop, target_depth=target_depth,
                                  trace_admissions=not formal, prefill_chunk_tokens=prefill_chunk_tokens,
                                  forest=forest, native_gate_threshold=native_gate_threshold,
                                  stage_budget=stage_budget, copy_price=copy_price)
    synchronize()
    peak = peak_memory()
    decoded = 0
    decode = 0.0
    rows, sequences = [], []
    for request, expected in zip(requests, targets if targets is not None else [None] * len(requests), strict=True):
        r = result.requests[request.request_id]
        if len(r.tokens) != request.max_new_tokens:
            raise RuntimeError("Unexpected fixed-budget output length")
        decoded += len(r.tokens) - 1
        decode = max(decode, r.request_seconds - r.ttft_seconds)
        sequences.append(r.tokens)
        row = dict(request_id=request.request_id, input_tokens=len(request.prompt), input_sha256=digest(request.prompt),
                   loop_steps=r.loop_steps, loop_rows=r.loop_rows,
                   **latency_fields(r.request_seconds, r.ttft_seconds, len(r.tokens), "shared_engine"))
        if shared_ar_only:
            row["output_tokens"] = len(r.tokens)
        else:
            row["first_hf_ar_difference"] = first_difference(r.tokens, expected) if expected is not None else None
        if formal:
            row["output_sha256"] = digest(r.tokens)
        else:
            row["token_ids"] = r.tokens
        rows.append(row)
    if prefill_chunk_tokens is None and len(requests) > 1 and decoded and not result.mixed_forwards:
        raise RuntimeError("No real mixed-request forwards in the fixed batch")
    if require_full_batch and decoded and result.max_forward_requests != len(requests):
        raise RuntimeError(f"{arm} never advanced all {len(requests)} requests in one forward")
    loop_steps, loop_rows = (sum(row[field] for row in rows) for field in ("loop_steps", "loop_rows"))
    packet = dict(batch_seconds=result.elapsed_seconds, decode_seconds=decode,
                  decoded_tokens=decoded, output_tokens=decoded + len(rows),
                  loop_steps=loop_steps, loop_rows=loop_rows,
                  gamma=target_depth * decoded / loop_steps if loop_steps else None,
                  loop_rows_per_decoded_token=loop_rows / decoded if decoded else None,
                  peak_allocated_bytes=peak, recurrent_forwards=result.forwards,
                  mixed_forwards=result.mixed_forwards, max_width=result.max_width,
                  max_forward_requests=result.max_forward_requests, requests=rows, **diagnostics)
    return packet, sequences


def measure_shared_slot(case, slot, methods, records, tokens, measure):
    requests = [Request(paired64.request_id(slot, key, i), records[key][0], tokens) for i, key in enumerate(case)]
    order = paired64.arm_order(slot, methods)
    packets, sequences = {}, {}
    for arm in order:
        packets[arm], sequences[arm] = measure(requests, "ar" if arm == "ar" else methods[arm])
    differences = {
        arm: [first_difference(actual, ref) for actual, ref in zip(sequences[arm], sequences["ar"], strict=True)]
        for arm in methods
    }
    witnesses = []
    for i in range(len(requests)):
        divergent = [arm for arm in methods if differences[arm][i] is not None]
        if divergent:
            witnesses.append(dict(lane=i, token_ids={arm: sequences[arm][i] for arm in ("ar", *divergent)}))
    return dict(slot=slot, samples=case, order=order, arms=packets, first_shared_ar_difference=differences,
                mismatch_witnesses=witnesses)


def run_pair(runtime, requests, targets, method, draft, repeat, synchronize, peak_memory, reset_peak,
             *, loopfill=None, history=None, cyclic=None, packloop=None, target_depth=OURO_DEPTH,
             require_full_batch=False, formal=False, prefill_chunk_tokens=None, drift_evidence=False):
    packets, sequences = {}, {}
    sampled = any(r.sampling is not None for r in requests)
    if sampled and (method != "loopfill" or targets is not None
                    or any(r.sampling is None for r in requests)):
        raise ValueError("Sampled diagnostics require LoopFill, coupled draws, and no greedy AR reference")
    if not sampled and targets is None:
        raise ValueError("Greedy comparisons require the independent AR reference")
    order = ("ar", method) if repeat % 2 == 0 else (method, "ar")
    if history is not None and method != "loopfill":
        raise ValueError("Only LoopFill may publish suffix history")
    history_before = history.fingerprint() if history is not None else None
    audit = getattr(runtime.executor, "audit", None)
    audit_emissions = method == "loopfill" and bool((loopfill or {}).get("audit_emissions"))
    for arm in order:
        packets[arm], sequences[arm] = measure_fixed_arm(
            runtime, requests, targets, arm, draft, synchronize, peak_memory, reset_peak,
            loopfill=loopfill, history=history, cyclic=cyclic, packloop=packloop, target_depth=target_depth,
            require_full_batch=require_full_batch, formal=formal, prefill_chunk_tokens=prefill_chunk_tokens,
        )
    first_ar = [first_difference(actual, ar)
                for actual, ar in zip(sequences[method], sequences["ar"], strict=True)]
    shared_exact = all(d is None for d in first_ar)
    hf_exact = (all(r["first_hf_ar_difference"] is None
                    for packet in packets.values() for r in packet["requests"]) if targets is not None else None)
    exact = shared_exact and hf_exact is True
    ar, spec = packets["ar"], packets[method]
    publish_speedup = (not formal and prefill_chunk_tokens is None and method not in DIAGNOSTICS
                       and audit is None and not audit_emissions and exact)
    trace = {}
    if drift_evidence:
        def first_with_prefix(request, actual, reference):
            diff = token_difference(actual, reference)
            if diff is not None:
                prefix = tuple(request.prompt) + tuple(actual[:diff["index"]])
                diff.update(prefix_sha256=digest(prefix), prefix_tokens=len(prefix))
            return diff

        trace["drift_evidence"] = dict(
            hf={arm: [first_with_prefix(req, actual, expected)
                      for req, actual, expected in zip(requests, output, targets, strict=True)]
                for arm, output in sequences.items()},
            shared=[first_with_prefix(req, actual, expected) for req, actual, expected
                    in zip(requests, sequences[method], sequences["ar"], strict=True)],
        )
    if sampled and audit is not None:
        from .logit_audit import sampled_divergences

        trace["sampled_divergences"] = sampled_divergences(
            requests, sequences["ar"], sequences[method], first_ar,
            ar["target_logit_audit"], spec["target_logit_audit"],
        )
    return dict(method=method, repeat=repeat, order=order, arms=packets, strict_match=exact,
                shared_ar_match=shared_exact, both_arms_hf_match=hf_exact,
                history_before=history_before, history_after=history.fingerprint() if history is not None else None,
                strict_decode_speedup=ar["decode_seconds"] / spec["decode_seconds"]
                if publish_speedup and min(ar["decode_seconds"], spec["decode_seconds"]) > 0 else None,
                first_shared_ar_difference=first_ar, strict_batch_speedup=(
                    ar["batch_seconds"] / spec["batch_seconds"] if publish_speedup else None), **trace)


def token_difference(actual, expected):
    index = first_difference(actual, expected)
    if index is None:
        return None
    return dict(index=index, actual=actual[index] if index < len(actual) else None,
                expected=expected[index] if index < len(expected) else None)


def run_correctness_case(runtime, requests, targets, methods, draft, synchronize, case_report, *,
                         loopfill=None, history=None, cyclic=None, packloop=None, target_depth=OURO_DEPTH):
    if (not requests or len(requests) != len(targets)
            or any(r.sampling is not None or r.max_new_tokens < 2 or len(t) != r.max_new_tokens
                   for r, t in zip(requests, targets, strict=True))):
        raise ValueError("Correctness requires greedy fixed-budget requests, decode, and independent AR tokens")
    shared_tokens = None
    for arm in ("ar", *methods):
        case_report["active_arm"] = arm
        result, diagnostics = run_arm(runtime, requests, arm, draft, loopfill=loopfill, history=history,
                                      cyclic=(cyclic or {}).get(arm), packloop=packloop,
                                      target_depth=target_depth)
        synchronize()
        actual = [result.requests[r.request_id].tokens for r in requests]
        full_batch = (result.max_forward_requests == len(requests) and result.forwards > 0
                      and (len(requests) == 1 or result.mixed_forwards > 0))
        rows = []
        for i, (request, tokens, target) in enumerate(zip(requests, actual, targets, strict=True)):
            rows.append(dict(request_id=request.request_id, output_tokens=len(tokens),
                             input_sha256=digest(request.prompt), output_sha256=digest(tokens),
                             first_hf_ar_difference=token_difference(tokens, target),
                             first_shared_ar_difference=token_difference(tokens, shared_tokens[i])
                             if shared_tokens is not None else None))
        hf_match = all(r["first_hf_ar_difference"] is None for r in rows)
        shared_match = all(r["first_shared_ar_difference"] is None for r in rows)
        if arm == "ar":
            shared_tokens = actual
        if "packloop_admission" in diagnostics:
            admission = diagnostics["packloop_admission"]
            decisions = admission.pop("decisions")
            admission["release_counts"] = dict(Counter(d["release"] for d in decisions))
            admission["width_counts"] = dict(Counter(d["width"] for d in decisions))
        case_report["arms"][arm] = dict(
            full_batch=full_batch, recurrent_forwards=result.forwards, mixed_forwards=result.mixed_forwards,
            max_forward_requests=result.max_forward_requests, max_width=result.max_width,
            hf_ar_match=hf_match, shared_ar_match=shared_match, requests=rows,
            strict_match=full_batch and hf_match and shared_match
            and (arm == "ar" or case_report["arms"]["ar"]["strict_match"]),
            **diagnostics,
        )
    del case_report["active_arm"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=tuple(MODELS), required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="Independent HF AR tokens; required for expanded cohorts")
    parser.add_argument("--a800-assets", type=Path, help="Use the frozen, complete A800 matrix cell")
    verification = parser.add_mutually_exclusive_group()
    verification.add_argument("--correctness-only", action="store_true",
                              help="Check every method on a frozen A800 cell without publishing timing ratios")
    verification.add_argument("--a800-ar-preflight", action="store_true",
                              help="Check only shared AR on a frozen cell; cannot authorize timing")
    verification.add_argument("--a800-drift-collection", action="store_true",
                              help="Collect paired timings and token drift for attribution, outside strict coverage")
    verification.add_argument("--a800-paired64", action="store_true",
                              help="At most 64 distinct batches, once per arm, with shared SGLang AR only")
    parser.add_argument("--paired64-cohort", type=Path, help="Frozen expanded input JSON for paired64 independent")
    parser.add_argument("--mixed64-plan", nargs=2, metavar=("PATH", "SHA256"), help="Frozen 64 runs across batch tiers")
    parser.add_argument("--verified-correctness", type=Path,
                        help="Require a complete matching correctness result before measuring an A800 cell")
    parser.add_argument("--output", type=project_path, required=True)
    parser.add_argument("--resume", action="store_true", help="Resume a frozen cell with the same output and provenance")
    parser.add_argument("--methods", nargs="+", choices=METHODS)
    parser.add_argument("--workload", choices=("historical", "heterogeneous", "independent"), required=True)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--draft", type=int, help="Draft depth supported by the selected model")
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--repeats", type=int, help="Default: 5 for timing, 1 for correctness")
    parser.add_argument("--cases", type=int)
    parser.add_argument("--attention", choices=("sdpa", "sglang_triton"), default="sglang_triton")
    parser.add_argument("--executor", choices=("reference", "sglang_model_runner"), default="reference",
                        help="Use the experimental LoopSpec ModelRunner bridge or the established reference executor")
    parser.add_argument("--deterministic", action="store_true", help="Enable SGLang's batch-invariant operators")
    attention = parser.add_mutually_exclusive_group()
    attention.add_argument("--unified-decode-attention", action="store_true",
                           help="Use the same Triton attention reduction for DECODE and packed EXTEND")
    attention.add_argument("--native-packloop-attention", action="store_true",
                           help="Pack with deterministic native DECODE arithmetic and leave AR unchanged")
    parser.add_argument("--sglang-memory-fraction", type=float,
                        help="Override SGLang static GPU memory fraction (0 < fraction < 1)")
    parser.add_argument("--huginn-compact-kv", action="store_true",
                        help="Allocate KV by physical layer role for Huginn instead of a rectangular pool")
    parser.add_argument("--huginn-share-prompt-kv", action="store_true",
                        help="Reuse identical prompt KV within a fixed historical Huginn batch")
    parser.add_argument("--huginn-backend-root", type=Path, default=ROOT / "local/huginn_backends/loopspec")
    parser.add_argument("--audit-target-logits", action="store_true",
                        help="Record ModelRunner target logits and sampled intervals; disable speedups")
    parser.add_argument("--loopcache-cyclic-profile", choices=("matrix", "upstream-tuned"),
                        default="matrix", help="LoopCache M2/M3 diagnostic settings")
    parser.add_argument("--packloop-calibration", type=Path, help="Device-matched EOQ attention calibration")
    parser.add_argument("--approximate-packloop-costs", action="store_true",
                        help="Allow measured estimates and same-model A800 reuse for frozen Huginn B=64")
    width_source = parser.add_mutually_exclusive_group()
    width_source.add_argument("--packloop-narrow-at", type=int, help="Manual diagnostic threshold for width 3")
    width_source.add_argument("--packloop-width-sweep", type=Path, help="Held-out, GPU-matched width-sweep artifact")
    parser.add_argument("--loopfill-index", choices=("scan", "indexed"), default="scan")
    parser.add_argument("--loopfill-history", choices=("local-only", "online", "frozen"), default="local-only")
    parser.add_argument("--loopfill-frozen-reference", type=Path)
    parser.add_argument("--loopfill-nodes", type=int, default=16)
    parser.add_argument("--loopfill-topk", type=int, default=2)
    parser.add_argument("--loopfill-suffix-budget", type=int, default=4)
    parser.add_argument("--loopfill-scale", type=float, default=0.7)
    parser.add_argument("--loopfill-no-requery", action="store_true")
    parser.add_argument("--prefill-chunk-tokens", type=int, help="Shared AR/LoopFill prefill budget per scheduler tick")
    parser.add_argument("--loopfill-temperature", type=float, help="Sampled shared-AR correctness diagnostic")
    parser.add_argument("--loopfill-sampling-seed", type=int)
    parser.add_argument("--loopfill-audit-emissions", action="store_true",
                        help="Record LoopFill source and precomputed loops; disable its speedups")
    args = parser.parse_args()
    verifying = args.correctness_only or args.a800_ar_preflight
    fast = args.a800_paired64
    if args.mixed64_plan is not None and not fast:
        parser.error("A mixed-batch timing plan requires --a800-paired64")
    if ((fast and (args.a800_assets is None or args.reference is not None or args.repeats is not None))
            or (args.paired64_cohort is not None and not fast)):
        parser.error("Paired64 needs --a800-assets, owns the timing budget and accepts input-only cohorts")
    if args.repeats is None:
        args.repeats = 1 if verifying or fast else 5
    if verifying and (args.a800_assets is None or args.repeats != 1):
        parser.error("A800 verification requires a full frozen --a800-assets cell and one repeat")
    collecting = args.a800_drift_collection
    if collecting and args.a800_assets is None:
        parser.error("Drift collection requires a frozen --a800-assets cell")
    matrix_timing = args.a800_assets is not None and not verifying
    formal = matrix_timing and not (collecting or fast)
    if args.resume and args.a800_assets is None:
        parser.error("--resume is only supported for frozen --a800-assets cells")
    if formal != (args.verified_correctness is not None):
        parser.error("Formal --a800-assets timing requires --verified-correctness; no other mode accepts it")
    proof_bytes = args.verified_correctness.read_bytes() if formal else None
    proof = json.loads(proof_bytes) if proof_bytes is not None else None
    if formal:
        acceptance.require_passing_header(proof)
    sampled = args.loopfill_temperature is not None
    if sampled != (args.loopfill_sampling_seed is not None):
        parser.error("Supply both --loopfill-temperature and --loopfill-sampling-seed")
    if sampled:
        try:
            PositionSampling(args.loopfill_temperature, args.loopfill_sampling_seed, "validate-cli")
        except ValueError as error:
            parser.error(str(error))
        if (args.a800_assets or args.loopfill_history == "frozen"
                or args.methods not in (None, ["loopfill"])):
            parser.error("Sampled diagnostics require LoopFill alone, outside the formal matrix")
        args.methods = ["loopfill"]
    huginn = args.model == "huginn-3.5b"
    target_depth, dtype, draft_choices = (HUGINN_DEPTH, "bfloat16", (8, 4, 16)) if huginn else (
        OURO_DEPTH, "float16", (1, 2)
    )
    if args.draft is None:
        args.draft = draft_choices[0]
    if args.draft not in draft_choices:
        parser.error(f"{args.model} requires --draft from {draft_choices}")
    matrix = read_json(CONFIG) if args.a800_assets else None
    if matrix is not None:
        model_spec = matrix["models"][args.model]
        expected_repeats = 1 if verifying or fast else matrix["repeats"]
        input_file = args.paired64_cohort if fast else args.reference
        if (args.workload not in ("historical", "independent") or args.cases is not None
                or (input_file is not None) != (args.workload == "independent")):
            parser.error("Paired64 needs the frozen historical panel or --paired64-cohort"
                         if fast else "A800 needs all historical cases or a full --reference for the independent cohort")
        if (args.batch not in matrix["batch_sizes"] or args.draft not in model_spec["draft_depths"]
                or (args.tokens, args.repeats, args.executor, args.deterministic)
                != (matrix["tokens"], expected_repeats, matrix["executor"],
                    model_spec["deterministic"] or args.unified_decode_attention or args.native_packloop_attention)
                or args.audit_target_logits or args.loopfill_audit_emissions or args.loopfill_history != "local-only"
                or args.loopfill_index != "indexed" or args.loopfill_no_requery
                or args.loopcache_cyclic_profile != "matrix"
                or (args.loopfill_nodes, args.loopfill_topk, args.loopfill_suffix_budget, args.loopfill_scale)
                != (16, 2, 4, 0.7) or args.methods is not None):
            parser.error("A800 requires the frozen full matrix settings (including --loopfill-index indexed)")
        args.methods = correctness_methods(matrix["speculative_methods"])
    else:
        if args.reference is None or args.workload == "independent":
            parser.error("Use --reference for standalone runs or --a800-assets for the independent matrix")
        if args.methods is None:
            args.methods = DEFAULT_METHODS
    if any(method in DIAGNOSTICS for method in args.methods) and args.executor != "sglang_model_runner":
        parser.error("PackLoop and cyclic LoopCache diagnostics require the SGLang ModelRunner")
    if args.prefill_chunk_tokens is not None and (
        matrix is not None or args.executor != "sglang_model_runner" or args.methods != ["loopfill"]
        or args.prefill_chunk_tokens < 1
    ):
        parser.error("Chunked prefill requires standalone LoopFill, ModelRunner and a positive token budget")
    cyclic = {method: cyclic_options(method, args.model, args.draft, args.loopcache_cyclic_profile)
              for method in args.methods if method in CYCLIC_DIAGNOSTICS}
    if cyclic and args.audit_target_logits:
        parser.error("Target logit audit does not currently instrument cyclic LoopCache")
    if not cyclic and args.loopcache_cyclic_profile != "matrix":
        parser.error("--loopcache-cyclic-profile requires a cyclic LoopCache method")
    # Reserve the full cell's arena and coda routes for preflight too; only the
    # executed arms differ. AR itself has no use for PackLoop calibration.
    executed_methods = [] if args.a800_ar_preflight else args.methods
    adaptive = any(method in ADAPTIVE_PACKLOOP for method in executed_methods)
    if adaptive:
        if (args.packloop_calibration is None or
                (args.packloop_width_sweep is None and (args.packloop_narrow_at or 0) < 1) or args.audit_target_logits):
            parser.error("Adaptive PackLoop requires calibration, a positive narrowing threshold and no logit audit")
        if matrix_timing and args.packloop_width_sweep is None:
            parser.error("Formal A800 timing requires a held-out --packloop-width-sweep")
    elif any(x is not None for x in (args.packloop_calibration, args.packloop_narrow_at, args.packloop_width_sweep)):
        parser.error("PackLoop calibration options require an adaptive PackLoop method")
    if huginn and args.executor != "sglang_model_runner":
        parser.error("Huginn requires --executor sglang_model_runner")
    if args.audit_target_logits and args.executor != "sglang_model_runner":
        parser.error("Target logit diagnosis requires the SGLang ModelRunner")
    if min(args.batch, args.tokens, args.repeats, args.cases if args.cases is not None else 1) < 1:
        parser.error("Batch, tokens, cases, and repeats must be positive")
    if len(set(args.methods)) != len(args.methods):
        parser.error("Methods must not be repeated")
    if args.executor == "sglang_model_runner" and args.attention != "sglang_triton":
        parser.error("The SGLang ModelRunner requires its native Triton backend")
    if args.deterministic and args.executor != "sglang_model_runner":
        parser.error("--deterministic requires the SGLang ModelRunner")
    if args.unified_decode_attention and not args.deterministic:
        parser.error("--unified-decode-attention requires --deterministic")
    if args.native_packloop_attention and (
        not args.deterministic or not any(method in PACKLOOP_DIAGNOSTICS for method in args.methods)
    ):
        parser.error("--native-packloop-attention requires --deterministic and a PackLoop method")
    if args.sglang_memory_fraction is not None and (
        args.executor != "sglang_model_runner" or not 0 < args.sglang_memory_fraction < 1
    ):
        parser.error("--sglang-memory-fraction requires the SGLang ModelRunner and a fraction in (0, 1)")
    if args.huginn_compact_kv and not (huginn and args.executor == "sglang_model_runner"):
        parser.error("--huginn-compact-kv requires the Huginn SGLang ModelRunner")
    if args.huginn_share_prompt_kv and (
        not huginn or args.executor != "sglang_model_runner" or not args.deterministic
        or args.workload != "historical" or sampled or args.audit_target_logits or args.prefill_chunk_tokens is not None
    ):
        parser.error("--huginn-share-prompt-kv requires deterministic historical Huginn with greedy full prefill")
    if (args.loopfill_history == "frozen") != (args.loopfill_frozen_reference is not None):
        parser.error("Frozen history requires exactly one --loopfill-frozen-reference")
    if args.loopfill_history == "online" and args.workload == "historical" and args.batch > 1:
        parser.error("Online history cannot be used with concurrent replicas of the same prompt")
    if (min(args.loopfill_nodes, args.loopfill_suffix_budget) < 0 or args.loopfill_topk < 1
            or not 0 <= args.loopfill_scale <= 1):
        parser.error("Invalid LoopFill candidate bounds")
    if args.resume and not args.output.is_file():
        parser.error("--resume requires the interrupted cell's existing output file")
    if not args.resume and args.output.exists():
        parser.error("Choose a new output path")
    path = args.model_root.resolve() / MODELS[args.model]
    manifest = read_json(path / "benchmark_manifest.json")
    if not manifest["weights_verified"]:
        raise ValueError("Weights must have a verified manifest")
    context, seed, reference_job_path, reference_job_id = 2048, 0, None, None
    initial_state = HUGINN_INITIAL_STATE if huginn else None
    if fast:
        records, cases = paired64.load_cases(matrix, args.a800_assets, args.paired64_cohort,
                                              args.model, args.workload, args.batch)
        timing_slots = paired64.frozen_slots(args.mixed64_plan, matrix, args.model, args.workload, args.batch,
                                            records, cases)
        context, seed = paired64.CONTEXT, paired64.SEED
    elif matrix is not None:
        historical, (context, seed) = historical_records(matrix, args.a800_assets, args.model,
                                                         manifest["manifest_sha256"])
        records = historical
        if args.workload == "independent":
            job = verify_reference_job(args.reference, args.model, dtype, args.tokens)
            if (context, seed) != (job["max_context_tokens"], job["seed"]):
                raise ValueError("Expanded reference must match the historical context and seed")
            reference_job_path = args.reference.with_suffix(".job.json")
            records = load_reference(args.reference, args.model, manifest["manifest_sha256"], args.tokens,
                                     initial_state=initial_state, job_id=job["id"])
            verify_expanded_inputs(matrix, job, records, args.model)
            cases = independent_batches(records, historical, matrix["datasets"],
                                        matrix["independent_samples_per_dataset"], args.batch)
        else:
            cases = fixed_batches(records, args.batch, args.workload)
    elif huginn:
        reference_job_path = args.reference.with_suffix(".job.json")
        job = read_json(reference_job_path)
        if (job_digest(job) != job["config_hash"]
                or (job["model"], job["method"], job["mode"], job["dtype"], job["total_depth"])
                != (args.model, "reference", "greedy", dtype, target_depth)):
            raise ValueError("Huginn reference job does not match the requested protocol")
        context, seed = job["max_context_tokens"], job["seed"]
        reference_job_id = job["id"]
    if matrix is None:
        records = load_reference(args.reference, args.model, manifest["manifest_sha256"], args.tokens,
                                 initial_state=initial_state, job_id=reference_job_id)
        cases = fixed_batches(records, args.batch, args.workload)[:args.cases]
    loopfill = dict(indexed=args.loopfill_index == "indexed", nodes=args.loopfill_nodes,
                    topk=args.loopfill_topk, suffix_budget=args.loopfill_suffix_budget,
                    scale=args.loopfill_scale, requery=not args.loopfill_no_requery)
    if args.loopfill_audit_emissions:
        if "loopfill" not in args.methods:
            parser.error("--loopfill-audit-emissions requires LoopFill")
        loopfill["audit_emissions"] = True
    frozen = ()
    frozen_sha = None
    if args.loopfill_frozen_reference is not None:
        holdout = load_reference(args.loopfill_frozen_reference, args.model, manifest["manifest_sha256"], args.tokens,
                                 initial_state=initial_state)
        frozen = frozen_outputs(records, holdout)
        frozen_sha = sha256_file(args.loopfill_frozen_reference)
    if args.loopfill_history == "online" and len({prompt for prompt, _ in records.values()}) != len(records):
        parser.error("Online history requires distinct input prompts")

    def new_history():
        return LoopFillHistory(args.loopfill_history, loopfill["indexed"], frozen)

    histories = [new_history() for _ in range(args.repeats)] if not fast and "loopfill" in args.methods else []
    if any(len(records[key][0]) + args.tokens > context for case in cases for key in case):
        raise ValueError("Input exceeds the fixed benchmark context configuration")

    import torch

    if torch.cuda.device_count() != 1:
        raise ValueError("Pin a single GPU for each pair before running")
    max_rows, capacity = arena_geometry(
        cases, records, batch=args.batch, depth=target_depth, draft=args.draft, tokens=args.tokens, methods=args.methods,
        loopfill_nodes=args.loopfill_nodes, share_prompt_kv=args.huginn_share_prompt_kv,
    )
    backend_manifest = coda_depths = None
    method_settings = method_prefills(args.methods, args.draft, target_depth, args.tokens)
    actual_draft_depths = {method: cfg.draft_depths for method, cfg in method_settings.items()}
    actual_draft_depths.update((method, (cfg["draft_depth"],)) for method, cfg in cyclic.items())
    if huginn:
        from .sglang_huginn import load_sglang_huginn, verify_huginn_backend

        backend_manifest = verify_huginn_backend(
            args.huginn_backend_root, loopspec_commit=git_revision(UPSTREAM["loopspec"]),
            copyloop_commit=git_revision(UPSTREAM["copyloop"]),
        )
        coda_depths = sorted({target_depth} | {d for cfg in method_settings.values() for d in cfg.stored_readout_depths})
        sys.path.insert(0, str(args.huginn_backend_root.resolve()))
        try:
            executor = load_sglang_huginn(path, target_depth, capacity, max_rows,
                                         coda_depths=coda_depths, context=context, seed=seed,
                                         deterministic=args.deterministic,
                                         mem_fraction_static=args.sglang_memory_fraction,
                                         compact_kv=args.huginn_compact_kv,
                                         share_prompt_kv=args.huginn_share_prompt_kv,
                                         unified_decode=args.unified_decode_attention,
                                         native_packloop=args.native_packloop_attention)
        finally:
            sys.path.pop(0)
        backend = "shared_eager_sglang_model_runner"
    elif args.executor == "sglang_model_runner":
        from .sglang_ouro import load_sglang_ouro

        sys.path.insert(0, str(UPSTREAM["loopspec"]))
        try:
            executor = load_sglang_ouro(path, OURO_DEPTH, capacity, max_rows,
                                        deterministic=args.deterministic,
                                        mem_fraction_static=args.sglang_memory_fraction,
                                        unified_decode=args.unified_decode_attention,
                                        native_packloop=args.native_packloop_attention)
        finally:
            sys.path.pop(0)
        backend = "shared_eager_sglang_model_runner"
    else:
        from .ouro import OuroExecutor

        sys.path.insert(0, str(UPSTREAM["wfd"]))
        try:
            from src.recursive_models.ouro_wrapper import OuroWrapper

            wrapper = OuroWrapper.from_pretrained(str(path), dtype=torch.float16, attn_implementation="eager")
        finally:
            sys.path.pop(0)
        executor = OuroExecutor(wrapper.model, OURO_DEPTH, capacity, attention=args.attention, max_rows=max_rows)
        backend = f"shared_eager_{args.attention}"
    if args.audit_target_logits:
        from .logit_audit import TargetLogitAudit

        executor.audit = TargetLogitAudit()
    runtime = Runtime(executor, args.batch, max_rows)
    packloop = packloop_setup = None
    if adaptive:
        from bench.common import decode_json_bytes

        from .packloop_calibrate import engine_identity
        from .packloop_calibration import LAYOUT_SCHEMA, layout_costs
        from .packloop_ragged import RAGGED_AUDIT, load_ragged_costs, ragged_cost_provenance

        calibration = args.packloop_calibration
        calibration_bytes = calibration.read_bytes()
        artifact = decode_json_bytes(calibration, calibration_bytes)
        identity = engine_identity(executor, args.model, manifest["manifest_sha256"], backend_manifest)
        approximation, width_identity = None, identity
        if artifact.get("kind") == RAGGED_AUDIT:
            if not fast or args.mixed64_plan is None or args.packloop_width_sweep is None:
                raise ValueError("Ragged calibration requires mixed64 inputs and an existing same-card width sweep")
            costs = load_ragged_costs(artifact, identity=identity, draft=args.draft, workload=args.workload,
                                      slots=timing_slots, records=records, tokens=args.tokens,
                                      plan_sha=args.mixed64_plan[1], shared_prompt_kv=args.huginn_share_prompt_kv,
                                      allow_approximation=args.approximate_packloop_costs)
            approximation = ragged_cost_provenance(artifact, identity)
            width_identity = artifact["identity"]
            calibration_schema, attention_model = RAGGED_AUDIT, "per_layout_ragged"
        else:
            if args.approximate_packloop_costs:
                raise ValueError("Approximate PackLoop costs require a ragged Huginn B=64 table")
            costs = layout_costs(artifact, identity=identity, depth=target_depth, draft_depth=args.draft,
                                 block=8, require_measured_layouts=matrix is not None)
            lengths = [len(records[key][0]) for case in cases for key in case]
            for layout in costs.values():
                layout.require_coverage(args.batch, min(lengths), max(lengths) + args.tokens - 1, (3, 8))
            calibration_schema = artifact["schema"]
            attention_model = "per_layout" if calibration_schema == LAYOUT_SCHEMA else "legacy_shared_extend"
        narrow_at, sweep_sha = args.packloop_narrow_at, None
        if args.packloop_width_sweep is not None:
            from .packloop_width import verify_width_artifact

            sweep_bytes = args.packloop_width_sweep.read_bytes()
            width_config = matrix if matrix is not None else read_json(CONFIG)
            required_batch = max(width_config["batch_sizes"]) if formal else args.batch
            narrow_at = verify_width_artifact(json.loads(sweep_bytes), width_identity, required_batch, width_config)
            sweep_sha = sha256(sweep_bytes).hexdigest()
        packloop = dict(costs=costs, narrow_at=narrow_at)
        packloop_setup = dict(calibration_sha256=sha256(calibration_bytes).hexdigest(),
                              calibration_schema=calibration_schema, calibration_identity=identity,
                              attention_costs=attention_model,
                              narrow_at=narrow_at, width_sweep_sha256=sweep_sha, narrow_width=3, wide_width=8, block=8,
                              admission_clock="per_layout_cuda_pass",
                              comparison="layouts_select_their_own_schedules")
        if approximation is not None:
            packloop_setup["cost_approximation"] = approximation
    device = torch.cuda.get_device_properties(0)
    setup = dict(model=args.model, model_manifest_sha256=manifest["manifest_sha256"],
                 backend=backend, dtype=dtype, workload=args.workload,
                 batch=args.batch, draft=args.draft, method_draft_depths=actual_draft_depths,
                 method_coda_depths={m: cfg.stored_readout_depths for m, cfg in method_settings.items()}
                 if huginn else None,
                 tokens=args.tokens, repeats=args.repeats,
                 target_depth=target_depth, coda_depths=coda_depths, seed=seed, context=context,
                 arena=dict(mapping_rows=max_rows, logical_kv_slots=capacity,
                            sglang_memory_fraction=args.sglang_memory_fraction,
                            shared_prompt_kv=args.huginn_share_prompt_kv,
                            layout="huginn_role_compact" if args.huginn_compact_kv else "rectangular"),
                 audit_target_logits=args.audit_target_logits, deterministic=args.deterministic,
                 initial_state=initial_state, backend_manifest_sha256=backend_manifest,
                 reference_job_sha256=sha256_file(reference_job_path)
                 if reference_job_path is not None else None,
                 loopfill=dict(**loopfill, draft_depths=(4, 8) if huginn else (1, 2),
                               history=args.loopfill_history, frozen_sha256=frozen_sha),
                 host=socket.gethostname(), gpu=device.name, gpu_uuid=str(getattr(device, "uuid", None)),
                 cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                 git_commit=git_revision(ROOT), reference_sha256=sha256_file(args.reference)
                 if args.reference is not None else None,
                 runtime={pkg: version(pkg) for pkg in ("torch", "triton", "transformers", "sglang")},
                 code_sha256={p.name: sha256_file(p) for p in sorted(Path(__file__).parent.glob("*.py"))})
    if cyclic:
        setup["loopcache_cyclic"] = dict(profile=args.loopcache_cyclic_profile, admission="fixed_active_compaction",
                                         methods=cyclic)
    if args.unified_decode_attention:
        setup["unified_decode_attention"] = True
    if args.native_packloop_attention:
        setup["native_packloop_attention"] = True
    if adaptive:
        setup["packloop_adaptive"] = packloop_setup
    if args.prefill_chunk_tokens is not None:
        setup["prefill_chunk_tokens"] = args.prefill_chunk_tokens
    if sampled:
        setup.update(reference_role="prompt_only", diagnostic="loopfill_sampled_shared_ar",
                     sampling=dict(protocol=SAMPLING_PROTOCOL, temperature=args.loopfill_temperature,
                                   seed=args.loopfill_sampling_seed))
    if matrix is not None:
        setup.update(comparison=matrix["comparison"], matrix_sha256=sha256_file(CONFIG),
                     historical_references=model_spec["references"], canonical=matrix["canonical"],
                     methods=args.methods, cases_sha256=digest(cases), case_count=len(cases))
        if args.workload == "independent":
            setup["cohort_sha256"] = matrix["independent_cohort_sha256"]
    if fast:
        # This artifact has its own acceptance criteria and never enters the legacy coverage audit.
        for key in ("repeats", "historical_references", "reference_sha256", "reference_job_sha256"):
            del setup[key]
        methods = timing_implementations(matrix["speculative_methods"])
        setup.update(mode="single_pass", methods=list(methods), method_implementations=methods,
                     max_timed_cases=paired64.MAX_CASES, timed_cases=len(timing_slots),
                     timing_slots_sha256=digest(timing_slots), warmup_tokens_per_arm=4, correctness_scope="timed_slots",
                     reference_role="same_gpu_sglang_ar", mismatch_witness_schema=paired64.WITNESS_SCHEMA)
        if args.mixed64_plan is not None:
            setup["mixed64_plan_sha256"] = args.mixed64_plan[1]
        header = dict(schema_version=2, kind=paired64.PROTOCOL, setup=setup)

        def measure(reqs, arm):
            return measure_fixed_arm(
                runtime, reqs, None, arm, args.draft, torch.cuda.synchronize,
                torch.cuda.max_memory_allocated, torch.cuda.reset_peak_memory_stats,
                loopfill=loopfill, cyclic=cyclic.get(arm), packloop=packloop, target_depth=target_depth,
                require_full_batch=True, formal=True, shared_ar_only=True,
            )

        with CellCheckpoint(args.output, header, timing_slots, timing=False, resume=args.resume).open() as checkpoint:
            start = checkpoint.completed_cases
            if start < len(timing_slots):
                warm = [Request(f"warmup/{i}", records[key][0], 4) for i, key in enumerate(timing_slots[start])]
                for arm in ("ar", *methods.values()):
                    run_arm(runtime, warm, arm, args.draft, loopfill=loopfill, cyclic=cyclic.get(arm),
                            packloop=packloop, target_depth=target_depth, trace_admissions=False)
                torch.cuda.synchronize()
            for i in range(start, len(timing_slots)):
                row = measure_shared_slot(timing_slots[i], i, methods, records, args.tokens, measure)
                valid = paired64.verify_slot(row, timing_slots[i], records, args.tokens, i, methods,
                                             share_prompt_kv=args.huginn_share_prompt_kv, require_witnesses=True)
                checkpoint.append([row])
                print(f"single-pass {i + 1}/{len(timing_slots)}: {sum(valid.values())}/{len(valid)} matched", flush=True)
            summary = paired64.summarize(checkpoint.rows, timing_slots, records, args.tokens, list(methods),
                                         share_prompt_kv=args.huginn_share_prompt_kv, require_witnesses=True)
            exact = all(result["matched_cases"] == len(timing_slots) for result in summary["methods"].values())
            checkpoint.finish("ok" if exact else "mismatch", summary=summary)
        return 0 if exact else 1
    if verifying:
        setup = acceptance.correctness_setup(setup)
        kind = acceptance.KIND
        if args.a800_ar_preflight:
            kind = "shared_a800_ar_preflight"
            setup.update(mode="ar_preflight", planned_methods=args.methods, methods=executed_methods)
        header = dict(schema_version=acceptance.SCHEMA_VERSION, kind=kind, setup=setup)
        with CellCheckpoint(args.output, header, cases, timing=False, resume=args.resume).open() as checkpoint:
            start = checkpoint.completed_cases
            for i, case in enumerate(cases[start:], start + 1):
                reqs = [Request(f"{key}/{j}", records[key][0], args.tokens) for j, key in enumerate(case)]
                targets = [records[key][1] for key in case]
                checked = dict(samples=case, arms={})
                try:
                    run_correctness_case(
                        runtime, reqs, targets, executed_methods, args.draft, torch.cuda.synchronize, checked,
                        loopfill=loopfill, history=histories[0] if histories else None, cyclic=cyclic,
                        packloop=packloop, target_depth=target_depth,
                    )
                except Exception as error:
                    checkpoint.fail(case=i, arm=checked.get("active_arm"), type=type(error).__name__,
                                    message=str(error))
                    raise
                checkpoint.append([checked])
                failures = [arm for arm, data in checked["arms"].items() if not data["strict_match"]]
                print(f"correctness {i}/{len(cases)} failures={','.join(failures) or '-'}", flush=True)

            counts = {arm: sum(case["arms"][arm]["strict_match"] for case in checkpoint.rows)
                      for arm in ("ar", *executed_methods)}
            exact = all(passed == len(cases) for passed in counts.values())
            checkpoint.finish("ok" if exact else "mismatch", passed_cases_by_arm=counts)
        return 0 if exact else 1

    timed_methods = {method: method for method in args.methods}
    session = nullcontext()
    if formal:
        acceptance.verify_correctness(proof, setup, cases, records)
    if matrix_timing:
        timed_methods = timing_implementations(matrix["speculative_methods"])
        setup.update(methods=list(timed_methods), method_implementations=timed_methods)
        header = dict(schema_version=2, setup=setup)
        if collecting:
            setup["mode"] = "numeric_drift_collection"
            header["kind"] = "shared_a800_numeric_drift_collection"
        else:
            setup.update(mode="formal_paired_timing", correctness_sha256=sha256(proof_bytes).hexdigest())
        session = CellCheckpoint(args.output, header, cases, timing=True, resume=args.resume).open()

    def measure(reqs, targets, method, repeat, history):
        return run_pair(
            runtime, reqs, targets, method, args.draft, repeat, torch.cuda.synchronize,
            torch.cuda.max_memory_allocated, torch.cuda.reset_peak_memory_stats,
            loopfill=loopfill, history=history, cyclic=cyclic.get(method), packloop=packloop, target_depth=target_depth,
            require_full_batch=matrix_timing or method in (*CYCLIC_DIAGNOSTICS, *ADAPTIVE_PACKLOOP),
            formal=matrix_timing, drift_evidence=collecting,
            prefill_chunk_tokens=args.prefill_chunk_tokens,
        )

    with session as checkpoint:
        start = checkpoint.completed_cases if checkpoint is not None else 0
        all_pairs = checkpoint.rows if checkpoint is not None else []
        for case in cases[start:]:
            if sampled:
                reqs = sampled_requests(case, records, args.tokens, args.loopfill_temperature,
                                        args.loopfill_sampling_seed)
                targets = None
            else:
                reqs = [Request(f"{key}/{i}", records[key][0], args.tokens) for i, key in enumerate(case)]
                targets = [records[key][1] for key in case]
            for method in timed_methods.values():
                measure(reqs, targets, method, 0, new_history() if method == "loopfill" else None)
            case_pairs = []
            for repeat in range(args.repeats):
                for label, method in timed_methods.items():
                    record = measure(reqs, targets, method, repeat, histories[repeat] if method == "loopfill" else None)
                    if label != method:
                        record["method"] = label
                        record["arms"][label] = record["arms"].pop(method)
                        record["order"] = [label if arm == method else arm for arm in record["order"]]
                        if collecting:
                            hf = record["drift_evidence"]["hf"]
                            hf[label] = hf.pop(method)
                    pair = dict(samples=case, **record)
                    if checkpoint is not None:
                        case_pairs.append(pair)
                    else:
                        all_pairs.append(pair)
                        write_json(args.output, dict(schema_version=2, status="running", setup=setup, pairs=all_pairs))
                    print(label, case, repeat, "strict=" + str(record["strict_match"]), flush=True)
            if checkpoint is not None:
                checkpoint.append(case_pairs)
        mismatch = formal and not all(pair["strict_match"] for pair in all_pairs)
        status = "mismatch" if mismatch else "ok"
        if checkpoint is not None:
            checkpoint.finish(status)
        else:
            write_json(args.output, dict(schema_version=2, status=status, setup=setup, pairs=all_pairs))
    return 1 if mismatch else 0


if __name__ == "__main__":
    sys.exit(main())
