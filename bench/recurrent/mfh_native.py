"""Qualification helpers for the pinned native MFH implementation.

This is an external single-request control. It is not a shared-batch port.
The initializer adapter and any explicitly declared profile repair are recorded.
"""
from contextlib import contextmanager
from dataclasses import asdict
from hashlib import sha256
import importlib
import inspect
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from bench.common import ROOT

UPSTREAM = ROOT / "third_party/loopahead"
REVISION = "d0b01f7386d3b1856845f5ab41798783db2c27cf"
INITIALIZER = "position_bank_fp32_truncated_then_cast"


def computed_q1_prerequisite(profile, environment, *, repair=False):
    """Expose the pinned profile/constructor conflict before allocating a model.

    The published Raven profile enables computed logits but omits both ways
    the executor enables ordinary Q1 top-k. Repair is an explicit compatibility
    variant, never silently called an unmodified author configuration.
    """
    computed = environment.get("LOOPAHEAD_Q1_TREE_COMPUTED_LOGITS", "off")
    witness = environment.get("LOOPAHEAD_Q1_TREE_CONTEXT_WITNESS", "off")
    levels = set(filter(None, environment.get("LOOPAHEAD_LOOPAHEAD_UPDATE_LEVELS", "").split(",")))
    ordinary = "q1" in levels or environment.get("LOOPAHEAD_LOOPAHEAD_ORDINARY_Q1_TOPK", "0") == "1"
    if computed == "off" and witness == "off" or ordinary:
        return dict(compatible=True, changes={}, repair_requested=repair)
    if profile.tree_nodes <= 0 or not repair:
        raise ValueError("Pinned native profile enables computed Q1 reuse without ordinary Q1 top-k")
    key = "LOOPAHEAD_LOOPAHEAD_ORDINARY_Q1_TOPK"
    before = environment.get(key)
    environment[key] = "1"
    return dict(compatible=True, repair_requested=True,
        changes={key: dict(before=before, after="1")},
        reason="Satisfy the pinned executor's computed-Q1 prerequisite; keep computed reuse enabled.",
        exact_author_configuration=False, upstream_source_modified=False)


def raven_profile_runner_settings(profile, environment):
    """Bind the parallel graph family required by the published causal-wide profile."""
    if environment.get("LOOPAHEAD_RAVEN_ORDINARY_CAUSAL_WIDE", "0") != "1":
        return {}
    if profile.tree_nodes <= 0:
        raise ValueError("Raven causal-wide profile requires an enabled Q1 tree")
    return {"draft_raven_parallel_tree": True}


def raven_joint_graph_prerequisite(environment, *, repair=False):
    """Joint Q1 graphs explicitly require per-node DECODE attention."""
    joint = (environment.get("LOOPAHEAD_RAVEN_JOINT_Q1_CORE", "off") != "off"
             or environment.get("LOOPAHEAD_RAVEN_JOINT_Q1_CAPTURE", "0") == "1")
    key = "LOOPAHEAD_TREE_DECODE_ATTENTION"
    if not joint or environment.get(key, "0") == "1":
        return dict(compatible=True, changes={})
    if not repair:
        raise ValueError("Native Raven joint graph profile requires per-node DECODE attention")
    before = environment.get(key)
    environment[key] = "1"
    return dict(compatible=True, changes={key: dict(before=before, after="1")},
        exact_author_configuration=False, upstream_source_modified=False)


def pre_request_profile_probe(profile, root, *, pre_layers, post_layers):
    """Execute actual native constructor guards, stopping before request/GPU work.

    Mock graph capabilities are explicit expected configuration, not evidence
    that graphs were captured. Actual graph flags are checked after GPU load.
    Call only in an isolated CPU process; imports can inspect CUDA availability.
    """
    from types import SimpleNamespace as NS
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Configuration probe must run in an isolated CPU process")
    profile.apply_environment()
    repair = computed_q1_prerequisite(profile, os.environ, repair=True)
    graph_repair = raven_joint_graph_prerequisite(os.environ, repair=True)
    settings = raven_profile_runner_settings(profile, os.environ)
    module = import_native("loopahead.engine.executor", root)
    pipeline = import_native("loopahead.engine.pipeline", root)
    capacity = int(os.environ.get("LOOPAHEAD_RAVEN_ORDINARY_CAUSAL_ROWS", "64"))
    schedule = pipeline.PipelineSchedule(profile.recurrence, profile.step_size,
        profile.second_depth // profile.step_size, 1, capacity)
    widths = tuple(int(v) for v in os.environ["LOOPAHEAD_Q1_TREE_CAPTURE_WIDTHS"].split(","))
    graph = NS(manages_recurrent_mapping=lambda role: True,
        raven_q1_tree_parallel=settings.get("draft_raven_parallel_tree", False),
        q1_tree_graph_width=lambda n: next(w for w in widths if w >= n),
        q1_tree_graph_widths=widths, state_bank_capacity=schedule.max_rows,
        raven_ordinary_core_k=NS(causal=True))
    runner = NS(pipeline_schedule=schedule, decode_cuda_graph_runner=graph,
        model=NS(spec=NS(family="raven"), attention_layers={
            "pre": list(range(pre_layers)), "post": list(range(post_layers))}))
    graph.model_runner = runner
    original = module.RecurrentRequest

    class ReachedRequest(Exception):
        pass

    def stop(*args, **kwargs):
        raise ReachedRequest()

    module.RecurrentRequest = stop
    reached = False
    try:
        module.LoopAheadExecutor(runner, [1, 2, 3], 128, sampling=None, generator=None,
            draft_ngram=profile.ngram, draft_max_breadth=profile.max_breadth,
            draft_q1_tree_nodes=profile.tree_nodes, draft_q1_tree_depth=profile.tree_depth,
            draft_q1_tree_warmup_tokens=profile.warmup_tokens,
            draft_q1_tree_min_mean_accepted=profile.yield_threshold, should_stop=lambda ids: False)
    except ReachedRequest:
        reached = True
    finally:
        module.RecurrentRequest = original
    if not reached:
        raise ValueError("Native configuration probe did not reach the request boundary")
    return dict(actual_native_pre_request_guards_passed=True, gpu_executions=0,
        mock_graph_capabilities_not_actual_capture=True, repair=repair,
        graph_prerequisite_repair=graph_repair,
        runner_settings=settings, expected_graph_widths=widths)


def source_identity(root=UPSTREAM):
    root = Path(root).resolve()
    manifest_path = ROOT / "configs/mfh_upstream_source.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["revision"] != REVISION:
        raise ValueError("MFH manifest must use the pinned revision")
    git_checkout = (root / ".git").exists()
    if git_checkout:
        revision = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
        if revision != REVISION:
            raise ValueError("MFH source must use the pinned revision")
        if subprocess.check_output(
                ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"], text=True):
            raise ValueError("Native MFH tracked source changed")
    files = {}
    for name, checksum in manifest["files_sha256"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root):
            raise ValueError("MFH source escapes its checkout")
        files[name] = sha256(path.read_bytes()).hexdigest()
        if files[name] != checksum:
            raise ValueError("Native MFH source differs: " + name)
    return dict(repository=manifest["repository"], revision=REVISION,
                tracked_source_unmodified=True, source_mode="git_checkout" if git_checkout else "verified_tree_archive",
                manifest_sha256=sha256(manifest_path.read_bytes()).hexdigest(),
                files_sha256=files)


def import_native(name, root=UPSTREAM):
    root = Path(root).resolve()
    sys.path.insert(0, str(root))
    try:
        module = importlib.import_module(name)
    finally:
        sys.path.pop(0)
    if not Path(module.__file__).resolve().is_relative_to(root):
        raise ValueError("An installed MFH package shadowed the pinned checkout")
    return module


def huginn_profile(*, paper=True, root=UPSTREAM):
    """Use the author's profile and, explicitly, the author's paper overrides."""
    native = import_native("loopahead.config", root)
    profile = native.load_profile("huginn")
    if paper:
        overrides = json.loads((Path(root) / "benchmarks/paper_overrides.json").read_text())["huginn"]
        values = dict(overrides)
        environment = dict(profile.environment)
        environment.update(values.pop("environment", {}))
        profile = profile.override(**values, environment=environment)
    return profile


def bind_common_initializer(pre, *, context, seed):
    """Bind the exact benchmark GPU/CPU draw, dtype order and tensor shape."""
    from bench.huginn_state import state_bank

    if (type(context) is not int or context < 1 or type(seed) is not int
            or seed < 0 or pre.init_std is None or not math.isfinite(pre.init_std)
            or not math.isfinite(pre.embed_scale)):
        raise ValueError("Common Huginn initialization needs a finite recurrent initializer and fixed context/seed")
    weight = pre.embed_tokens.weight
    bank = state_bank(context, pre.embed_tokens.embedding_dim, pre.init_std,
                      pre.embed_scale, seed, weight.device, weight.dtype)[0]
    # This is already a registered, nonpersistent upstream buffer. Binding
    # before ModelRunner constructs CUDA graphs keeps replay pointers valid.
    pre.initial_hidden_by_position = bank
    pre.initial_state_seed = seed
    return bank


@contextmanager
def common_initializer(pre_class, *, context, seed, receipts=None):
    """Adapt target initialization before upstream graph construction."""
    original = pre_class.__init__

    def initialize(pre, *args, **kwargs):
        # Avoid the upstream CPU/embedding-dtype draw. It differs from the
        # benchmark device/FP32 draw even when both have the same seed.
        options = dict(kwargs, initial_state_seed=None)
        original(pre, *args, **options)
        bank = bind_common_initializer(pre, context=context, seed=seed)
        if receipts is not None:
            receipts.append(dict(recipe=INITIALIZER, seed=seed, context=context,
                shape=list(bank.shape), dtype=str(bank.dtype), device=str(bank.device),
                source_device_draw=True, fp32_draw_then_scale_then_cast=True,
                adapted_from_upstream=True, bound_before_cuda_graph_capture=True))

    pre_class.__init__ = initialize
    try:
        yield
    finally:
        pre_class.__init__ = original


def profile_record(profile, *, paper):
    return dict(profile=asdict(profile), paper_overrides_applied=paper,
                external_request_batch=1, shared_batch_port=False,
                new_cost_calibration=False,
                target_initializer_adapter=INITIALIZER,
                performance_scope="External native qualification only; no shared-batch SOTA claim")


def generation_options(runner, generate):
    """Forward the native runner settings exactly as the upstream scheduler."""
    parameters = inspect.signature(generate).parameters
    required = ("draft_ngram", "draft_max_breadth", "draft_q1_tree_nodes",
                "draft_q1_tree_depth", "draft_q1_tree_warmup_tokens")
    if any(not hasattr(runner, name) for name in required):
        raise ValueError("Native MFH runner is missing its configured decoding settings")
    return {name: getattr(runner, name) for name in parameters
            if name not in ("runner", "prompt_ids", "max_new_tokens", "sampling",
                            "generator", "should_stop") and hasattr(runner, name)}
