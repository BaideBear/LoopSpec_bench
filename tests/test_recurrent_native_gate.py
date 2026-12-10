import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

import torch
from torch import nn

from bench.common import ROOT, digest
from bench.recurrent.forest import ForestConfig, ForestController
from bench.recurrent.forest_evaluation import unseal
from bench.recurrent.native_gate import (
    NativeDraftGate, NativeGateForestController, draft_gate_scope, verified_checkpoint_gate,
)
from bench.recurrent.ouro import OuroExecutor
from bench.recurrent.policies import GreedyPipeline, LoopFill
from bench.recurrent.runtime import DeferredDraft, Lane, Readout, Request, Runtime
from bench.recurrent.sglang_ouro import SGLangOuroExecutor
from scripts.probe_forest import ARMS
from test_recurrent_ouro import tiny_ouro, dense_recurrent


class Recorder(OuroExecutor):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.calls, self.retentions, self.head_rows = [], [], []
        self.advancing = False
        self.model.lm_head.register_forward_pre_hook(self.head)

    def head(self, module, args):
        if self.advancing:
            self.head_rows.append(args[0].shape[0])

    def advance(self, batch):
        self.calls.append(tuple(batch))
        self.advancing = True
        try:
            return super().advance(batch)
        finally:
            self.advancing = False

    def retain(self, delta):
        self.retentions.append(delta)
        return super().retain(delta)


class NativeGateTests(TestCase):
    def setUp(self):
        old = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, old)

    def configuration(self):
        _, options, config = ARMS["ouro_readout_unit_fast"]
        return options, ForestConfig(**config)

    def test_frozen_profiles_preserve_all_references_and_only_add_explicit_thresholds(self):
        from scripts.run_ouro_native_gate_controls import ORDER, profiles_for
        study = ROOT/"docs/research/global_speculation_forest/experiments/20261204-frozen64-ouro14-d1-historical"
        for batch in (1, 16, 64):
            cell = unseal(study/f"b{batch}.json.gz")["cell"]
            before = digest(cell)
            profiles = profiles_for(cell)
            self.assertEqual(tuple(profiles), ORDER)
            self.assertEqual(digest(cell), before)
            for name in ORDER[:10]:
                self.assertEqual(digest(profiles[name]), digest(cell["arms"][name]))
            for name, threshold in (("gate0", 0), ("gate01", .1), ("gate05", .5)):
                self.assertEqual(profiles[name]["native_gate_threshold"], threshold)
                self.assertEqual(digest(profiles[name]["config"]), digest(profiles["forest_unit_fast"]["config"]))
                self.assertEqual(profiles[name]["implementation"], "forest_native_gate")

    def execute(self, requests, *, gated, threshold=0, continuous=False):
        model = tiny_ouro()
        gate = nn.Linear(16, 1).double()
        with torch.no_grad():
            gate.weight.zero_()
            gate.bias.zero_()
        options, config = self.configuration()
        cls = NativeGateForestController if gated else ForestController
        controller = cls(4, (1, 2), config=config, loopfill=options)
        executor = Recorder(model, 4, capacity=160)
        adapter = NativeDraftGate(gate, threshold, provenance={"fixture": "explicit CPU-only gate"})
        with torch.inference_mode():
            if gated:
                with draft_gate_scope(executor, adapter):
                    result = Runtime(executor, 2, 8).run(
                        requests, controller.make_policy, batch_policy=controller, continuous=continuous)
            else:
                result = Runtime(executor, 2, 8).run(
                    requests, controller.make_policy, batch_policy=controller, continuous=continuous)
        self.assertFalse(hasattr(executor, "draft_readout_gate"))
        self.assertFalse(executor.sequences)
        self.assertEqual(sorted(executor.free), list(range(160)))
        self.assertTrue(all(w["executed"] == w["committed"]+w["discarded"] and not w["outstanding"]
                            for w in controller.diagnostics()["work"].values()))
        return result, executor, controller, adapter

    def test_all_pass_preserves_every_physical_lane_retention_and_head_row(self):
        for continuous in (False, True):
            requests = [Request("a", (1, 4, 1, 4), 12),
                        Request("b", (8, 2), 9, arrival_tick=3 if continuous else 0)]
            reference = self.execute(requests, gated=False, continuous=continuous)
            actual = self.execute(requests, gated=True, continuous=continuous)
            self.assertEqual(reference[1].calls, actual[1].calls)
            self.assertEqual(reference[1].retentions, actual[1].retentions)
            self.assertEqual(reference[1].head_rows, actual[1].head_rows)
            self.assertEqual({k:r.tokens for k,r in reference[0].requests.items()},
                             {k:r.tokens for k,r in actual[0].requests.items()})
            self.assertGreater(actual[3].eligible, 0)
            self.assertEqual(actual[3].deferred, 0)
            self.assertEqual(reference[2].diagnostics()["work"], actual[2].diagnostics()["work"])

    def test_forced_defer_removes_actual_heads_preserves_r3_target_dense_ar_and_kv(self):
        for continuous in (False, True):
            requests = [Request("a", (1, 4, 1, 4), 12),
                        Request("b", (8, 2), 9, arrival_tick=3 if continuous else 0)]
            result, executor, controller, adapter = self.execute(
                requests, gated=True, threshold=1, continuous=continuous)
            expected = {}
            model = tiny_ouro()
            with torch.inference_mode():
                for request in requests:
                    tokens = []
                    for _ in range(request.max_new_tokens):
                        hidden, _ = dense_recurrent(model, request.prompt+tuple(tokens), 4)
                        tokens.append(int(model.lm_head(hidden[-1][-1]).argmax()))
                    expected[request.request_id] = tuple(tokens)
            self.assertEqual({k:r.tokens for k,r in result.requests.items()}, expected)
            requested = sum(l.readout is not None for lanes in executor.calls for l in lanes)
            self.assertEqual(sum(executor.head_rows), requested-adapter.deferred)
            self.assertEqual(adapter.deferred, adapter.eligible)
            self.assertGreater(adapter.deferred, 0)
            self.assertTrue(any(l.readout == "draft" and l.loop == 2
                                for lanes in executor.calls for l in lanes))
            counts = controller.diagnostics()["native_gate_feedback"]
            self.assertEqual(sum(x["received"] for x in counts.values()), adapter.deferred)

    def test_threshold_equality_native_tuple_output_and_protected_checkpoints(self):
        gate = lambda x: (torch.zeros((len(x), 1), dtype=x.dtype), None)
        lanes = tuple(Lane(("a", i), None, 0, 1, i,
                           "target" if i == 3 else "draft") for i in range(4))
        hidden = torch.zeros((4, 16))
        adapter = NativeDraftGate(gate, .5, provenance={"fixture": True})
        selected, deferred = adapter(hidden, lanes, list(range(4)))
        self.assertEqual(selected, list(range(4)))  # Equal threshold is Extend.
        self.assertFalse(deferred)
        adapter = NativeDraftGate(gate, 1, provenance={"fixture": True})
        selected, deferred = adapter(hidden, lanes, list(range(4)))
        self.assertEqual(selected, [2, 3])
        self.assertEqual(set(deferred), {lanes[0].key, lanes[1].key})
        self.assertTrue(all(isinstance(x, DeferredDraft) for x in deferred.values()))

    def test_regular_policies_explicitly_reject_deferrals_and_no_token_exists(self):
        for cls in (GreedyPipeline, LoopFill):
            policy = cls(Request("a", (1,), 3), 4, (1, 2))
            policy.start(2)
            lanes = policy.plan()
            with self.assertRaisesRegex(ValueError, "explicitly handle deferral"):
                policy.step(lanes, {l.key: DeferredDraft(l.loop+1) for l in lanes})
        value = DeferredDraft(1)
        with self.assertRaises(ValueError):
            _ = value.token
        for depth in (0, 3, 4, True):
            with self.assertRaises(ValueError):
                DeferredDraft(depth)

    def test_checkpoint_mismatch_and_callback_exception_restore(self):
        executor = SimpleNamespace(model=SimpleNamespace(), depth=4)
        with self.assertRaises(ValueError):
            verified_checkpoint_gate(executor)
        previous = object()
        executor.draft_readout_gate = previous
        with self.assertRaisesRegex(RuntimeError, "forced"):
            with draft_gate_scope(executor, object()):
                raise RuntimeError("forced")
        self.assertIs(executor.draft_readout_gate, previous)
        for threshold in (-1, 2, True, float("nan")):
            with self.assertRaises(ValueError):
                NativeDraftGate(None, threshold, provenance={"fixture": True})
        options, config = self.configuration()
        with self.assertRaises(ValueError):
            NativeGateForestController(32, (4, 8), config=config, loopfill=options)

    def test_actual_safetensors_weight_bias_proof_and_missing_or_modified_weight_rejection(self):
        from safetensors.torch import save_file
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            gate = nn.Linear(16, 1).double()
            tensors = {"model.early_exit_gate."+name: value.detach().clone()
                       for name, value in gate.named_parameters()}
            save_file(tensors, root/"model.safetensors")
            manifest = root/"benchmark_manifest.json"
            manifest.write_text(json.dumps(dict(weights_verified=True, fixture=True)))
            executor = SimpleNamespace(depth=4, model=SimpleNamespace(
                recurrent_executor=SimpleNamespace(early_exit_gate=gate)),
                bridge=SimpleNamespace(runner=SimpleNamespace(
                    model_config=SimpleNamespace(model_path=str(root)))))
            actual, proof = verified_checkpoint_gate(executor)
            self.assertIs(actual, gate)
            self.assertTrue(proof["exact_loaded_tensor_match"])
            self.assertEqual(set(proof["tensor_sha256"]), {"weight", "bias"})
            with torch.no_grad():
                gate.weight.add_(1)
            with self.assertRaisesRegex(ValueError, "differs"):
                verified_checkpoint_gate(executor)
            with torch.no_grad():
                gate.weight.copy_(tensors["model.early_exit_gate.weight"])
            manifest.write_text('{"weights_verified": false}')
            with self.assertRaisesRegex(ValueError, "verified model manifest"):
                verified_checkpoint_gate(executor)
            manifest.write_text('{"weights_verified": true}')
            save_file({"model.early_exit_gate.weight": gate.weight.detach()}, root/"model.safetensors")
            with self.assertRaisesRegex(ValueError, "missing"):
                verified_checkpoint_gate(executor)

    def test_nonfinite_scores_rejected_and_target_deferral_rejected_before_progress(self):
        lane = Lane(("a", 0), None, 0, 1, 0, "draft")
        for value in (float("nan"), float("inf"), -float("inf")):
            adapter = NativeDraftGate(lambda x: torch.full((len(x), 1), value), .5,
                                      provenance={"fixture": True})
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                adapter(torch.zeros((1, 16)), (lane,), [0])
        options, config = self.configuration()
        controller = NativeGateForestController(4, (1, 2), config=config, loopfill=options)
        policy = controller.make_policy(Request("a", (1,), 3))
        policy.start(2)
        lanes = policy.plan()
        node = policy.nodes[lanes[0].key]
        before = node.completed
        with self.assertRaisesRegex(ValueError, "target or another checkpoint"):
            policy.step((replace_lane := Lane(lanes[0].key, None, 0, 2, 3, "target"),),
                        {replace_lane.key: DeferredDraft(1)})
        self.assertEqual(node.completed, before)

    def test_real_sglang_advance_omits_deferred_rows_before_post_and_head(self):
        executor = object.__new__(SGLangOuroExecutor)
        executor.device = torch.device("cpu")
        executor.depth, executor.capacity = 4, 256
        executor.sequences, executor._partial_prefills = {}, {}
        executor.free, executor._slot_ids = list(range(255, -1, -1)), list(range(1024))
        executor.audit = executor.pass_timer = None
        executor.make_state = SimpleNamespace
        executor.model = SimpleNamespace(pre_executor=SimpleNamespace(
            embed_tokens=lambda ids: ids[:, None].float()))
        calls, post_rows, head_rows = [], [], []

        def core(lanes, rows, hidden):
            calls.append(tuple(lanes))
            return SimpleNamespace(hidden=hidden+10)

        def post(tokens, positions):
            post_rows.append(len(tokens))
            return SimpleNamespace(positions=positions)

        def readout(state, post):
            head_rows.append(len(state.hidden))
            return nn.functional.one_hot((state.hidden[:, 0].long()+1) % 23, 23).float()*12

        executor.bridge = SimpleNamespace(core_lanes=core, post_only=post, readout=readout)

        def prefill(batch):
            executor._open_prompts(batch)
            return {p.request.request_id: Readout((p.request.prompt[-1]+1) % 23) for p in batch}

        executor.prefill = prefill
        executor.use_tensor_state_bank(False)
        executor.use_frontier_state_cache(False)
        options, config = self.configuration()
        controller = NativeGateForestController(4, (1, 2), config=config, loopfill=options)
        adapter = NativeDraftGate(lambda x: torch.zeros((len(x), 1)), 1, provenance={"fixture": True})
        with draft_gate_scope(executor, adapter):
            result = Runtime(executor, 1, 80).run(
                [Request("a", (1, 4), 9)], controller.make_policy, batch_policy=controller)
        expected_rows = [sum(l.readout is not None and l.loop+1 in (3, 4) for l in lanes)
                         for lanes in calls]
        self.assertEqual(head_rows, [n for n in expected_rows if n])
        self.assertEqual(post_rows, head_rows)
        self.assertGreater(adapter.deferred, 0)
        self.assertEqual(len(result.requests["a"].tokens), 9)
        self.assertFalse(executor.sequences)
        self.assertEqual(sorted(executor.free), list(range(256)))
