from copy import deepcopy
from types import SimpleNamespace
from unittest import TestCase

import torch

from bench.common import digest
from bench.recurrent.coda_audit import CodaTargetAudit, compare_tensor
from bench.recurrent.forest import ForestConfig, ForestController
from bench.recurrent.policies import GreedyPipeline
from bench.recurrent.runtime import Request, Runtime
from scripts.plan_forest_mixed64 import arm_specs
from scripts.run_huginn_coda_controls import (
    BATCHES, CANDIDATE, ORDER, QUOTAS, common_cell, profiles_for,
)
from test_recurrent_forest_shared_coda import DepthAwareCoda
from test_recurrent_sglang_huginn import HuginnTimelineTests


def cell(batch):
    return dict(model="huginn-3.5b", target_depth=32, draft=8, batch=batch,
                workload="independent", share_prompt_kv=False,
                arms=arm_specs("huginn-3.5b", 8, CANDIDATE))


class CodaControlsTests(TestCase):
    def test_all_original_64_groups_and_one_changed_semantic_factor(self):
        self.assertEqual(sum(QUOTAS), 64)
        for batch, quota in zip(BATCHES, QUOTAS, strict=True):
            original = cell(batch)
            before = digest(original)
            profiles = profiles_for(original)
            self.assertEqual(tuple(profiles), ORDER)
            self.assertEqual(profiles["ar"], original["arms"]["ar"])
            left, right = (deepcopy(profiles[k]) for k in ORDER[1:])
            self.assertFalse(left["config"]["share_readout_cache"])
            self.assertTrue(right["config"]["share_readout_cache"])
            for spec in (left, right):
                spec.pop("alias")
                spec["config"].pop("share_readout_cache")
                self.assertEqual(spec["config"]["allocation"], "independent")
                self.assertEqual(spec["bulk_execution"], "metadata")
            self.assertEqual(left, right)
            records = {str(i): ((1,) * (i + 1), {}) for i in range(quota)}
            slots = [(str(i),) * batch for i in range(quota)]
            actual = common_cell(original, profiles, slots, records)
            self.assertTrue({8, 16, 24, 32} <= set(actual["arena"]["stored_readout_depths"]))
            self.assertEqual(digest(original), before)
            with self.assertRaises(ValueError):
                common_cell(original, profiles, slots[:-1], records)
        with self.assertRaises(ValueError):
            profiles_for(dict(cell(8), workload="historical"))

    def test_numeric_changes_are_measured_without_claiming_kernel_attribution(self):
        result = compare_tensor(torch.tensor([1., 2.]), torch.tensor([1., 2.125]))
        self.assertFalse(result["exact"])
        self.assertEqual(result["max_abs"], .125)
        self.assertFalse(compare_tensor(torch.zeros(2), torch.zeros(3))["comparable"])

    def executor(self):
        test = self

        class Bridge(DepthAwareCoda):
            def coda(self, hidden, *, rows=None, batch=None, logit_indices=None):
                test.assertIsNone(logit_indices)
                return super().coda(hidden, rows=rows, batch=batch)

        bridge = Bridge(self, target=8)
        executor = HuginnTimelineTests.executor(8, 512, (2, 4, 8), bridge)
        executor.model = SimpleNamespace(attention_layers={
            "recurrent": [SimpleNamespace(layer_id=0)], "post": [SimpleNamespace(layer_id=1)]})
        buffers = [(torch.zeros(4097, 1, 1), torch.zeros(4097, 1, 1)) for _ in range(2)]
        bridge.runner = SimpleNamespace(token_to_kv_pool=SimpleNamespace(
            get_kv_buffer=lambda layer: buffers[layer]))
        return executor

    def test_hooks_capture_actual_boundaries_and_all_target_coda_writers(self):
        requests = [Request("a", (2, 3, 1), 9), Request("b", (2, 3), 9)]
        reference = None
        expected = None
        for shared in (None, False, True):
            executor = self.executor()
            positions = {(r.request_id, len(r.prompt) + i) for r in requests for i in (1, 4, 7)}
            audit = CodaTargetAudit(executor, positions if reference is None else reference.witnesses,
                                    reference=reference)
            with audit.attach():
                if shared is None:
                    result = Runtime(executor, 2, 16).run(requests, lambda r: GreedyPipeline(r, 8))
                else:
                    c = ForestController(8, (2, 4), config=ForestConfig(5, prune_nodes=4,
                        allocation="independent", share_readout_cache=shared),
                        loopfill=dict(suffix_budget=0))
                    result = Runtime(executor, 2, 16).run(requests, c.make_policy, batch_policy=c)
            receipt = audit.receipt()
            self.assertTrue(receipt["structural_pass"], receipt)
            self.assertFalse(receipt["kernel_attributed"])
            self.assertEqual(receipt["captured_witnesses"], 6)
            outputs = {k: v.tokens for k, v in result.requests.items()}
            if reference is None:
                reference, expected = audit, outputs
            else:
                self.assertEqual(outputs, expected)
                self.assertTrue(receipt["numerical_exact"])
            self.assertIsNone(executor.audit)

    def test_shallow_writer_is_flagged_even_with_unchanged_output(self):
        e = self.executor()
        request = Request("a", (2, 3), 4)
        audit = CodaTargetAudit(e, {("a", 3)})
        original_core = e.bridge.core_lanes

        def corrupt(lanes, rows, hidden, injected):
            result = original_core(lanes, rows, hidden, injected)
            if any(lane.loop == 7 for lane in lanes):
                first = e.sequences["a"].prefix[0]
                physical = e._slot_ids[e.coda_group[8] * e.capacity + first]
                audit.writers[physical] = ("a", 2)
            return result

        e.bridge.core_lanes = corrupt
        with audit.attach():
            Runtime(e, 1, 1).run([request], lambda r: GreedyPipeline(r, 8))
        self.assertFalse(audit.receipt()["structural_pass"])
        self.assertTrue(audit.receipt()["coda_writer_violations"])
