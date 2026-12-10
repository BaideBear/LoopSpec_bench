from copy import deepcopy
from unittest import TestCase
import torch

from bench.common import digest
from bench.recurrent.forest import ForestConfig, ForestController
from bench.recurrent.runtime import Prefill, Request, Runtime
from scripts.plan_forest_mixed64 import arm_specs
from scripts.run_huginn_attribution_controls import (
    CANDIDATE, FACTORS, ORDER, common_geometry, profiles_for,
)
from test_recurrent_quiet import work
from test_recurrent_quiet_execution import PhysicalBridge
import test_recurrent_sglang_huginn as huginn_tests


def cell(batch=8, workload="historical"):
    return dict(model="huginn-3.5b", target_depth=32, draft=8, batch=batch,
                workload=workload, share_prompt_kv=workload == "historical",
                arms=arm_specs("huginn-3.5b", 8, CANDIDATE))


class HuginnAttributionTests(TestCase):
    def test_only_predeclared_factors_change_and_original_candidate_is_preserved(self):
        for batch in (1, 8, 64):
            for workload in ("historical", "independent"):
                c = cell(batch, workload)
                before = digest(c)
                profiles = profiles_for(c)
                self.assertEqual(tuple(profiles), ORDER)
                self.assertEqual(digest(c), before)
                self.assertEqual(profiles["ar"], c["arms"]["ar"])
                original = c["arms"]["forest"]
                for cache, execution, allocation in FACTORS:
                    p = deepcopy(profiles[f"{cache}_{execution}_{allocation}"])
                    self.assertEqual(p["config"]["share_readout_cache"], cache == "shared")
                    self.assertEqual(p["config"]["allocation"], allocation)
                    self.assertEqual(p["quiet_window"], 8 if execution == "metadata" else 1)
                    self.assertEqual(p["bulk_execution"], "metadata" if execution == "metadata" else None)
                    for field in ("share_readout_cache", "allocation"):
                        p["config"][field] = original["config"][field]
                    for field in ("alias", "quiet_window", "bulk_execution"):
                        p[field] = original[field]
                    self.assertEqual(p, original)
                    controller = ForestController(32, (8, 16, 24),
                        config=ForestConfig(**profiles[f"{cache}_{execution}_{allocation}"]["config"]),
                        loopfill=original["loopfill"])
                    prefill = Prefill.for_policy(controller.make_policy(Request("x", (1, 2), 8)))
                    self.assertEqual(prefill.stored_readout_depths,
                                     (32,) if cache == "shared" else (8, 16, 24, 32))

    def test_actual_slot_arena_includes_all_coda_banks_and_preserves_prompt_sharing(self):
        records = {0: ((1, 2, 3), {})}
        for workload in ("historical", "independent"):
            c = cell(64, workload)
            geometry = common_geometry(c, profiles_for(c), [(0,) * 64], records)
            self.assertEqual(geometry["stored_readout_depths"], (4, 8, 16, 24, 32))
            self.assertGreaterEqual(geometry["rows"], 64 * 17)
            self.assertTrue(c["share_prompt_kv"] == (workload == "historical"))

    def test_quiet_metadata_preserves_physical_work_for_each_semantic_policy(self):
        # Real Huginn executor boundary with a traceable CPU physical bridge.
        # Coda routing may differ across cache policies; only the host
        # execution factor is required to preserve every physical call.
        for batch in (1, 8, 9):
            profiles = profiles_for(cell(1 if batch == 1 else 8))
            requests = [Request(str(i), (2, 3, 1, 2 + i % 3), 9) for i in range(batch)]
            for cache in ("separate", "shared"):
                for allocation in ("global", "independent"):
                    runs = []
                    for execution in ("plain", "metadata"):
                        spec = profiles[f"{cache}_{execution}_{allocation}"]
                        bridge = PhysicalBridge(self, capacity=4096)
                        bridge.native.mapping = torch.full((256, 128), -1, dtype=torch.int32)
                        bridge.native.row_ids = torch.arange(256, dtype=torch.int64)
                        executor = huginn_tests.HuginnTimelineTests.executor(
                            32, 4096, (8, 16, 24, 32), bridge)
                        executor.use_quiet_execution(spec["bulk_execution"])
                        controller = ForestController(32, (8, 16, 24),
                            config=ForestConfig(**spec["config"]), loopfill=spec["loopfill"])
                        result = Runtime(executor, batch, 17 * batch,
                            quiet_window=spec["quiet_window"]).run(
                                requests, controller.make_policy, batch_policy=controller)
                        runs.append((work(result), bridge.core_trace, bridge.coda_decode,
                                     controller.diagnostics()["work"]))
                        self.assertFalse(executor.sequences or executor.request_coda_groups)
                        self.assertEqual(sorted(executor.free), list(range(4096)))
                    self.assertEqual(runs[0], runs[1], (batch, cache, allocation))

    def test_unsupported_inputs_reject_before_gpu(self):
        for changes in (dict(model="ouro-1.4b"), dict(draft=4), dict(batch=16),
                        dict(workload="new-unfrozen-input")):
            with self.assertRaises(ValueError):
                profiles_for(dict(cell(), **changes))
        changed = cell()
        changed["arms"]["forest"]["alias"] = "another_candidate"
        with self.assertRaises(ValueError):
            profiles_for(changed)
