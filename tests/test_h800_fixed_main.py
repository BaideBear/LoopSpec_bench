from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from bench.common import ROOT, digest, read_json
from bench.recurrent.benchmark import policy_for
from bench.recurrent.forest_costs import archived_inputs, bind_costs
from bench.recurrent.matrix import CONFIG
from bench.recurrent.runtime import Request
from scripts.plan_forest_mixed64 import arm_specs
from scripts.run_h800_fixed_main import BASELINES, PANELS, baseline_cell, prepared_inputs


class FixedMainTests(TestCase):
    def test_worker_restores_real_json_manifest_paths_and_hashable_prompts_and_slots(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "input.json"
            path.write_text(json.dumps(dict(records={"r": [[1, 2, 3], None]}, slots=[["r"]])))
            job = dict(input=str(path), input_sha256=sha256(path.read_bytes()).hexdigest())
            _, records, slots = prepared_inputs(job)
            self.assertEqual(records, {"r": ((1, 2, 3), None)})
            self.assertEqual(set(slots), {("r",)})
            path.write_text("{}")
            with self.assertRaisesRegex(ValueError, "bytes changed"):
                prepared_inputs(job)

    def test_final_scope_starts_with_d2_and_excludes_cancelled_ouro(self):
        self.assertEqual(PANELS[:2], (("huginn-3.5b", 2, "independent"),
                                     ("huginn-3.5b", 2, "historical")))
        self.assertEqual(len(PANELS), 7)
        self.assertEqual({(m, d) for m, d, _ in PANELS if m.startswith("ouro")},
                         {("ouro-1.4b", 1)})
        self.assertNotIn(("huginn-3.5b", 8, "independent"), PANELS)

    def test_d2_uses_real_two_and_four_loop_dual_and_preserves_original_presets(self):
        r = Request("r", (1,), 128)
        for draft in (2, 4, 8):
            self.assertEqual(policy_for("loopspec_dual", draft, depth=32)(r).draft_depths,
                             (draft, 2 * draft))
        self.assertEqual(policy_for("loopfill", 2, depth=32)(r).draft_depths, (4, 8))

    def test_d2_capacity_failure_does_not_poison_other_methods_or_mutate_source(self):
        original = dict(model="huginn-3.5b", draft=4, target_depth=32, batch=64,
            share_prompt_kv=False, arms=arm_specs("huginn-3.5b", 4, "load_joint16_quiet_metadata"))
        before = deepcopy(original)
        slots = [["r"] * 64]
        records = {"r": ((1,) * 128, None)}
        full = baseline_cell(original, 2, records, slots, 128)
        small = baseline_cell(original, 2, records, slots, 128, excluded=("loopspec_dual",))
        self.assertGreater(full["arena"]["kv_bytes"], 80 * 1024 ** 3)
        self.assertLess(small["arena"]["kv_bytes"], 80 * 1024 ** 3)
        self.assertEqual(small["batch"], 64)
        self.assertEqual(set(small["arms"]), {"ar", *BASELINES} - {"loopspec_dual"})
        self.assertEqual(small["arena"]["actual_readout_depths"]["loopspec"], (2,))
        self.assertEqual(small["arena"]["stored_readout_depths"], [2, 4, 8, 32])
        self.assertEqual(original, before)

    def test_ouro_h800_cost_transfer_preserves_original_bytes_and_requires_opt_in(self):
        cell = dict(model="ouro-1.4b", draft=1, target_depth=4, workload="historical",
                    batch=1, samples=[["r"]])
        archive = ROOT / "docs/benchmarks/shared_a800_mixed64_20261202/evidence/a800-evidence-2026-12-03.tar.gz"
        values, _ = archived_inputs(archive, cell)
        before = digest(values)
        source = values["calibration"]["identity"]
        identity = dict(source, gpu="NVIDIA H800 PCIe", capability=[9, 0], gpu_uuid="H800")
        options = dict(values=values, identity=identity, cell=cell,
                       records={"r": ((1,) * 16, None)}, tokens=128, matrix=read_json(CONFIG))
        with self.assertRaises(ValueError):
            bind_costs(**options)
        _, receipt = bind_costs(**options, allow_h800_transfer=True)
        self.assertTrue(receipt["scheduling_costs_approximate"])
        self.assertEqual(digest(values), before)
        with self.assertRaises(ValueError):
            bind_costs(**dict(options, identity=dict(identity, dtype="changed")),
                       allow_h800_transfer=True)
