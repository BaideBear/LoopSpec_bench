from unittest import TestCase

from bench.common import read_json
from bench.recurrent.matrix import CONFIG
from scripts.plan_shared_a800_capacity import cell_budget, physical_layout


class CapacityPlanTests(TestCase):
    config = read_json(CONFIG)
    ouro = dict(num_hidden_layers=48, num_key_value_heads=16, head_dim=128)
    huginn = dict(n_layers_in_prelude=2, n_layers_in_recurrent_block=4, n_layers_in_coda=2,
                  num_key_value_heads=55, head_dim=96)
    capacity = 80 * 2**30

    def test_rectangular_lease_and_calibration_budgets_differ(self):
        records = {"task": ((1,) * 418, ())}
        request = dict(model="ouro-2.6b", workload="historical", batch=64, draft=1)
        report = cell_budget(request, self.config, self.ouro, [("task",) * 64], records, self.capacity)
        run = report["runtime"]
        bounded = report["generate_with_saved_width"]
        full = report["generate_without_saved_width"]
        self.assertEqual((run["mapping_rows"], run["logical_slots"], run["physical_slot_domain"]),
                         (3136, 38080, 152320))
        self.assertEqual(run["kv_bytes"], (152320 + 1) * 48 * 16 * 128 * 4)
        self.assertEqual((bounded["batch"], bounded["context"], bounded["physical_slot_domain"]),
                         (64, 545, 141568))
        self.assertFalse(bounded["kv_fills_or_exceeds_device"])
        self.assertTrue(full["kv_fills_or_exceeds_device"])

    def test_compact_model_counts_codas_and_prompt_sharing_only_where_enabled(self):
        sample = ("task",) * 64
        records = {"task": ((1,) * 448, ())}
        request = dict(model="huginn-3.5b", workload="historical", batch=64, draft=8)
        historical = cell_budget(request, self.config, self.huginn, [sample], records, self.capacity)
        independent = cell_budget(dict(request, workload="independent"), self.config,
                                  self.huginn, [sample], records, self.capacity)
        self.assertTrue(historical["runtime"]["shared_prompt_kv"])
        self.assertFalse(independent["runtime"]["shared_prompt_kv"])
        self.assertEqual(independent["runtime"]["logical_slots"] - historical["runtime"]["logical_slots"], 63 * 448)
        self.assertGreater(len(historical["runtime"]["coda_depths"]), 1)
        self.assertFalse(historical["runtime"]["kv_fills_or_exceeds_device"])
        self.assertTrue(historical["generate_with_saved_width"]["kv_fills_or_exceeds_device"])
        self.assertEqual(historical["generate_with_saved_width"], independent["generate_with_saved_width"])

    def test_physical_layout_includes_dummy_pages_and_deduplicates_codas(self):
        shape = dict(num_key_value_heads=1, head_dim=1)
        actual = physical_layout(shape, (2, 4, 2), depth=4, slots=2, compact_codas=(1, 1, 4))
        self.assertEqual(actual, dict(logical_slots=2, physical_slot_domain=8, kv_bytes=(2*3 + 4*9 + 2*5)*4))
