from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from bench.common import ROOT, digest, read_json, write_json
from bench.recurrent import paired64
from bench.recurrent.matrix import CONFIG, sha256_file
from scripts import plan_shared_a800_capacity as planner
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

    def test_single_pass_budgets_the_full_panel_without_loading_hf_outputs(self):
        model = "huginn-3.5b"
        config = self.config | dict(models={model: self.config["models"][model]}, batch_sizes=[1, 64])
        datasets = config["datasets"]
        candidates = [(f"{dataset}:{i}",) for dataset in datasets for i in range(128)]
        selected = paired64.execution_slots(candidates, datasets)
        (omitted,) = next(case for case in candidates if case not in selected and not case[0].endswith(":0"))
        rows = []
        for i, (key,) in enumerate(candidates):
            dataset, index = key.split(":")
            tokens = [i] * (491 if key == omitted else 26)
            rows.append(dict(id=key, dataset=dataset, index=int(index), input_ids_by_model={model: tokens},
                             input_sha256_by_model={model: digest(tokens)}))

        with TemporaryDirectory(dir=ROOT) as tmp:
            assets = Path(tmp)
            checkpoint = assets / "models" / "Huginn-3.5B"
            canonical, cohort = assets / "historical.json", assets / "expanded.json"
            write_json(checkpoint / "benchmark_manifest.json", dict(weights_verified=True, manifest_sha256="weights"))
            write_json(checkpoint / "config.json", self.huginn)
            write_json(canonical, dict(records=[row for row in rows if row["index"] == 0]))
            write_json(cohort, dict(records=rows))
            config.update(canonical=dict(path=canonical.name, sha256=sha256_file(canonical)),
                          independent_cohort_sha256=sha256_file(cohort))
            with (patch.object(planner, "load_reference", side_effect=AssertionError("no HF outputs")),
                  patch.object(planner, "git_revision", return_value="test-commit")):
                report = planner.build_single_pass_plan(config, assets, cohort, self.capacity)
                self.assertEqual(report["inputs"], {str(p): sha256_file(p) for p in (canonical, cohort)})
                write_json(cohort, dict(records=rows[:-1]))
                with self.assertRaisesRegex(ValueError, "digest differs"):
                    planner.build_single_pass_plan(config, assets, cohort, self.capacity)

        self.assertEqual(report["protocol"], paired64.PROTOCOL)
        self.assertTrue(report["diagnostic_only"])
        cells = {(r["workload"], r["batch"], r["draft"]): r for r in report["cells"]}
        self.assertEqual(len(cells), 8)
        low = cells["independent", 1, 8]
        self.assertEqual((low["cases"], low["timed_cases"], low["timed_schedule_sha256"]),
                         (384, 64, digest(selected)))
        self.assertGreater(low["runtime"]["logical_slots"], 491)
        self.assertEqual((low["generate_with_saved_width"]["context"], cells["independent", 64, 4]["timed_cases"]),
                         (618, 6))
        historical = cells["historical", 64, 8]
        self.assertEqual(historical["timed_cases"], 3)
        self.assertEqual(historical["runtime"]["logical_slots"]
                         - historical["runtime_with_prompt_kv_sharing"]["logical_slots"], 63 * 26)
        self.assertNotIn("runtime_with_prompt_kv_sharing", low)
