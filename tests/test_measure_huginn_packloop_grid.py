import gzip
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from scripts.measure_huginn_packloop_grid import (
    CANDIDATE_KIND, Component, FourBankLayout, attention_rows, components, cost_deltas, heldout_errors, measure_panel,
    selected_points, verified_plan, verify_receipt,
)
from scripts.plan_huginn_packloop_grid import SyntheticShape


class MeasureHuginnPackLoopGridTests(TestCase):
    def measurement_fixture(self):
        uuid = "GPU-deacbfb9-4b41-7164-082e-5cf5961071d8"
        gpu = dict(gpu=4, gpu_uuid=uuid, capacity_bytes=1000)
        plan = dict(status="plan", panel="historical", checkpoint_sha256="model", grid_sha256="plan",
                    kv_bytes=100, repeats=2, requested_indices=[0, 1])
        identity = dict(model="huginn-3.5b", model_manifest_sha256="model", gpu="NVIDIA A800-SXM4-80GB",
                        gpu_uuid=uuid[4:], dtype="torch.bfloat16", attention_backend="triton",
                        page_size=1, deterministic=True, kv_layout="huginn_role_compact",
                        native_packloop_sha256="engine")
        work = [(0, dict(active=1, contexts=[15])), (1, dict(active=2, contexts=[19, 20]))]
        rows = []
        for index, point in work:
            timing = []
            for i, part in enumerate(components()):
                span = part.end - part.first
                order = ("split", "packed") if (index + i) % 2 else ("packed", "split")
                timing.append(dict(**asdict(part), queries=point["active"] * span * part.width, layout_order=order,
                                   seconds={"packed": [span, span], "split": [span * 2, span * 2]},
                                   per_layer_bit_equal=[True] * 4))
            rows.append(dict(index=index, point=deepcopy(point), components=timing, cost_deltas=cost_deltas(timing)))
        receipt = dict(plan, status="ok", gpu=gpu["gpu"], gpu_uuid=uuid, identity=identity, measured=rows,
                       peak_allocated_bytes=450, peak_reserved_bytes=500,
                       all_outputs_bit_equal=True, positive_costs=True)
        return plan, work, receipt, gpu

    def test_receipt_recomputes_costs_and_distinguishes_running_from_complete(self):
        plan, work, receipt, gpu = self.measurement_fixture()
        audit = verify_receipt(plan, work, receipt, **gpu)
        self.assertEqual((audit["status"], audit["measured_points"], audit["requested_points"]), ("ok", 2, 2))
        receipt["measured"].pop()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            verify_receipt(plan, work, receipt, **gpu)
        receipt["status"] = "running"
        audit = verify_receipt(plan, work, receipt, **gpu)
        self.assertEqual((audit["status"], audit["measured_points"], audit["requested_points"]), ("running", 1, 2))

    def test_receipt_rejects_wrong_gpu_altered_points_and_unsubstantiated_costs(self):
        plan, work, receipt, gpu = self.measurement_fixture()
        altered = deepcopy(receipt)
        altered["gpu_uuid"] = "GPU-another"
        with self.assertRaisesRegex(ValueError, "physical GPU"):
            verify_receipt(plan, work, altered, **gpu)
        altered = deepcopy(receipt)
        altered["measured"][0]["point"]["contexts"] = [13]
        with self.assertRaisesRegex(ValueError, "grid order or geometry"):
            verify_receipt(plan, work, altered, **gpu)
        altered = deepcopy(receipt)
        altered["measured"][0]["cost_deltas"][0]["overflow_seconds"] += 1
        with self.assertRaisesRegex(ValueError, "recomputed CUDA timings"):
            verify_receipt(plan, work, altered, **gpu)
        altered = deepcopy(receipt)
        altered["measured"][0]["components"][0]["seconds"]["packed"] = [1.0, float("inf")]
        with self.assertRaisesRegex(ValueError, "Invalid per-layout"):
            verify_receipt(plan, work, altered, **gpu)
        altered = deepcopy(receipt)
        altered["measured"][0]["components"][0]["per_layer_bit_equal"][0] = False
        with self.assertRaisesRegex(ValueError, "Terminal status"):
            verify_receipt(plan, work, altered, **gpu)

    def test_plan_is_bound_to_both_digest_and_recomputed_frozen_geometry(self):
        plan = {"panels": {"independent": {"grid": [{"contexts": (12, 15)}]}}}
        with TemporaryDirectory() as root:
            path = Path(root) / "plan.json.gz"
            raw = gzip.compress(json.dumps(plan).encode())
            path.write_bytes(raw)
            checksum = sha256(raw).hexdigest()
            with patch("scripts.measure_huginn_packloop_grid.build_plan", return_value=plan) as rebuild:
                with self.assertRaisesRegex(ValueError, "digest differs"):
                    verified_plan(path, "bad", "assets", "reference")
                rebuild.assert_not_called()
                self.assertEqual(verified_plan(path, checksum, "assets", "reference"),
                                 json.loads(json.dumps(plan)))
                rebuild.assert_called_once_with("assets", "reference")
                rebuild.return_value = {"panels": {}}
                with self.assertRaisesRegex(ValueError, "frozen inputs"):
                    verified_plan(path, checksum, "assets", "reference")

    def test_candidate_plan_uses_independent_regeneration_and_keeps_absolute_indices(self):
        plan = dict(kind=CANDIDATE_KIND, panels={"historical": dict(logical_slots=100, kv_bytes=200, points=[
            dict(active=1, contexts=[15], shared_prompt_length=12, reusable_grid_index=0),
            dict(active=2, contexts=[14, 18], shared_prompt_length=12, reusable_grid_index=None),
            dict(active=2, contexts=[14, 20], shared_prompt_length=12, reusable_grid_index=None),
        ])})
        with TemporaryDirectory() as root:
            path = Path(root) / "plan.json"
            raw = json.dumps(plan).encode()
            path.write_bytes(raw)
            with patch("scripts.measure_huginn_packloop_grid.build_envelope_plan", return_value=plan) as rebuild:
                checked = verified_plan(path, sha256(raw).hexdigest(), "assets", "reference")
                rebuild.assert_called_once_with("assets", "reference")
        panel, batch = measure_panel(checked, "historical")
        self.assertEqual((batch, panel["logical_slots"], panel["max_context"], panel["kv_bytes"]), (64, 100, 20, 200))
        self.assertEqual([p["logical_slots"] for p in panel["grid"]], [23, 36, 38])
        self.assertEqual([i for i, _ in selected_points(panel["grid"], supplemental=True)], [1, 2])
        self.assertEqual([i for i, _ in selected_points(panel["grid"], supplemental=True, start=2)], [2])
        self.assertEqual([i for i, _ in selected_points(panel["grid"], supplemental=True, smoke=True)], [1, 2])
        with self.assertRaisesRegex(ValueError, "No eligible"):
            selected_points(panel["grid"], supplemental=True, stop=1)
        with self.assertRaisesRegex(ValueError, "No supplemental"):
            selected_points(panel["grid"][:1], supplemental=True)

    def test_smoke_covers_largest_working_set_and_longest_full_batch(self):
        points = [
            dict(active=1, logical_slots=9, contexts=(1,)),
            dict(active=4, logical_slots=61, contexts=(6, 7, 7, 9)),
            dict(active=4, logical_slots=53, contexts=(1, 1, 1, 18)),
            dict(active=4, logical_slots=57, contexts=(1, 6, 8, 10)),
        ]
        self.assertEqual([i for i, _ in selected_points(points, smoke=True)], [0, 1, 2])
        self.assertEqual([i for i, _ in selected_points(points, start=1, stop=3)], [1, 2])
        with self.assertRaisesRegex(ValueError, "either smoke"):
            selected_points(points, smoke=True, stop=2)
        with self.assertRaisesRegex(ValueError, "range"):
            selected_points(points, start=1, stop=1)
        with self.assertRaisesRegex(ValueError, "cost surface plan"):
            selected_points(points, supplemental=True)

    def test_both_layouts_have_identical_query_order_and_causal_visibility(self):
        for shared in (0, 4):
            shape = SyntheticShape((4, 6, 9), shared)
            component = Component(8, 11, 3)
            packed = attention_rows(shape, 64, component, "packed")
            split = attention_rows(shape, 64, component, "split")
            self.assertEqual((len(packed), len(split)), (9, 27))
            self.assertEqual(len({row.request_id for row in split}), 9)
            for index, row in enumerate(packed):
                segment = split[index * 3:index * 3 + 3]
                for i, query in enumerate(segment):
                    self.assertEqual(query.kv_path, row.prefix + row.writes[:i + 1])
                    self.assertEqual(query.position + 1, len(query.kv_path))

    def test_only_recurrent_layers_get_full_disjoint_bank_capacity(self):
        layer = lambda n: SimpleNamespace(layer_id=n)
        roles = dict(pre=[layer(1), layer(3)], recurrent=[layer(n) for n in (9, 2, 8, 13)],
                     post=[layer(5), layer(6)])
        layout = FourBankLayout(32, 16, ())
        self.assertEqual(layout.layer_slots(roles, (1, 2, 3, 5, 6, 8, 9, 13)),
                         (1, 512, 1, 1, 1, 512, 512, 512))

    def test_component_medians_cover_both_drafts_and_widths(self):
        timing = []
        for component in components():
            span = component.end - component.first
            timing.append(dict(first=component.first, end=component.end, width=component.width,
                               seconds={"packed": [span + 1, span, span - 1],
                                        "split": [2 * span, 2 * span, 99]}))
        self.assertEqual(len(timing), 8)
        self.assertEqual(len(cost_deltas(timing)), 8)
        for delta in cost_deltas(timing):
            multiplier = 1 if delta["layout"] == "packed" else 2
            self.assertEqual(delta["overflow_seconds"], multiplier * (32 - delta["draft"]))
            self.assertEqual(delta["wide_seconds"], multiplier * (32 - delta["draft"]))

    def test_holdout_needs_independent_convex_anchors(self):
        held = dict(role="holdout", weights=[dict(key=[1], weight=.25), dict(key=[2], weight=.75)],
                    case_sha256="case", first_sample="gsm8k:0", active=16, phase="quarter")
        work = [(0, dict(role="anchor", key=[1])), (1, dict(role="anchor", key=[2])), (2, held)]
        rows = [dict(cost_deltas=[dict(layout="packed", draft=8, width=3, overflow_seconds=fn, wide_seconds=fw)])
                for fn, fw in ((1, 2), (5, 10), (5, 8))]
        result, = heldout_errors(work, rows)
        self.assertEqual(result["measured_seconds"], [5, 8])
        self.assertEqual(result["estimated_seconds"], [4, 8])
        self.assertAlmostEqual(result["relative_error"][0], .2)
        self.assertEqual(result["pipeline_threshold_seconds"], [12.5, 10])
        self.assertEqual(result["normalized_eoq_threshold"][0], result["normalized_eoq_threshold"][1])
        with self.assertRaisesRegex(ValueError, "convex weights"):
            heldout_errors(work[1:], rows[1:])
        held["weights"][0]["weight"] = .35
        with self.assertRaisesRegex(ValueError, "convex weights"):
            heldout_errors(work, rows)
