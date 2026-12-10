from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from bench.common import ROOT, digest, read_json, write_json
from scripts.audit_huginn_b64_surface import audit_surface
from scripts.audit_shared_a800 import A800
from scripts.measure_huginn_packloop_grid import CANDIDATE_KIND, components, cost_deltas, measure_panel, measurement_plan
from scripts.plan_huginn_packloop_holdout import HOLDOUT_KIND


class HuginnB64SurfaceAuditTests(TestCase):
    def setUp(self):
        self.gpu = dict(gpu=6, gpu_uuid="GPU-8c80a093-8254-7eb4-db21-6a1bbe2d5d83", capacity_bytes=200)
        self.identity = dict(model="huginn-3.5b", model_manifest_sha256="model", gpu=A800,
                             gpu_uuid=self.gpu["gpu_uuid"][4:], dtype="torch.bfloat16", deterministic=True,
                             attention_backend="triton", page_size=1, kv_layout="huginn_role_compact",
                             native_packloop_sha256="engine")
        self.args = SimpleNamespace(panel="independent", mixed64_plan=("mixed", "mix"), plan=("plan", "plan-sha"),
                                    holdout_plan=("holdout", "held-sha"), seed=20261125, repeats=3, replays=5,
                                    supplement=[])
        anchors = [dict(key=[0, 1, n, n], active=1, contexts=[n], shared_prompt_length=0,
                        last_loop_paths_sha256=f"paths-{n}") for n in (8, 10, 12)]
        holdout = dict(role="holdout", first_sample="gsm8k:0", case_sha256="case", active=1, phase="quarter",
                       contexts=[9], weights=[dict(key=p["key"], weight=.5) for p in anchors[:2]])
        meta = dict(checkpoint_sha256="model", matrix_sha256="matrix", mixed64_plan_sha256="mix",
                    timing_slots_sha256={"independent": "slots"})
        arena = dict(logical_slots=20, kv_bytes=100, max_context=12)
        held_points = [dict(p, role="anchor") for p in anchors[:2]] + [holdout]
        self.held = dict(kind=HOLDOUT_KIND, batch=64, panels={"independent": dict(arena, points=held_points)}, **meta)
        points = [dict(p, reusable_grid_index=i if i < 2 else None) for i, p in enumerate(anchors)]
        self.plan = dict(kind=CANDIDATE_KIND, holdout_plan_digest=digest(self.held),
                         panels={"independent": dict(arena, points=points)}, **meta)

    def sealed(self, plan, sha, indices):
        panel, batch = measure_panel(plan, self.args.panel)
        work = [(i, panel["grid"][i]) for i in indices]
        head = measurement_plan(plan, panel, batch, self.args.panel, sha, work, commit="rev", source_sha="source",
                                seed=self.args.seed, repeats=self.args.repeats, replays=self.args.replays)
        measured = []
        for index, point in work:
            rows = []
            for i, part in enumerate(components()):
                span = part.end - part.first
                order = ["split", "packed"] if (index + i) % 2 else ["packed", "split"]
                rows.append(dict(**asdict(part), queries=point["active"] * part.width * span, layout_order=order,
                                 seconds={"packed": [span] * 3, "split": [span * 2] * 3},
                                 per_layer_bit_equal=[True] * 4))
            measured.append(dict(index=index, point=point, components=rows, cost_deltas=cost_deltas(rows)))
        return dict(head, gpu=6, gpu_uuid=self.gpu["gpu_uuid"], identity=self.identity, status="ok", measured=measured,
                    peak_allocated_bytes=125, peak_reserved_bytes=150, all_outputs_bit_equal=True, positive_costs=True)

    def test_sealed_chunks_fill_only_the_missing_frozen_knots(self):
        with (TemporaryDirectory(dir=ROOT / "tests") as tmp,
              patch("scripts.audit_huginn_b64_surface.source_digest", return_value="source")):
            held = Path(tmp) / "held.json.gz"
            write_json(held, self.sealed(self.held, "held-sha", [0, 1, 2]))
            self.args.holdout_receipt = ("rev", str(held))
            progress = audit_surface(self.plan, self.held, self.args, self.gpu)
            self.assertEqual((progress["status"], progress["missing_indices"]), ("partial", [2]))
            self.assertTrue(progress["holdout_errors"])
            chunk = Path(tmp) / "chunk.json.gz"
            write_json(chunk, self.sealed(self.plan, "plan-sha", [2]))
            self.args.supplement = [("rev", str(chunk))]
            result = audit_surface(self.plan, self.held, self.args, self.gpu)
            self.assertEqual((result["status"], result["verified_points"]), ("complete", 3))
            self.assertTrue(result["diagnostic_only"])
            self.args.supplement *= 2
            with self.assertRaisesRegex(ValueError, "overlapping"):
                audit_surface(self.plan, self.held, self.args, self.gpu)
            self.args.supplement.pop()
            altered = read_json(chunk)
            altered["identity"]["native_packloop_sha256"] = "another engine"
            write_json(chunk, altered)
            with self.assertRaisesRegex(ValueError, "environments"):
                audit_surface(self.plan, self.held, self.args, self.gpu)
