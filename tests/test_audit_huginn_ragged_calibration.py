from copy import deepcopy
from math import sqrt
from unittest import TestCase

from bench.common import digest
from scripts.audit_huginn_ragged_calibration import (
    A800, ARMS, BATCH, DRAFTS, HUGINN_DEPTH, LAYOUTS, PROGRESS_KIND, SHAPES, WIDTHS, verify_plan, verify_report,
)
from scripts.plan_huginn_ragged_calibration import progress_shapes


class HuginnRaggedReceiptTests(TestCase):
    gpu_uuid = "deacbfb9-4b41-7164-082e-5cf5961071d8"

    def setUp(self):
        cases = [("gsm8k:0",) * BATCH, tuple(f"gsm8k:{i}" for i in range(BATCH))]
        records = {k: ((i,) * (i + 1), ()) for i, k in enumerate(cases[1])}
        self.panels = tuple((panel, [case], records) for panel, case in zip(
            ("historical", "independent"), cases, strict=True,
        ))
        history_slots = 1 + BATCH * 135
        independent_slots = sum(range(1, 65)) + BATCH * 135
        kv_bytes = ((independent_slots * HUGINN_DEPTH + 1) * 4 + 2 * 4) * 55 * 192 * 2
        self.plan = dict(
            kind="huginn_ragged_kv_bank_control", status="plan", diagnostic_only=True, batch=BATCH, arms=ARMS,
            gpu=4, checkpoint_sha256="model", reference_sha256="reference", probe_sha256="probe", repeats=3,
            graph_replays=10, seed=20261125, capacity=independent_slots, max_context=191, mapping_rows=16384,
            kv_bytes=kv_bytes, cases=[
                dict(case="historical/gsm8k:0", case_sha256=digest(cases[0]), prompt_lengths=[1] * BATCH,
                     logical_slots=history_slots, max_context=128, shared_identical_prompts=True),
                dict(case="independent/gsm8k:0", case_sha256=digest(cases[1]), prompt_lengths=list(range(1, 65)),
                     logical_slots=independent_slots, max_context=191, shared_identical_prompts=False),
            ],
        )
        identity = dict(model="huginn-3.5b", model_manifest_sha256="model", gpu=A800, gpu_uuid=self.gpu_uuid,
                        dtype="torch.bfloat16", deterministic=True, attention_backend="triton",
                        kv_layout="huginn_role_compact", page_size=1, native_packloop_sha256="native")
        self.report = dict(deepcopy(self.plan), status="ok", identity=identity, peak_allocated_bytes=kv_bytes + 10)
        for row in self.report["cases"]:
            row["layouts"] = {k: self.layout() for k in LAYOUTS}

    def layout(self):
        seconds = [
            dict(first=lo, end=hi, width=width, pairs=[
                dict(order=list(ARMS) if i % 2 == 0 else list(reversed(ARMS)),
                     four_bank=(hi - lo) * width, two_bank=2 * (hi - lo) * width)
                for i in range(3)
            ]) for lo, hi, width in sorted(SHAPES)
        ]
        ratio = dict(fn_two_over_four=2., fw_two_over_four=2., eoq_two_over_four=sqrt(2.))
        return dict(attention_output_bit_equal=True, seconds=seconds, component_ratios=[
            dict(draft=d, width=w, ratios=[dict(ratio) for _ in range(3)], medians=dict(ratio))
            for d in DRAFTS for w in WIDTHS
        ])

    def verify_plan(self):
        return verify_plan(self.plan, tokens=128, checkpoint="model", reference_sha="reference",
                           panels=self.panels, probe_sha="probe")

    def test_matches_frozen_plan_and_independently_recomputes_complete_report(self):
        self.verify_plan()
        result = verify_report(self.plan, self.report, self.gpu_uuid)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[1]["layouts"]["split"], dict(paired_shapes=8, timing_pairs=24))

    def test_rejects_shortened_input_or_wrong_bank_extent(self):
        self.plan["cases"][1]["prompt_lengths"][-1] -= 1
        with self.assertRaisesRegex(ValueError, "full-batch"):
            self.verify_plan()
        self.plan["cases"][1]["prompt_lengths"][-1] += 1
        self.plan["kv_bytes"] -= 1024
        with self.assertRaisesRegex(ValueError, "memory"):
            self.verify_plan()

    def test_rejects_wrong_card_and_incomplete_repeats(self):
        self.report["identity"]["gpu_uuid"] = "608770c1-ce99-323c-07a5-ab197153dd32"
        with self.assertRaisesRegex(ValueError, "physical GPU"):
            verify_report(self.plan, self.report, self.gpu_uuid)
        self.report["identity"]["gpu_uuid"] = self.gpu_uuid
        self.report["cases"][0]["layouts"]["packed"]["seconds"][0]["pairs"].pop()
        with self.assertRaisesRegex(ValueError, "incomplete timing"):
            verify_report(self.plan, self.report, self.gpu_uuid)

    def test_rejects_manipulated_reductions_and_unverified_equality(self):
        layout = self.report["cases"][0]["layouts"]["split"]
        layout["component_ratios"][0]["medians"]["fn_two_over_four"] = 1.5
        with self.assertRaisesRegex(ValueError, "recomputed"):
            verify_report(self.plan, self.report, self.gpu_uuid)
        layout["attention_output_bit_equal"] = False
        with self.assertRaisesRegex(ValueError, "equal attention"):
            verify_report(self.plan, self.report, self.gpu_uuid)

    def progress_plan(self):
        names = ["start", "skewed"]
        rows = []
        for row, (_, (case,), records) in zip(self.plan["cases"], self.panels, strict=True):
            for shape in progress_shapes([records[k][0] for k in case], 127, 8,
                                         share_identical_prompts=row["shared_identical_prompts"]):
                if shape["shape"] in names:
                    rows.append(dict(row, progress=shape, max_context=max(shape["contexts"]),
                                     arena_max_context=row["max_context"]))
        self.plan.update(kind=PROGRESS_KIND, progress_shapes=names,
                         arena_max_context=self.plan["max_context"], cases=rows)

    def test_progress_plan_and_report_preserve_full_routes_per_case(self):
        self.progress_plan()
        self.verify_plan()
        report = dict(deepcopy(self.plan), status="ok", identity=self.report["identity"],
                      peak_allocated_bytes=self.report["peak_allocated_bytes"])
        for row in report["cases"]:
            row["layouts"] = {name: self.layout() for name in LAYOUTS}
        checked = verify_report(self.plan, report, self.gpu_uuid)
        self.assertEqual([row["progress"] for row in checked], ["start", "skewed"] * 2)
        self.assertEqual([row["route_sha256"] for row in checked],
                         [row["progress"]["route_sha256"] for row in self.plan["cases"]])
        report["cases"][0]["progress"]["route_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "frozen geometry"):
            verify_report(self.plan, report, self.gpu_uuid)

    def test_rejects_missing_duplicate_or_tampered_progress(self):
        self.progress_plan()
        saved = deepcopy(self.plan)
        for error, mutate in (
            ("Missing planned progress", lambda p: p["cases"].pop(0)),
            ("Duplicate frozen case and progress", lambda p: p["cases"].append(p["cases"][0])),
            ("full-batch shape", lambda p: p["cases"][1]["progress"]["generated_by_row"].reverse()),
            ("full-batch shape", lambda p: p["cases"][1]["progress"].update(route_sha256="0" * 64)),
            ("inconsistent reserved context", lambda p: p.update(arena_max_context=190)),
        ):
            with self.subTest(error=error):
                self.plan = deepcopy(saved)
                mutate(self.plan)
                with self.assertRaisesRegex(ValueError, error):
                    self.verify_plan()
