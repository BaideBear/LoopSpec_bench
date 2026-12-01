from copy import deepcopy
from math import sqrt
from unittest import TestCase

from bench.common import digest
from scripts.audit_huginn_ragged_calibration import (
    A800, ARMS, BATCH, DRAFTS, HUGINN_DEPTH, LAYOUTS, SHAPES, WIDTHS, verify_plan, verify_report,
)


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
