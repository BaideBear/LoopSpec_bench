from copy import deepcopy
from math import sqrt
from unittest import TestCase

from bench.common import digest
from scripts.audit_huginn_ragged_calibration import (
    A800, ARMS, BATCH, DRAFTS, HUGINN_DEPTH, LAYOUTS, PROGRESS_KIND, SHAPES, TAIL_KIND, WIDTHS, separated_interval,
    tail_holdout,
    verify_plan, verify_report,
)
from scripts.plan_huginn_ragged_calibration import progress_shapes, ragged_plan, tail_progress_shapes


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

    def test_reports_decision_boundaries_without_claiming_realized_schedule(self):
        result = verify_report(self.plan, self.report, self.gpu_uuid, include_decision_intervals=True)
        first = result[0]["layouts"]["packed"]["decision_intervals"][0]
        self.assertEqual((first["draft"], first["width"]), (4, 3))
        expected = dict(
            pipeline_pass_seconds=dict(lower=210., upper=420., lower_inclusive=False, upper_inclusive=True,
                                       early_arm="four_bank"),
            eoq_normalized_backlog=dict(lower=sqrt(224.), upper=sqrt(448.), lower_inclusive=True,
                                        upper_inclusive=False, early_arm="four_bank"),
        )
        self.assertEqual(first["paired_intervals"], [expected] * 3)

    def test_equal_costs_have_no_disagreement_interval(self):
        for row in self.report["cases"]:
            for layout in row["layouts"].values():
                for shape in layout["seconds"]:
                    for pair in shape["pairs"]:
                        pair["two_bank"] = pair["four_bank"]
                for group in layout["component_ratios"]:
                    group["medians"] = dict.fromkeys(group["medians"], 1.)
                    group["ratios"] = [dict(group["medians"]) for _ in group["ratios"]]
        result = verify_report(self.plan, self.report, self.gpu_uuid, include_decision_intervals=True)
        first = result[0]["layouts"]["packed"]["decision_intervals"][0]
        self.assertEqual(first["paired_intervals"], [
            dict(pipeline_pass_seconds=None, eoq_normalized_backlog=None)
        ] * 3)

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

    def test_tail_plan_requires_every_requested_occupancy_and_address(self):
        active_counts, names = [38, 61], ["skewed", "last"]
        rows = []
        for row, (_, (case,), records) in zip(self.plan["cases"], self.panels, strict=True):
            plan = ragged_plan([records[k][0] for k in case], 127, 8,
                               share_identical_prompts=row["shared_identical_prompts"])
            for n in active_counts:
                for _, shape in tail_progress_shapes(plan, 8, n):
                    if shape["shape"] in names:
                        rows.append(dict(row, progress=shape, max_context=max(shape["contexts"]),
                                         arena_max_context=row["max_context"]))
        self.plan.update(kind=TAIL_KIND, active_counts=active_counts, progress_shapes=names,
                         arena_max_context=self.plan["max_context"], cases=rows)
        self.verify_plan()
        report = dict(deepcopy(self.plan), status="ok", identity=self.report["identity"],
                      peak_allocated_bytes=self.report["peak_allocated_bytes"])
        for row in report["cases"]:
            row["layouts"] = {name: self.layout() for name in LAYOUTS}
        checked = verify_report(self.plan, report, self.gpu_uuid)
        self.assertEqual([row["active_requests"] for row in checked], [38, 38, 61, 61] * 2)
        saved = deepcopy(self.plan)
        for change, error in (
            (lambda p: p["active_counts"].append(64), "frozen workload"),
            (lambda p: p["cases"].pop(), "Missing planned"),
            (lambda p: p["cases"][0]["progress"]["active_rows"].reverse(), "full-batch shape"),
        ):
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                self.plan = deepcopy(saved)
                change(self.plan)
                self.verify_plan()

    def test_tail_holdout_interpolates_neighbors_but_does_not_hide_interior_error(self):
        rows = []
        for n, factor in ((38, 38), (44, 88), (61, 61), (63, 63)):
            layout = self.layout()
            for shape in layout["seconds"]:
                for pair in shape["pairs"]:
                    for bank in ARMS:
                        pair[bank] *= factor
            rows.append(dict(case="independent/gsm8k:0", progress=dict(shape="last", active_requests=n),
                             layouts={name: layout for name in LAYOUTS}))
        report = dict(kind=TAIL_KIND, status="ok", active_counts=[38, 44, 61, 63], cases=rows)
        results = tail_holdout(report)
        self.assertEqual(len(results), 32)
        held_out = [row for row in results if row["active"] == 44]
        self.assertEqual(len(held_out), 16)
        for row in held_out:
            self.assertEqual(row["brackets"], [38, 61])
            self.assertAlmostEqual(row["fn_relative_error"], .5)
            self.assertAlmostEqual(row["fw_relative_error"], .5)
            self.assertEqual(row["pipeline_pass_seconds"]["early_arm"], "interpolated")
            self.assertEqual(row["eoq_normalized_backlog"]["early_arm"], "interpolated")
            for gate in ("pipeline_pass_seconds", "eoq_normalized_backlog"):
                self.assertEqual(row[f"repeat_separated_{gate}"], row[gate])
        for update in (dict(status="plan"), dict(kind=PROGRESS_KIND), dict(active_counts=[38, 63])):
            with self.subTest(update=update), self.assertRaisesRegex(ValueError, "finished tail report"):
                tail_holdout(dict(report, **update))

    def test_tail_holdout_distinguishes_median_difference_from_repeat_separation(self):
        rows = []
        for n, factors in ((38, (36, 38, 46)), (44, (43, 49, 53)), (61, (52, 61, 69))):
            layout = self.layout()
            for shape in layout["seconds"]:
                for pair, factor in zip(shape["pairs"], factors, strict=True):
                    for bank in ARMS:
                        pair[bank] *= factor
            rows.append(dict(case="independent/gsm8k:0", progress=dict(shape="last", active_requests=n),
                             layouts=dict.fromkeys(LAYOUTS, layout)))
        report = dict(kind=TAIL_KIND, status="ok", active_counts=[38, 44, 61], cases=rows)
        result = tail_holdout(report)[0]
        self.assertEqual(result["repeat_ranges_seconds"]["measured"]["fn"], [43 * 84, 53 * 84])
        self.assertAlmostEqual(result["repeat_ranges_seconds"]["interpolated"]["fn"][0],
                               (36 * 17 + 52 * 6) / 23 * 84)
        self.assertGreater(result["fn_relative_error"], 0)
        self.assertIsNotNone(result["pipeline_pass_seconds"])
        self.assertIsNone(result["repeat_separated_pipeline_pass_seconds"])
        self.assertIsNone(result["repeat_separated_eoq_normalized_backlog"])

    def test_repeat_separation_uses_nearest_edges_and_correct_inequalities(self):
        self.assertEqual(separated_interval((1., 2.), (3., 4.), lower_inclusive=True),
                         dict(lower=2., upper=3., lower_inclusive=True, upper_inclusive=False, early_arm="measured"))
        self.assertEqual(separated_interval((3., 4.), (1., 2.), lower_inclusive=False),
                         dict(lower=2., upper=3., lower_inclusive=False, upper_inclusive=True, early_arm="interpolated"))
        self.assertIsNone(separated_interval((1., 2.), (2., 3.), lower_inclusive=False))
