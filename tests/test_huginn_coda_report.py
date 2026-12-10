from copy import deepcopy
import gzip
import json
from unittest import TestCase

from bench.common import digest
from bench.recurrent.cell_checkpoint import _payload_digest
from scripts.report_huginn_coda_controls import aggregate, verify_speed_group
from scripts.run_huginn_coda_controls import ORDER


def sealed(value):
    return gzip.compress(json.dumps(dict(value, payload_sha256=_payload_digest(value)),
                                    ensure_ascii=False, separators=(",", ":")).encode(), mtime=0)


def fixture():
    base = "repo/results/coda-b1/"
    preflight = dict(profiles={"ar": {},
        "coda_shared": {"config": dict(share_readout_cache=True, readout_depths=[8, 16, 24])},
        "coda_separate": {"config": dict(share_readout_cache=False, readout_depths=[8, 16, 24])}},
        arena=dict(logical_slots=500), samples=[["gsm8k:0"]],
        input_sha256=[[digest([1, 2])]])
    launch = dict(code_commit="source", gpu_uuid="GPU-test", frozen_plan_sha256="frozen")
    binding = dict(kind="huginn-coda-only-original-fixed64-v1", **launch,
        **preflight, target_depth=32, draft=8, tokens=128)
    rid = "slot-00/gsm8k:0/0"
    tokens = [1] * 128
    row = dict(slot=0, samples=["gsm8k:0"], order=list(ORDER), arms={},
               first_shared_ar_difference={a: [None] for a in ORDER[1:]})
    members = {base + "binding.json": json.dumps(dict(binding,
               payload_sha256=_payload_digest(binding)), separators=(",", ":")).encode()}
    for i, arm in enumerate(ORDER):
        timing = dict(output_tokens=128, decoded_tokens=127, batch_seconds=10. - i,
            decode_seconds=7., max_forward_requests=1, recurrent_forwards=127,
            mixed_forwards=0, loop_steps=4064, loop_rows=4064, peak_allocated_bytes=100,
            physical_readout=dict(coda_rows=127, vocabulary_rows=127),
            allocator_placement=dict(slots=500, no_live_requests=True),
            requests=[dict(request_id=rid, input_sha256=digest([1, 2]), output_tokens=128,
                           input_tokens=2, output_sha256=digest(tokens))])
        key = dict(binding_sha256=digest(binding), slot=0, arm=arm,
            request_ids=[rid], input_sha256=preflight["input_sha256"][0], tokens=128)
        members[base + "slot-00/" + arm + ".json.gz"] = sealed(
            dict(key=key, timing=timing, sequences=[tokens]))
        row["arms"][arm] = timing
    members[base + "slot-00/complete.json.gz"] = sealed(dict(binding_sha256=digest(binding), row=row))
    identity = dict(run="huginn-coda-only-fixed64", key="coda-b1", batch=1, slot="slot-00",
                    execution_source="source", frozen_plan_sha256="frozen")
    return dict(identity=identity, sha256="archive"), members, launch, preflight


class CodaReportTests(TestCase):
    def test_recompute_output_witnesses_and_same_run_factor_from_raw_arms(self):
        receipt, members, launch, preflight = fixture()
        group = verify_speed_group(receipt, members, launch, preflight)
        self.assertTrue(group["matched"])
        summary = aggregate([group])[0]
        self.assertFalse(summary["complete"])
        self.assertAlmostEqual(summary["shared_over_separate"], 9 / 8)
        self.assertEqual(summary["completed_groups"], 1)
        self.assertFalse(summary["shared_changes_decode_work"])
        self.assertEqual(summary["work"]["coda_separate"]["inferred_prefill_coda_rows"], 8)
        self.assertEqual(summary["work"]["coda_shared"]["inferred_prefill_coda_rows"], 2)
        self.assertTrue(all(row["shared_over_separate"] is None for row in aggregate([group])[1:]))

    def test_corrupt_raw_tokens_and_source_are_rejected(self):
        receipt, members, launch, preflight = fixture()
        key = "repo/results/coda-b1/slot-00/coda_shared.json.gz"
        packet = json.loads(gzip.decompress(members[key]))
        packet.pop("payload_sha256")
        packet["sequences"][0][10] = 9
        members[key] = sealed(packet)
        with self.assertRaisesRegex(ValueError, "Raw output witness"):
            verify_speed_group(receipt, members, launch, preflight)
        receipt, members, launch, preflight = fixture()
        receipt["identity"]["execution_source"] = "another-run"
        with self.assertRaisesRegex(ValueError, "identity"):
            verify_speed_group(receipt, members, launch, preflight)

    def test_mismatches_are_not_ranked_and_times_are_aggregated_before_ratios(self):
        receipt, members, launch, preflight = fixture()
        first = verify_speed_group(receipt, members, launch, preflight)
        second = deepcopy(first)
        second["slot"] = 1
        for metric in second["metrics"]:
            metric["seconds"] *= 2 if metric["arm"] == "coda_separate" else 3
        s = aggregate([first, second])[0]
        self.assertAlmostEqual(s["shared_over_separate"], (9 + 18) / (8 + 24))
        second["matched"] = False
        s = aggregate([first, second])[0]
        self.assertIsNone(s["shared_over_separate"])
        self.assertTrue(all(value is None for value in s["tokens_per_second"].values()))

    def test_opposite_work_changes_cannot_cancel_into_an_equal_work_claim(self):
        receipt, members, launch, preflight = fixture()
        first = verify_speed_group(receipt, members, launch, preflight)
        second = deepcopy(first)
        second["slot"] = 1
        first["metrics"][2]["loop_rows"] += 1
        second["metrics"][2]["loop_rows"] -= 1
        summary = aggregate([first, second])[0]
        self.assertEqual(summary["work"]["coda_shared"]["loop_rows"],
                         summary["work"]["coda_separate"]["loop_rows"])
        self.assertTrue(summary["shared_changes_decode_work"])
        self.assertEqual(summary["changed_decode_work_groups"], 2)
