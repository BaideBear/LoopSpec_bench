from copy import deepcopy
from unittest import TestCase

from bench.common import digest
from scripts.audit_packloop_attention_replay import INPUTS, KIND, audit


class PackLoopAttentionReplayAuditTests(TestCase):
    def setUp(self):
        samples = [f"humaneval:{i}" for i in range(64, 128)]
        self.left, self.right, self.control = (f"{sample}/{i}" for i, sample in enumerate(samples[:3]))
        ar = {f"{sample}/{i}": digest([1, 2, 3, 4, 5, 6]) for i, sample in enumerate(samples)}
        packed = dict(ar, **{rid: digest([1, 2, 7, 4, 5, 6]) for rid in (self.left, self.right)})
        self.outputs = dict(ar=ar, packloop_fixed_split=ar, packloop_fixed_packed=packed)
        self.archive = dict(samples=samples, batch=64, smoke_tokens=6, workload="independent",
                            backend_manifest_sha256="b" * 64, gpu_uuid="original",
                            arms={name: dict(output_sha256=table) for name, table in self.outputs.items()})
        self.archive_sha = digest(self.archive)
        self.plan = dict(kind=KIND, diagnostic_only=True, status="planned", native=False, samples=samples,
                         archive_sha256=self.archive_sha, model_backend_sha256="b" * 64, gpu_uuid="original")
        self.report = dict(self.plan, status="observed", outputs_sha256=deepcopy(self.outputs),
                           archive_matches=dict.fromkeys(self.outputs, True), split_matches_ar=True,
                           differences={rid: dict(index=2, actual=7, expected=3) for rid in (self.left, self.right)},
                           attention_sites=[dict(step=3, layer=4, paths_sha256="a" * 64,
                                                 inputs_sha256=dict.fromkeys(INPUTS, "c" * 64),
                                                 selected=[dict(request_id=self.left, different_elements=1),
                                                           dict(request_id=self.right, different_elements=1)])],
                           replacements=[])

    def check(self):
        return audit(self.archive, self.archive_sha, self.plan, self.report)

    def test_separates_first_token_full_output_and_regressions(self):
        trial = dict(self.outputs["packloop_fixed_packed"])
        trial[self.left] = digest([1, 2, 3, 4, 5, 9])
        trial[self.right] = self.outputs["ar"][self.right]
        trial[self.control] = digest([1, 2, 3, 4, 5, 9])
        self.report["replacements"] = [dict(step=3, layer=4, output_sha256=trial,
                                           restored_at_original_prefix=[self.left, self.right])]
        result = self.check()
        self.assertFalse(result["eligible_for_matrix"])
        [evidence] = result["trials"]
        self.assertEqual(evidence["reported_restorations_at_selected_rows"], [self.left, self.right])
        self.assertEqual(evidence["full_request_restorations"], [self.right])
        self.assertEqual(evidence["introduced_ar_mismatches"], [self.control])
        self.assertFalse(evidence["all_requests_match_ar"])
        self.report["replacements"][0]["output_sha256"] = self.outputs["ar"]
        self.assertTrue(self.check()["trials"][0]["all_requests_match_ar"])

    def test_rejects_wrong_device_and_missing_batch_rows(self):
        self.report["gpu_uuid"] = "different"
        with self.assertRaisesRegex(ValueError, "pinned original"):
            self.check()
        self.report["gpu_uuid"] = self.plan["gpu_uuid"]
        del self.report["outputs_sha256"]["packloop_fixed_packed"][self.control]
        with self.assertRaisesRegex(ValueError, "64 requests"):
            self.check()

    def test_rejects_claimed_restoration_without_changed_output_or_site(self):
        trial = dict(step=3, layer=4, output_sha256=self.outputs["packloop_fixed_packed"],
                     restored_at_original_prefix=[self.left])
        self.report["replacements"] = [trial]
        with self.assertRaisesRegex(ValueError, "contradictory restoration"):
            self.check()
        trial.update(restored_at_original_prefix=[], layer=1)
        with self.assertRaisesRegex(ValueError, "single-site trial"):
            self.check()

    def test_tracks_native_success_separately_from_legacy_archive_mismatch(self):
        self.report["outputs_sha256"]["packloop_fixed_packed"] = self.outputs["ar"]
        self.report["archive_matches"]["packloop_fixed_packed"] = False
        self.report.update(status="archive_not_reproduced", differences=[], attention_sites=[])
        self.assertEqual(self.check()["status"], "archive_not_reproduced")
        self.report.update(native=True, status="packed_matches_shared_ar")
        self.plan["native"] = True
        result = self.check()
        self.assertEqual(result["status"], "packed_matches_shared_ar")
        self.assertFalse(result["archive_matches"]["packloop_fixed_packed"])
        self.assertFalse(result["eligible_for_matrix"])
