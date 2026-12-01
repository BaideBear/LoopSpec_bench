from copy import deepcopy
from types import SimpleNamespace
from unittest import TestCase

from bench.recurrent.sampling import SampleDraw
from scripts.audit_specbench_sampler_swap import audit, audit_trace


class SamplerSwapAuditTests(TestCase):
    def setUp(self):
        draw = SimpleNamespace(draw=lambda _: SampleDraw(1.0, .5))
        self.case = SimpleNamespace(request_id="s/0", sampling=draw), (5, 8), 7, "prefix", None
        base = dict(index=1, prefix_sha256="prefix")
        self.shared = dict(base, sample=self.sample(7, 0, 6), hf_token=8, selected_logit=1., hf_token_logit=0.,
                           readout_requests=["s/0", "t/0"], independent_sampler_on_shared_logits=7)
        self.hf = dict(base, temperature=1.0, uniform=.5, original_shared=None, hf_total_mass=10, hf_target_mass=5,
                       hf_logits_intervals=dict(hf_token=self.interval(8, 4, 7),
                                                shared_token=self.interval(7, 1, 4)),
                       shared_sampler_on_replicated_hf_logits={"1": self.sample(8, 4, 7),
                                                               "2": self.sample(8, 4, 7)})

    @staticmethod
    def interval(token, lower, upper):
        return dict(token=token, lower_mass=lower, upper_mass=upper, logit=1.)

    def sample(self, token, lower, upper):
        return dict(self.interval(token, lower, upper), temperature=1., uniform=.5, target_mass=5, total_mass=10)

    def test_swap_distinguishes_logits_origin_and_sampler_sensitivity(self):
        result = audit_trace(self.case, self.shared, self.hf, 2)
        self.assertEqual(result["result"], "follows_logits_source")
        self.assertAlmostEqual(result["shared_upper_distance"], .1)
        self.assertAlmostEqual(result["hf_shared_token_upper_distance"], -.1)
        self.hf["shared_sampler_on_replicated_hf_logits"]["2"] = self.sample(9, 4, 7)
        self.assertEqual(audit_trace(self.case, self.shared, self.hf, 2)["result"], "sampler_sensitive")

    def test_rejects_wrong_prefix_draw_and_excluded_upper_bound(self):
        changes = (
            (dict(self.shared, prefix_sha256="other"), self.hf, "archived prefix"),
            (self.shared, dict(self.hf, uniform=.7), "archived prefix"),
            (dict(self.shared, sample=self.sample(7, 0, 5)), self.hf, "half-open CDF"),
            (dict(self.shared, readout_requests=["s/0", "s/0"]), self.hf, "readout batch"),
            (dict(self.shared, sample=dict(self.shared["sample"], target_mass=2)), self.hf, "archived draw"),
        )
        for shared, hf, reason in changes:
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                audit_trace(self.case, shared, hf, 2)

    def test_receipts_must_match_source_and_remain_diagnostic(self):
        src = {"setup": {"batch": 2}}
        ref = {"setup": {}, "execution": {"batch": 1}}
        common = dict(schema_version=1, status="ok", diagnostic_only=True, shared_report_sha256="source")
        shared = dict(common, kind="specbench_shared_ar_sampling_replay", setup=src["setup"],
                      independent_reference_sha256="ref", traces={"s/0": self.shared})
        hf = dict(common, kind="specbench_hf_sampling_replay", setup=ref["setup"], hf_execution=ref["execution"],
                  hf_reference_sha256="ref", traces={"s/0": self.hf})
        kwargs = dict(source_sha="source", reference_sha="ref")
        verified = audit(src, ref, shared, hf, [self.case], **kwargs)
        self.assertTrue(verified["diagnostic_only"])
        self.assertEqual(verified["archived_kernel_attributions"], 0)
        altered = deepcopy(hf)
        altered["shared_report_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "same source"):
            audit(src, ref, shared, altered, [self.case], **kwargs)
