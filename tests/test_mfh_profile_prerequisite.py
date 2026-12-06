from types import SimpleNamespace
from unittest import TestCase

from bench.recurrent.mfh_native import computed_q1_prerequisite, huginn_profile


class MFHProfilePrerequisiteTests(TestCase):
    def test_published_paper_profile_is_rejected_before_gpu_load(self):
        profile = huginn_profile(paper=True)
        with self.assertRaisesRegex(ValueError, "without ordinary"):
            computed_q1_prerequisite(profile, dict(profile.environment))

    def test_explicit_repair_changes_exactly_one_prerequisite(self):
        profile = huginn_profile(paper=True)
        before = dict(profile.environment)
        environment = dict(before)
        receipt = computed_q1_prerequisite(profile, environment, repair=True)
        key = "LOOPAHEAD_LOOPAHEAD_ORDINARY_Q1_TOPK"
        self.assertEqual(environment, before | {key: "1"})
        self.assertEqual(environment["LOOPAHEAD_Q1_TREE_COMPUTED_LOGITS"], "available")
        self.assertEqual(receipt["changes"], {key: dict(before=None, after="1")})
        self.assertFalse(receipt["exact_author_configuration"])
        self.assertFalse(receipt["upstream_source_modified"])
        self.assertEqual(dict(profile.environment), before)

    def test_existing_q1_readouts_are_not_overwritten(self):
        environment = {"LOOPAHEAD_Q1_TREE_COMPUTED_LOGITS": "available",
                       "LOOPAHEAD_LOOPAHEAD_UPDATE_LEVELS": "q1,final"}
        receipt = computed_q1_prerequisite(SimpleNamespace(tree_nodes=12), environment)
        self.assertEqual(receipt["changes"], {})
        self.assertNotIn("LOOPAHEAD_LOOPAHEAD_ORDINARY_Q1_TOPK", environment)

    def test_repair_does_not_invent_a_disabled_tree(self):
        with self.assertRaisesRegex(ValueError, "without ordinary"):
            computed_q1_prerequisite(SimpleNamespace(tree_nodes=0),
                {"LOOPAHEAD_Q1_TREE_COMPUTED_LOGITS": "available"}, repair=True)
