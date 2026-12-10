from copy import deepcopy
from unittest import TestCase

from scripts.publish_forest_groups import publication_key, publication_plan, publication_health


def receipt(cell, slot, time="2026-12-06T00:00:00Z"):
    return dict(identity=dict(run="fixed-main", key=cell, slot=slot),
                sha256=cell + slot, verified_at=time)


class PublicationPriorityTests(TestCase):
    def test_completed_groups_jump_future_inputs_and_keep_their_own_input_dependency(self):
        backlog = [receipt(f"future-{i}", "inputs") for i in range(49)]
        a, b = receipt("b64", "slot-00"), receipt("b32", "slot-00", "2026-12-06T00:01:00Z")
        inputs = [receipt("b64", "inputs"), receipt("b32", "inputs")]
        before = deepcopy(backlog + inputs + [a, b])
        actual = publication_plan(before, {}, 4)
        self.assertEqual([publication_key(r) for r in actual],
                         ["fixed-main/b64/inputs", "fixed-main/b64/slot-00",
                          "fixed-main/b32/inputs", "fixed-main/b32/slot-00"])
        self.assertEqual(before, backlog + inputs + [a, b])

    def test_refresh_after_one_future_input_allows_new_measurement_to_take_priority(self):
        backlog = [receipt(f"future-{i}", "inputs") for i in range(49)]
        first = publication_plan(backlog, {}, 4)
        self.assertEqual(len(first), 1)
        journal = {publication_key(first[0]): dict(sha256=first[0]["sha256"])}
        current = receipt("current", "slot-01")
        plan = publication_plan(backlog + [current], journal, 1)
        self.assertEqual(plan, [current])

    def test_one_receipt_limit_never_publishes_group_before_its_input_and_full_mode_drains(self):
        group, inputs = receipt("b64", "slot-00"), receipt("b64", "inputs")
        self.assertEqual(publication_plan([group, inputs], {}, 1), [inputs])
        journal = {publication_key(inputs): dict(sha256=inputs["sha256"])}
        self.assertEqual(publication_plan([group, inputs], journal, 1), [group])
        self.assertEqual(len(publication_plan([receipt(str(i), "inputs") for i in range(49)], {})), 49)

    def test_changed_published_identity_is_rejected_even_outside_the_current_batch(self):
        original = receipt("last", "inputs")
        journal = {publication_key(original): dict(sha256="changed")}
        with self.assertRaisesRegex(ValueError, "Published identity changed"):
            publication_plan([receipt("first", "slot-00"), original], journal, 1)

    def test_health_counts_timing_groups_separately_from_inputs_and_terminals(self):
        journal = {f"run/b64/{slot}": {} for slot in ("inputs", "slot-00", "slot-01", "terminal")}
        health = publication_health(journal)
        self.assertEqual(health["published_receipts"], 4)
        self.assertEqual(health["published_timing_groups"], 2)
