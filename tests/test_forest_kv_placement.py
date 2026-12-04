from copy import deepcopy
from types import SimpleNamespace
from unittest import TestCase
from scripts.probe_forest import canonical_free_slot_placement
from scripts.audit_forest_probe import audit_allocator_placement


class KVPlacementTests(TestCase):
    def executor(self,**kw):
        return SimpleNamespace(**dict(dict(capacity=4,free=[1,3,0,2],sequences={}),**kw))

    def test_only_free_slot_order_changes_without_reallocating_the_arena(self):
        e=self.executor();original=e.free;e.cache=object();cache=e.cache
        state=canonical_free_slot_placement(e)
        self.assertIs(e.free,original);self.assertIs(e.cache,cache)
        self.assertEqual(e.free,[3,2,1,0]);self.assertNotEqual(state['before_sha256'],state['after_sha256'])
        again=canonical_free_slot_placement(e);self.assertEqual(again['before_sha256'],again['after_sha256'])
        audit_allocator_placement(dict(canonical_free_slots=True,arms={'ar':dict(allocator_placement=state),'candidate':dict(allocator_placement=again)}))

    def test_live_request_leases_and_invalid_free_lists_are_never_reset(self):
        for change in (dict(sequences={'x':object()}),dict(_prompt_leases={'x':object()}),
                       dict(request_coda_groups={'x':object()}),dict(free=[1,1,2,3]),dict(free=[1,2,3]),dict(capacity=True),dict(capacity=2.5),dict(capacity=0)):
            e=self.executor(**change);original=e.free.copy()
            with self.assertRaises(ValueError):canonical_free_slot_placement(e)
            self.assertEqual(e.free,original)

    def test_auditor_requires_matching_canonical_metadata_on_every_arm(self):
        state=canonical_free_slot_placement(self.executor())
        packet=dict(canonical_free_slots=True,arms={'ar':dict(allocator_placement=state)})
        for change in (dict(after_sha256='0'*64),dict(slots=5),dict(no_live_requests=False)):
            bad=deepcopy(packet);bad['arms']['ar']['allocator_placement'].update(change)
            with self.assertRaisesRegex(ValueError,'KV placement'):audit_allocator_placement(bad)
        for bad in (dict(canonical_free_slots=True,arms={'ar':{}}),dict(canonical_free_slots=False,arms=packet['arms'])):
            with self.assertRaisesRegex(ValueError,'KV placement'):audit_allocator_placement(bad)
        audit_allocator_placement(dict(arms={'ar':{}}))
