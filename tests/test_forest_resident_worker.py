from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from scripts.run_forest_work_queue import ResidentExecutor


class ResidentWorkerTests(TestCase):
    def test_reuses_idle_model_and_discloses_larger_physical_arena(self):
        model = SimpleNamespace(sequences={},capacity=30,free=list(range(30)))
        factory = Mock(return_value=model)
        resident = ResidentExecutor(factory)
        args = SimpleNamespace(assets=Path('/tmp/assets'),model='huginn-3.5b',huginn_backend_root=Path('/tmp/backend'))
        plan = dict(context=2048,seed=42)
        cell = dict(target_depth=32,draft_depths=(4,8,16),share_prompt_kv=False)
        self.assertIs(resident(args,plan,cell,dict(rows=20,logical_slots=30)),model)
        self.assertIs(resident(args,plan,cell,dict(rows=10,logical_slots=15)),model)
        self.assertEqual(factory.call_count,1)
        self.assertTrue(resident.execution['reused_model_and_arena'])
        self.assertEqual(resident.execution['physical_arena']['rows'],20)
        self.assertEqual(resident.execution['requested_arena']['rows'],10)
        model.sequences['live'] = object()
        with self.assertRaisesRegex(ValueError,'KV state'):
            resident(args,plan,cell,dict(rows=10,logical_slots=15))

    def test_different_readouts_or_insufficient_capacity_requires_new_runner(self):
        factory=Mock(side_effect=lambda *a:SimpleNamespace(sequences={},capacity=30,free=list(range(30))))
        resident=ResidentExecutor(factory)
        args=SimpleNamespace(assets=Path('/tmp/assets'),model='huginn-3.5b',huginn_backend_root=None)
        plan=dict(context=2048,seed=42)
        cell=dict(target_depth=32,draft_depths=(4,8),share_prompt_kv=False)
        def clear():resident.executor=None
        with patch.object(resident,'clear',side_effect=clear):
            resident(args,plan,cell,dict(rows=20,logical_slots=30))
            resident(args,plan,dict(cell,draft_depths=(4,8,16)),dict(rows=10,logical_slots=15))
            resident(args,plan,dict(cell,draft_depths=(4,8,16)),dict(rows=40,logical_slots=60))
        self.assertEqual(factory.call_count,3)
        self.assertFalse(resident.execution['reused_model_and_arena'])
