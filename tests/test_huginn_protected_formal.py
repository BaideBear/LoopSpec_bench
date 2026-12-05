from copy import deepcopy
from unittest import TestCase

from bench.common import digest
from bench.recurrent.benchmark import run_arm
from bench.recurrent.policies import GreedyPipeline
from bench.recurrent.runtime import Request, Runtime
from scripts.plan_forest_mixed64 import BASELINES, arm_specs
from scripts.run_forest_mixed64 import arm_options, protected_execution_cell
from test_recurrent_forest import prediction
from test_recurrent_runtime import OracleExecutor


class ProtectedFormalTests(TestCase):
    @staticmethod
    def cell():
        return dict(model='huginn-3.5b', draft=8, target_depth=32, batch=64,
            workload='independent', samples=[['unchanged']],
            arena=dict(rows=3264, logical_slots=4096),
            arms=arm_specs('huginn-3.5b', 8, 'load_single16_middle12_copy8_quiet_metadata'))

    def test_derivation_preserves_inputs_original_and_all_nine_baselines(self):
        original = self.cell()
        before = deepcopy(original)
        derived = protected_execution_cell(original, 64)
        self.assertEqual(original, before)
        for name in ('ar', *BASELINES):
            self.assertEqual(derived['arms'][name], original['arms'][name])
        for key in original.keys() - {'arms'}:
            self.assertEqual(derived[key], original[key])
        self.assertEqual(derived['execution_derivation']['original_cell_sha256'], digest(original))
        candidate = deepcopy(derived['arms']['forest'])
        stage = candidate.pop('stage_budget')
        self.assertEqual(stage, dict(rows_per_request=3, allocation='independent',
                                    priority='protected', min_active=64, selection_backend='direct'))
        candidate.update(alias='same_residency_full', implementation='forest')
        self.assertEqual(candidate, derived['arms']['forest_full'])
        for model in ('ouro-1.4b', 'ouro-2.6b'):
            with self.assertRaises(ValueError):
                protected_execution_cell(dict(original, model=model), 64)
        with self.assertRaises(ValueError):
            protected_execution_cell(original, 32)

    def test_candidate_options_reach_real_runtime_with_active_threshold_and_exact_fallback(self):
        cell = protected_execution_cell(self.cell(), 64)
        requests = [Request(str(i), (1, 3, i % 5 + 1), 9 + i % 3) for i in range(64)]
        expected = Runtime(OracleExecutor(prediction), 64, 3264).run(
            requests, lambda r: GreedyPipeline(r, 32))
        outputs, traces = [], []
        for quiet in (1, 8):
            spec = cell['arms']['forest']
            executor = OracleExecutor(prediction)
            result, diagnostics = run_arm(Runtime(executor, 64, 3264, quiet_window=quiet),
                requests, spec['implementation'], 8, **arm_options(cell, spec, None))
            self.assertEqual({k: r.tokens for k, r in result.requests.items()},
                             {k: r.tokens for k, r in expected.requests.items()})
            counts = diagnostics['forest']['stage_budget']['counters']
            self.assertGreater(counts['enabled_steps'], 0)
            self.assertLess(counts['enabled_steps'], diagnostics['forest']['steps'])
            self.assertGreater(counts['protected_rows_at_decisions'], 0)
            outputs.append(diagnostics['forest']['work'])
            traces.append(executor.batches)
            self.assertFalse(executor.nodes or executor.prompts)
        self.assertEqual(outputs[0], outputs[1])
        self.assertEqual(traces[0], traces[1])

    def test_below_64_keeps_full_control_decisions(self):
        cell = protected_execution_cell(self.cell(), 64)
        requests = [Request(str(i), (1, i + 1, 3), 13) for i in range(3)]
        recorded = []
        for name in ('forest_full', 'forest'):
            spec = cell['arms'][name]
            executor = OracleExecutor(prediction)
            result, diagnostics = run_arm(Runtime(executor, 3, 153, quiet_window=8),
                requests, spec['implementation'], 8, **arm_options(cell, spec, None))
            if name == 'forest':
                self.assertEqual(diagnostics['forest']['stage_budget']['counters']['enabled_steps'], 0)
            recorded.append(({k: r.tokens for k, r in result.requests.items()},
                             executor.batches, diagnostics['forest']['work']))
        self.assertEqual(recorded[0], recorded[1])
