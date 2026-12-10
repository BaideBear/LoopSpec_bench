from collections import Counter
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from bench.common import ROOT, digest
from bench.recurrent.benchmark import measure_fixed_arm
from bench.recurrent.forest_evaluation import execute_cell, seal, unseal
from bench.recurrent.runtime import Runtime
from test_recurrent_runtime import OracleExecutor


class ForestEvaluationTests(TestCase):
    def test_loader_receives_frozen_seed_and_context(self):
        from bench.recurrent.sglang_ouro import load_sglang_ouro
        with patch('bench.recurrent.sglang_ouro.load_recurrent_runner', return_value=('runner', 'state')) as load, \
             patch('bench.recurrent.sglang_ouro.SGLangOuroExecutor', return_value='executor'):
            self.assertEqual(load_sglang_ouro('weights', 4, 100, 20, seed=20261125, context=2048), 'executor')
        self.assertEqual(load.call_args.kwargs['seed'], 20261125)
        self.assertEqual(load.call_args.kwargs['context'], 2048)

    def test_resume_keeps_completed_arms_and_records_failed_attempt(self):
        with TemporaryDirectory(dir=ROOT) as tmp:
            root = Path(tmp) / 'cell'
            records = {'a': ((5, 6), None), 'b': ((7, 8), None)}
            slots = [('a', 'b'), ('b', 'a')]
            methods = ['wavefront', 'loopspec']
            calls = Counter()
            runtime = Runtime(OracleExecutor(), 2, 16)
            fail = True
            def measure(reqs, arm):
                nonlocal fail
                calls[arm] += 1
                if arm == 'wavefront' and fail:
                    fail = False
                    raise RuntimeError('CUDA out of memory. Test signal')
                return measure_fixed_arm(runtime, reqs, None, arm, 1, lambda: None, lambda: 0, lambda: None,
                    require_full_batch=True, formal=True, shared_ar_only=True)
            options = dict(directory=root, header={'gpu_uuid': 'gpu6'}, slots=slots, records=records,
                           tokens=4, methods=methods, measure=measure, share_prompt_kv=False)
            with self.assertRaisesRegex(RuntimeError, 'out of memory'):
                execute_cell(**options)
            original = (root / 'slot-00/ar.json.gz').read_bytes()
            failure = unseal(root / 'slot-00/wavefront.attempt-000.json')
            self.assertEqual(failure['failure']['kind'], 'cuda_oom')
            result = execute_cell(**options, resume=True)
            self.assertEqual(calls, dict(ar=2, wavefront=3, loopspec=2))
            self.assertEqual(result['summary']['ar_executions'], 2)
            self.assertEqual(result['status'], 'ok')
            self.assertEqual(len(result['interrupted_attempts']), 1)
            self.assertEqual(original, (root / 'slot-00/ar.json.gz').read_bytes())
            self.assertEqual(result['cases'][1]['order'], list(reversed(result['cases'][0]['order'])))
            with self.assertRaisesRegex(ValueError, 'terminal'):
                execute_cell(**options, resume=True)

    def test_resume_rejects_changed_device_and_tampered_saved_tokens(self):
        with TemporaryDirectory(dir=ROOT) as tmp:
            root = Path(tmp) / 'cell'
            records = {'a': ((5, 6), None)}
            runtime = Runtime(OracleExecutor(), 1, 16)
            def measure(reqs, arm):
                if arm != 'ar': raise RuntimeError('deliberate interrupted arm')
                return measure_fixed_arm(runtime, reqs, None, arm, 1, lambda: None, lambda: 0, lambda: None,
                    require_full_batch=True, formal=True, shared_ar_only=True)
            options = dict(directory=root, header={'gpu_uuid': 'gpu6'}, slots=[('a',)], records=records,
                           tokens=4, methods=['wavefront'], measure=measure, share_prompt_kv=False)
            with self.assertRaises(RuntimeError): execute_cell(**options)
            with self.assertRaisesRegex(ValueError, 'binding'):
                execute_cell(**dict(options, header={'gpu_uuid': 'gpu7'}), resume=True)
            path = root / 'slot-00/ar.json.gz'
            packet = unseal(path)
            packet['sequences'][0][0] += 1
            seal(path, packet)
            with self.assertRaisesRegex(ValueError, 'tokens differ'):
                execute_cell(**options, resume=True)

    def test_mismatch_retains_witness_and_never_exports_false_speedup(self):
        with TemporaryDirectory(dir=ROOT) as tmp:
            records = {'a': ((5, 6), None)}
            runtime = Runtime(OracleExecutor(), 1, 16)
            def measure(reqs, arm):
                stats, ids = measure_fixed_arm(runtime, reqs, None, arm, 1, lambda: None, lambda: 0, lambda: None,
                    require_full_batch=True, formal=True, shared_ar_only=True)
                if arm == 'wavefront':
                    ids = [list(s) for s in ids]
                    ids[0][1] += 1
                    stats['requests'][0]['output_sha256'] = digest(ids[0])
                return stats, ids
            result = execute_cell(Path(tmp)/'cell', {'test': 1}, [('a',)], records, 4, ['wavefront'], measure,
                                  share_prompt_kv=False)
            self.assertEqual(result['status'], 'mismatch')
            self.assertIsNone(result['summary']['methods']['wavefront']['speedup'])
            self.assertEqual(result['cases'][0]['first_shared_ar_difference']['wavefront'], [1])
            self.assertEqual(len(result['cases'][0]['mismatch_witnesses']), 1)

    def test_seal_detects_bytes_changed_without_digest(self):
        with TemporaryDirectory(dir=ROOT) as tmp:
            path = Path(tmp) / 'a.json'
            seal(path, dict(rows={1: 5}, status='started'))
            self.assertEqual(unseal(path)['rows'], {'1': 5})
            path.write_text(path.read_text().replace('started', 'complete'))
            with self.assertRaisesRegex(ValueError, 'checksum'): unseal(path)
