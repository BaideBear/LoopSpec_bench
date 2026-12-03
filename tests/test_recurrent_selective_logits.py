from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

from bench.recurrent.sglang_selective_logits import SelectiveDecodeLogits
from bench.recurrent.forest import ForestConfig, ForestController
from bench.recurrent.runtime import Request, Runtime
import test_recurrent_sglang_huginn as huginn_tests


class NativeLogits(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.rows = []

    def forward(self, ids, hidden, head, metadata):
        self.rows.append(len(hidden))
        return SimpleNamespace(next_token_logits=hidden @ head)


class SelectiveLogitsTests(TestCase):
    def test_selected_logits_preserve_values_order_and_skip_empty_head(self):
        native = NativeLogits(); adapter = SelectiveDecodeLogits(native)
        hidden = torch.arange(12, dtype=torch.float32).reshape(4, 3)
        head = torch.arange(15, dtype=torch.float32).reshape(3, 5)
        ids = torch.arange(4)
        mode = SimpleNamespace(is_decode=lambda: True)
        stubs = {'sglang.srt.layers.logits_processor': SimpleNamespace(
                     LogitsMetadata=SimpleNamespace, LogitsProcessorOutput=SimpleNamespace),
                 'sglang.srt.model_executor.forward_batch_info': SimpleNamespace(
                     CaptureHiddenMode=SimpleNamespace(NULL='null'))}
        with patch.dict('sys.modules', stubs):
            for selected in ((2, 0), (0, 1, 2, 3), (), None):
                batch = SimpleNamespace(forward_mode=mode,
                    capture_hidden_mode='null', return_logprob=False,
                    next_token_logits_buffer=None, global_num_tokens_gpu=None)
                with adapter.select_rows(selected):
                    result = adapter(ids, hidden, head, batch).next_token_logits
                if selected == ():
                    self.assertIsNone(result)
                else:
                    reference = hidden @ head
                    if selected is not None: reference = reference[list(selected)]
                    self.assertTrue(torch.equal(result, reference))
        self.assertEqual(native.rows, [2, 4, 4])
        self.assertIsNone(adapter.indices)
        with self.assertRaisesRegex(ValueError, 'nested'):
            with adapter.select_rows((0,)):
                with adapter.select_rows((1,)): pass
        self.assertIsNone(adapter.indices)

    def test_invalid_indices_and_nonlocal_metadata_are_rejected(self):
        stubs = {'sglang.srt.layers.logits_processor': SimpleNamespace(
                     LogitsMetadata=SimpleNamespace, LogitsProcessorOutput=SimpleNamespace),
                 'sglang.srt.model_executor.forward_batch_info': SimpleNamespace(
                     CaptureHiddenMode=SimpleNamespace(NULL='null'))}
        native = NativeLogits(); adapter = SelectiveDecodeLogits(native)
        base = dict(recurrent_logit_indices=(0,), forward_mode=SimpleNamespace(is_decode=lambda: True),
                    capture_hidden_mode='null', return_logprob=False,
                    next_token_logits_buffer=None, global_num_tokens_gpu=None)
        with patch.dict('sys.modules', stubs):
            for change in (dict(recurrent_logit_indices=(0, 0)), dict(recurrent_logit_indices=(-1,)),
                           dict(recurrent_logit_indices=(2,)), dict(recurrent_logit_indices=(True,)),
                           dict(return_logprob=True), dict(capture_hidden_mode='all'),
                           dict(global_num_tokens_gpu=torch.tensor([2])), dict(next_token_logits_buffer=torch.zeros(2, 3))):
                options = base | change
                indices = options.pop('recurrent_logit_indices')
                with self.assertRaises(ValueError), adapter.select_rows(indices):
                    adapter(torch.arange(2), torch.ones(2, 3), torch.ones(3, 4), SimpleNamespace(**options))
        self.assertEqual(native.rows, [])

    def test_skipped_logits_keep_every_ancestor_coda_kv_write_and_target_output(self):
        class SelectableBridge(huginn_tests._RecordingBridge):
            def coda(self, hidden, *, rows=None, batch=None, logit_indices=None):
                logits = super().coda(hidden, rows=rows, batch=batch) * 10
                if logit_indices is None: return logits
                return logits[list(logit_indices)] if logit_indices else None

        outputs = []
        for selective in (False, True):
            bridge = SelectableBridge(self)
            executor = huginn_tests.HuginnTimelineTests.executor(8, 256, (2, 4, 8), bridge)
            executor.selective_logits = selective
            executor.readout_work = dict(coda_rows=0, vocabulary_rows=0, requested_rows=0)
            control = ForestController(8, (2, 4), config=ForestConfig(5, prune_nodes=4,
                branching='single', skip_feedback_confidence=.8), loopfill=dict(suffix_budget=0))
            requests = [Request('a', (2, 3), 18), Request('b', (1,), 11, eos_ids=frozenset((7,))),
                        Request('c', (5, 6), 12, arrival_tick=5)]
            result = Runtime(executor, 3, 15).run(requests, control.make_policy,
                                                  batch_policy=control, continuous=True)
            outputs.append(({k: r.tokens for k, r in result.requests.items()}, bridge.coda_decode,
                            dict(executor.readout_work)))
            self.assertFalse(executor.sequences)
            self.assertEqual(sorted(executor.free), list(range(256)))
        self.assertEqual(outputs[0][:2], outputs[1][:2])
        normal, reduced = (x[2] for x in outputs)
        self.assertEqual(normal['coda_rows'], reduced['coda_rows'])
        self.assertEqual(normal['requested_rows'], reduced['requested_rows'])
        self.assertEqual(normal['vocabulary_rows'], normal['coda_rows'])
        self.assertEqual(reduced['vocabulary_rows'], reduced['requested_rows'])
        self.assertLess(reduced['vocabulary_rows'], normal['vocabulary_rows'])
