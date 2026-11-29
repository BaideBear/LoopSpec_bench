from contextlib import nullcontext
import os
from types import SimpleNamespace
from unittest import TestCase, skipIf
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None


@skipIf(torch is None, "Tensor staging requires PyTorch")
class SGLangCompatTests(TestCase):
    def setUp(self):
        from bench.recurrent.sglang_compat import DecodeRow, SGLangRecurrentDecode

        self.row = DecodeRow
        self.calls = []
        self.mapping = torch.full((8, 6), -1, dtype=torch.int32)

        def forward(batch):
            self.calls.append(batch)
            return SimpleNamespace(logits_output=(batch.hidden_states, batch.injected))

        runner = SimpleNamespace(
            server_args=SimpleNamespace(page_size=1, attention_backend="triton"),
            decode_cuda_graph_runner=None, req_to_token_pool=SimpleNamespace(req_to_token=self.mapping),
            token_to_kv_pool_allocator=SimpleNamespace(size=50), forward=forward,
        )
        srt = "sglang.srt"
        stubs = {
            f"{srt}.model_executor.forward_batch_info": SimpleNamespace(
                CaptureHiddenMode=SimpleNamespace(NULL="null"), ForwardBatch=SimpleNamespace,
                ForwardMode=SimpleNamespace(DECODE="decode", EXTEND="extend"),
            ),
            f"{srt}.speculative.spec_info": SimpleNamespace(SpeculativeAlgorithm=SimpleNamespace(NONE="none")),
        }
        with nullcontext() if os.environ.get("RECURRENT_TEST_REAL_SGLANG") else patch.dict("sys.modules", stubs):
            self.bridge = SGLangRecurrentDecode(runner, (2, 5, 6))

    def test_heterogeneous_lanes_execute_one_forward(self):
        rows = (
            self.row("a", 13, 1, (1, 8)),
            self.row("b", 29, 3, (11, 12, 14, 31)),
            self.row("a", 18, 2, (1, 8, 26)),
        )
        hidden, injected = torch.arange(12).view(3, 4), torch.zeros((3, 4))
        output = self.bridge.core(rows, hidden, injected)
        self.assertEqual(len(self.calls), 1)
        self.assertIs(output[0], hidden)
        self.assertIs(output[1], injected)
        batch, = self.calls
        self.assertEqual(batch.recurrent_role, "recurrent")
        self.assertEqual(batch.input_ids.tolist(), [13, 29, 18])
        self.assertEqual(batch.positions.tolist(), [1, 3, 2])
        self.assertEqual(batch.seq_lens_sum, 9)
        self.assertEqual(batch.out_cache_loc.tolist(), [8, 31, 26])
        self.assertEqual(self.mapping[[2, 5, 6], :4].tolist(), [[1, 8, 0, 0], [11, 12, 14, 31], [1, 8, 26, 0]])
        self.assertTrue(torch.all(self.mapping[0] == -1))

    def test_full_prompt_is_packed_without_cross_request_padding(self):
        batch = self.bridge.full_prompt(((1, 2, 3), (8, 9)), ((31, 32, 33), (11, 12)))
        hidden = torch.zeros((5, 4))
        self.assertIs(self.bridge.core_prefill(batch, hidden)[0], hidden)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(batch.input_ids.tolist(), [1, 2, 3, 8, 9])
        self.assertEqual(batch.positions.tolist(), [0, 1, 2, 0, 1])
        self.assertEqual(batch.out_cache_loc.tolist(), [31, 32, 33, 11, 12])
        self.assertEqual(batch.extend_start_loc.tolist(), [0, 3])
        self.assertEqual(batch.extend_seq_lens_cpu, [3, 2])
        self.assertEqual(batch.extend_prefix_lens_cpu, [0, 0])
        self.assertTrue(torch.all(self.mapping == -1))
        with self.assertRaisesRegex(ValueError, "aliased EXTEND"):
            self.bridge.full_prompt(((1, 2), (8,)), ((31, 32), (31,)))

    def test_causal_extend_keeps_the_cell_order_and_reads_one_prefix_per_row(self):
        from bench.recurrent.runtime import Lane

        a0 = Lane(("a", 1), ("a", 0), 2, 13, 1, pack=True)
        a1 = Lane(("a", 2), a0.key, 3, 18, 1, pack=True)
        a2 = Lane(("a", 3), a1.key, 4, 31, 0, pack=True)
        b0 = Lane(("b", 1), ("b", 0), 1, 29, 1, pack=True)
        rows = (
            self.row("a", 13, 2, (1, 2, 8)),
            self.row("a", 18, 3, (1, 2, 8, 26)),
            self.row("a", 31, 4, (3, 4, 5, 6, 28)),
            self.row("b", 29, 1, (11, 31)),
        )
        hidden = torch.arange(16).view(4, 4)
        self.assertIs(self.bridge.core_lanes((a0, a1, a2, b0), rows, hidden)[0], hidden)
        batch, = self.calls
        self.assertEqual(batch.forward_mode, self.bridge.extend_mode)
        self.assertEqual(batch.batch_size, 3)
        self.assertEqual(batch.extend_num_tokens, 4)
        self.assertEqual(batch.positions.tolist(), [2, 3, 4, 1])
        self.assertEqual(batch.out_cache_loc.tolist(), [8, 26, 28, 31])
        self.assertEqual(batch.extend_start_loc.tolist(), [0, 2, 3])
        self.assertEqual(batch.seq_lens_cpu.tolist(), [4, 5, 2])
        self.assertEqual(batch.extend_seq_lens_cpu, [2, 1, 1])
        self.assertEqual(batch.extend_prefix_lens_cpu, [2, 4, 1])
        self.assertEqual(self.mapping[[2, 5, 6], :4].tolist(), [[1, 2, 0, 0], [3, 4, 5, 6], [11, 0, 0, 0]])

    def test_packed_path_rejects_branch_or_prefix_overlap_in_same_forward(self):
        from bench.recurrent.runtime import Lane

        a = Lane(("a", 0), None, 1, 13, 1, pack=True)
        branch = Lane(("a", 1), None, 1, 14, 1, pack=True)
        b = Lane(("b", 0), ("b", 1), 2, 29, 1, pack=True)
        row = self.row("a", 13, 1, (1, 8))
        with self.assertRaisesRegex(ValueError, "not branch"):
            self.bridge.core_lanes((a, branch), (row, self.row("a", 14, 1, (1, 19))), torch.zeros((2, 4)))
        with self.assertRaisesRegex(ValueError, "non-destination slots"):
            self.bridge.core_lanes((a, b), (row, self.row("b", 29, 2, (11, 8, 14))), torch.zeros((2, 4)))
        self.assertFalse(self.calls)
        self.assertTrue(torch.all(self.mapping == -1))

    def test_rejects_duplicate_writes_and_cross_request_or_branch_reads(self):
        a = self.row("a", 13, 1, (1, 8))
        for b, error in (
            (self.row("b", 2, 1, (12, 8)), "same physical"),
            (self.row("b", 2, 2, (1, 8, 14)), "another request"),
            (self.row("a", 2, 2, (12, 8, 14)), "causal ancestry"),
            (self.row("b", 2, 2, (12, 14)), "Invalid decode path"),
        ):
            with self.subTest(b=b), self.assertRaisesRegex(ValueError, error):
                self.bridge.core((a, b), torch.zeros((2, 4)))
        self.assertFalse(self.calls)
        self.assertTrue(torch.all(self.mapping == -1))
