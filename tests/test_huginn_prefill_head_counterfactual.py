from types import SimpleNamespace as NS
from unittest import TestCase, skipIf

from bench.common import digest
from bench.recurrent.runtime import Request
from scripts.huginn_prefill_head_counterfactual import PrefillHeadCounterfactual

try:
    import torch
except ModuleNotFoundError:
    torch = None


@skipIf(torch is None, "requires torch")
class PrefillHeadCounterfactualTests(TestCase):
    class Processor:
        do_tensor_parallel_all_gather = False
        do_tensor_parallel_all_gather_dp_attn = False

        def __init__(self):
            self.projected = []

        def _get_logits(self, hidden, head, meta):
            self.projected.append((hidden.clone(), head, meta))
            h = hidden[:, 0]
            # Model a shape-dependent perturbation of the logits' ordering.
            return torch.stack((h, h + (1 if len(h) == 3 else -1)), dim=1)

        def forward(self, ids, hidden, head, batch):
            return NS(next_token_logits=self._get_logits(hidden[batch.last], head, batch.meta))

    def capture(self, *, shared):
        self.head, self.processor = NS(weight=torch.ones((2, 2), dtype=torch.bfloat16)), self.Processor()
        post = NS(logits_processor=self.processor, lm_head=self.head)
        requests = [Request("a", (11, 12), 4), Request("b", (21, 22, 23), 4),
                    Request("b-replica", (21, 22, 23), 4)]
        witness = dict(index=0, prefix_tokens=3, prefix_sha256=digest(requests[-1].prompt), actual=0, expected=1)
        executor = NS(model=NS(post_executor=post))
        probe = PrefillHeadCounterfactual(executor, requests, 2, witness, share_prompt_kv=shared)
        lengths = [2, 3] if shared else [2, 3, 3]
        meta = NS(extend_return_logprob=False, next_token_logits_buffer=None)
        batch = NS(extend_seq_lens_cpu=lengths, extend_prefix_lens_cpu=[0] * len(lengths),
                   forward_mode=NS(is_extend=lambda: True),
                   last=[1, 4] if shared else [1, 4, 7], meta=meta,
                   out_cache_loc=torch.arange(10, 10 + sum(lengths)))
        ids = torch.tensor([11, 12, 21, 22, 23] + ([] if shared else [21, 22, 23]))
        hidden = torch.arange(2 * len(ids), dtype=torch.bfloat16).reshape(len(ids), 2)
        return probe, ids, hidden, batch

    def test_shared_alias_uses_actual_owner_and_shadow_does_not_change_native_output(self):
        probe, ids, hidden, batch = self.capture(shared=True)
        forward, project = self.processor.forward, self.processor._get_logits
        with probe.install():
            out = self.processor.forward(ids, hidden, self.head, batch).next_token_logits
        self.assertEqual(self.processor.forward, forward)
        self.assertEqual(self.processor._get_logits, project)
        native, shadow = self.processor.projected
        self.assertTrue(torch.equal(native[0], hidden[[1, 4]]))
        self.assertTrue(torch.equal(shadow[0], hidden[2:5]))
        self.assertEqual(native[1:], shadow[1:])
        result = probe.report(out[1])
        self.assertEqual((result["native_row"], result["native_rows"], result["shadow_rows"]), (1, 2, 3))
        self.assertEqual((result["native_argmax"], result["shadow_argmax"], result["status"]),
                         (0, 1, "restored_reference_token"))
        self.assertEqual(result["coda_physical_slots"], [12, 13, 14])
        self.assertEqual(result["weight_token_ids"], [0, 1])
        self.assertEqual(out[1].tolist(), [8, 7])

    def test_unshared_duplicate_uses_requested_row_and_does_not_claim_an_unchanged_token(self):
        probe, ids, hidden, batch = self.capture(shared=False)
        probe.difference["actual"] = 1
        probe.difference["expected"] = 0
        with probe.install():
            out = self.processor.forward(ids, hidden, self.head, batch).next_token_logits
        self.assertTrue(torch.equal(self.processor.projected[1][0], hidden[5:8]))
        self.assertEqual(probe.report(out[2])["status"], "same_token")
        with self.assertRaisesRegex(ValueError, "archived native readout"):
            probe.report(out[1])

    def test_rejects_changed_row_selection_and_shared_buffers(self):
        for modification in ("row", "buffer"):
            with self.subTest(modification=modification):
                probe, ids, hidden, batch = self.capture(shared=True)
                if modification == "row":
                    batch.last = [1, 3]
                else:
                    batch.meta.next_token_logits_buffer = torch.zeros(2, 2)
                with probe.install(), self.assertRaisesRegex(ValueError, "original last-row projection"):
                    self.processor.forward(ids, hidden, self.head, batch)
                self.assertIsNone(probe.record)
