from types import SimpleNamespace as NS
from unittest import TestCase, skipIf

from bench.common import digest
from bench.recurrent.runtime import Request
from scripts.replay_huginn_drift import WitnessReadout

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    torch = None


@skipIf(torch is None, "requires torch")
class WitnessReadoutTests(TestCase):
    def setUp(self):
        self.request = Request("sample/0", (10, 20), 5)
        self.ex = NS(audit=None, depth=32, capacity=10, request_coda_groups={"sample/0": {32: 2}},
                     sequences={"sample/0": NS(prefix=[0, 1])},
                     _audit_prompt_writes=lambda *a: None, _audit_decode_writes=lambda *a: None,
                     _prefill_selected=lambda *a: "prefill", _readout_selected=lambda *a: "decode",
                     _phys=lambda slots: tuple(x + 1 for x in slots), bridge=NS(coda=lambda *a, **k: "coda"))
        self.logits = torch.tensor([[0.0, 5.0, 0.5]])

    def capture(self, prefix, *, index, shared=False, actual=1):
        return WitnessReadout(self.ex, self.request, dict(index=index, prefix_tokens=len(prefix),
                                                       prefix_sha256=digest(prefix), actual=actual),
                              share_prompt_kv=shared)

    def test_decode_checks_physical_coda_path_and_restores_callbacks(self):
        ex = self.ex
        original = ex._readout_selected
        lane = NS(key=(self.request.request_id, 1), position=2, token=8)
        for physical in ((21, 23, 22), (21, 22, 23)):
            observer = self.capture((10, 20, 8), index=1)
            with observer.install():
                ex._audit_prompt_writes([(10, 20)], [[0, 1]])
                ex._audit_decode_writes([lane], [NS(slot=2)])
                ex.bridge.coda(None, rows=[NS(request_id=self.request.request_id, kv_path=physical)])
                if physical == (21, 22, 23):
                    self.assertEqual(ex._readout_selected(self.logits, [lane], [([0, 1], [2])], [0]), "decode")
                    self.assertTrue(torch.equal(observer.logits, self.logits[0]))
                    self.assertEqual(observer.result["physical_slots"], list(physical))
                else:
                    with self.assertRaisesRegex(ValueError, "actual coda KV path"):
                        ex._readout_selected(self.logits, [lane], [([0, 1], [2])], [0])
            self.assertIs(ex._readout_selected, original)
            self.assertIsNone(ex.audit)

    def test_first_token_of_prompt_alias_uses_owner_coda_and_rejects_changed_token(self):
        ex = self.ex
        owner = Request("sample/1", self.request.prompt, 5)
        ex.request_coda_groups[owner.request_id] = {32: 2}
        ex.sequences[owner.request_id] = NS(prefix=[0, 1])
        for token in (1, 2):
            observer = self.capture(owner.prompt, index=0, shared=True, actual=token)
            with observer.install():
                ex._audit_prompt_writes([owner.prompt], [[0, 1]])
                ex.bridge.coda(None, batch=NS(extend_prefix_lens_cpu=[0], extend_seq_lens_cpu=[2],
                                             out_cache_loc=torch.tensor([21, 22])))
                if token == 1:
                    self.assertEqual(ex._prefill_selected(self.logits, [NS(request=owner)], [0]), "prefill")
                    self.assertEqual(observer.result["actual"], 1)
                else:
                    with self.assertRaisesRegex(ValueError, "causal prefix and token"):
                        ex._prefill_selected(self.logits, [NS(request=owner)], [0])

    def test_real_batched_huginn_ar_routes_with_prompt_kv_reuse(self):
        from bench.recurrent.benchmark import run_arm
        from bench.recurrent.runtime import Runtime
        from test_recurrent_sglang_huginn import HuginnTimelineTests, _RecordingBridge

        bridge = _RecordingBridge(self)
        ex = HuginnTimelineTests.executor(4, 16, (1, 4), bridge, share_prompt_kv=True)
        requests = [Request(f"replica/{i}", (5, 6), 3) for i in range(2)]
        observer = WitnessReadout(ex, requests[1], dict(index=1, prefix_tokens=3,
                                                       prefix_sha256=digest((5, 6, 7)), actual=8),
                                  share_prompt_kv=True)
        with observer.install():
            result, trace = run_arm(Runtime(ex, 2, 4), requests, "ar", 1, target_depth=4)
        self.assertEqual(result.max_forward_requests, 2)
        self.assertEqual([r.tokens for r in result.requests.values()], [(7, 8, 9)] * 2)
        self.assertEqual(trace["reused_prompt_kv_requests"], 1)
        expected_path = next(row.kv_path for rows in bridge.coda_decode for row, _ in rows
                             if (row.request_id, row.position) == ("replica/1", 2))
        self.assertEqual(observer.result["physical_slots"], list(expected_path))
        self.assertEqual(len(ex.free), ex.capacity)
