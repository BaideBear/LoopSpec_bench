from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase, skipIf
from unittest.mock import patch

from bench.common import digest
from bench.recurrent.runtime import Request
from scripts import replay_huginn_drift
from scripts.replay_huginn_drift import WitnessPrefixRuntime, WitnessReadout

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    torch = None


class PreparedReplayTests(TestCase):
    @staticmethod
    def executor():
        return NS(free=[5, 3, 2], sequences={}, request_coda_groups={}, _prompt_leases={}, _partial_prefills={})

    def test_loads_once_but_each_witness_starts_with_the_original_allocator_order(self):
        executor = self.executor()
        args, setup, records = object(), object(), object()
        plans = [{"witness_id": "a"}, {"witness_id": "b"}]

        def replay(a, s, plan, r, ex, uuid):
            self.assertEqual((a, s, r, ex, uuid), (args, setup, records, executor, "device"))
            self.assertEqual(ex.free, [5, 3, 2])
            ex.free.reverse()
            return {"replay_witness": plan["witness_id"]}, {"tensors": plan["witness_id"]}

        with (patch.object(replay_huginn_drift, "load_replay_executor", return_value=(executor, "device")) as load,
              patch.object(replay_huginn_drift, "run_replay", side_effect=replay)):
            actual = list(replay_huginn_drift.run_prepared_replays(args, setup, plans, records))
        load.assert_called_once_with(args, setup)
        self.assertEqual(actual, [(plan, {"replay_witness": key}, {"tensors": key})
                                  for plan, key in zip(plans, ("a", "b"), strict=True)])

    def test_fails_before_the_next_witness_when_the_previous_lease_is_not_empty(self):
        for attribute, value in (("free", [5, 3, 3]), ("_prompt_leases", {"request": 1}),
                                 ("_partial_prefills", {"request": 1})):
            with self.subTest(attribute=attribute):
                executor = self.executor()

                def replay(*_):
                    setattr(executor, attribute, value)
                    return {}, {}

                with (patch.object(replay_huginn_drift, "load_replay_executor", return_value=(executor, "device")),
                      patch.object(replay_huginn_drift, "run_replay", side_effect=replay) as run):
                    iterator = replay_huginn_drift.run_prepared_replays(None, {}, ["a", "b"], {})
                    self.assertEqual(next(iterator), ("a", {}, {}))
                    with self.assertRaisesRegex(ValueError, "complete KV lease"):
                        next(iterator)
                    run.assert_called_once()


@skipIf(torch is None, "requires torch")
class ReplayProvenanceTests(TestCase):
    def test_preflight_checks_source_checkpoint_and_backend_without_cuda(self):
        with TemporaryDirectory() as directory:
            assets = Path(directory)
            args = NS(assets=assets, huginn_backend_root=None)
            setup = dict(code_sha256={}, git_commit="revision", host="n1", runtime={"torch": "version"},
                         model="huginn-3.5b", model_manifest_sha256="manifest", context=2048, seed=10,
                         backend_manifest_sha256="backend")
            with (patch.object(replay_huginn_drift, "ROOT", assets),
                  patch.object(replay_huginn_drift, "git_revision", return_value="revision"),
                  patch.object(replay_huginn_drift.socket, "gethostname", return_value="n1"),
                  patch.object(replay_huginn_drift, "version", return_value="version"),
                  patch.object(replay_huginn_drift, "verify_upstream",
                               return_value={"loopspec": "pin1", "copyloop": "pin2"}),
                  patch.object(replay_huginn_drift, "verify_preflight_upstream"),
                  patch.object(replay_huginn_drift, "read_json",
                               return_value={"weights_verified": True, "manifest_sha256": "manifest"}),
                  patch.object(replay_huginn_drift, "historical_records", return_value=({}, (2048, 10))),
                  patch("bench.recurrent.sglang_huginn.verify_huginn_backend", return_value="backend") as verify,
                  patch.object(torch.cuda, "device_count", side_effect=AssertionError("CPU preflight queried CUDA"))):
                model, backend, context, seed = replay_huginn_drift.validate_replay_inputs(args, setup)
                self.assertEqual(model, assets / "models/Huginn-3.5B")
                self.assertEqual((context, seed), (2048, 10))
                verify.assert_called_once_with(backend, loopspec_commit="pin1", copyloop_commit="pin2")
                with self.assertRaisesRegex(ValueError, "exact archived execution snapshot"):
                    replay_huginn_drift.validate_replay_inputs(args, dict(setup, code_sha256={"foreign.py": "hash"}))
                with self.assertRaisesRegex(ValueError, "Shared model backend differs"):
                    replay_huginn_drift.validate_replay_inputs(args, dict(setup, backend_manifest_sha256="foreign"))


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

    def test_counterfactual_stops_after_same_ar_commit_without_changing_request_budget(self):
        from bench.recurrent.benchmark import run_arm
        from bench.recurrent.runtime import Runtime
        from test_recurrent_sglang_huginn import HuginnTimelineTests, _RecordingBridge

        requests = [Request("short/0", (5, 6), 5), Request("short/1", (5, 6), 5),
                    Request("long/2", (1, 2, 3), 5)]
        observed = []
        for limit in (None, 2):
            bridge = _RecordingBridge(self)
            ex = HuginnTimelineTests.executor(4, 40, (1, 4), bridge, share_prompt_kv=True)
            options = (ex, len(requests), 4)
            runtime = Runtime(*options) if limit is None else WitnessPrefixRuntime(*options, limit)
            with patch.object(ex, "prefill", wraps=ex.prefill) as prefill, patch.object(ex, "retain", wraps=ex.retain) as retain:
                result, diagnostic = run_arm(runtime, requests, "ar", 1, target_depth=4)
            self.assertEqual([p.request for p in prefill.call_args.args[0]], requests)
            self.assertEqual(result.max_forward_requests, 3)
            self.assertEqual(diagnostic["reused_prompt_kv_requests"], 1)
            self.assertEqual(len(ex.free), ex.capacity)
            self.assertFalse(ex.request_coda_groups)
            self.assertFalse(ex._prompt_leases)
            observed.append((result, retain.call_args_list, bridge.coda_decode))
        full, full_commits, full_readouts = observed[0]
        short, short_commits, short_readouts = observed[1]
        self.assertEqual(short.forwards, 8)
        self.assertEqual(short_commits, full_commits[:short.forwards])
        self.assertEqual(short_readouts, full_readouts[:2])
        for req in requests:
            self.assertEqual(short.requests[req.request_id].stop, "diagnostic_witness")
            self.assertEqual(short.requests[req.request_id].tokens, full.requests[req.request_id].tokens[:3])

    def test_counterfactual_rejects_prefill_or_missing_requests(self):
        requests = [self.request]
        make_policy = lambda _: self.fail("invalid replay reached policy construction")
        with self.assertRaisesRegex(ValueError, "fixed greedy batch"):
            WitnessPrefixRuntime(self.ex, 1, 1, 0).run(requests, make_policy)
        with self.assertRaisesRegex(ValueError, "fixed greedy batch"):
            WitnessPrefixRuntime(self.ex, 2, 2, 1).run(requests, make_policy)
