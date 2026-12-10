import importlib.util
from types import SimpleNamespace
from unittest import TestCase, skipUnless

from bench.common import digest
from bench.recurrent.runtime import Lane, Retention
from scripts.specbench_commit_trace import CommitTrace


@skipUnless(importlib.util.find_spec("torch"), "requires a tensor-backed mapping table")
class CommitTraceTests(TestCase):
    def run_trace(self, fault=None):
        import torch

        from bench.recurrent.ouro import OuroExecutor
        from bench.recurrent.sglang_compat import DecodeRow

        root, other, chosen = ("a", 0), ("a", 1), ("a", 2)
        seq = SimpleNamespace(prefix=[0], last_verified=None, nodes={
            root: SimpleNamespace(slot=1, parent=None, completed=2),
            other: SimpleNamespace(slot=2, parent=root, completed=2),
            chosen: SimpleNamespace(slot=3, parent=root, completed=2),
        })
        bridge = SimpleNamespace(mapping=torch.zeros((4, 4), dtype=torch.int64))
        executor = SimpleNamespace(bridge=bridge, sequences={"a": seq}, _slot_ids=tuple(range(1, 9)),
                                   depth=2, capacity=4, free=[])
        executor.retain = lambda delta: OuroExecutor.retain(
            executor, Retention(delta.verified, ()) if fault == "rollback" else delta,
        )

        def stage(rows):
            for i, row in enumerate(rows):
                bridge.mapping[i, :len(row.kv_path)] = torch.tensor(row.kv_path)
            if fault == "mapping":
                bridge.mapping[1, 0] = 7
            return SimpleNamespace(req_pool_indices=torch.tensor([0, 1]), seq_lens=torch.tensor([3, 3]),
                                   input_ids=torch.tensor([10, 10]), positions=torch.tensor([2, 2]),
                                   out_cache_loc=torch.tensor([7, 8]))

        bridge._stage = stage
        bridge.core_lanes = lambda lanes, rows: bridge._stage(rows)
        lanes = tuple(Lane(key, root, 2, 10, 1, "target") for key in (other, chosen))
        rows = tuple(DecodeRow("a", 10, 2, path) for path in ((5, 6, 7), (5, 6, 8)))
        audit = SimpleNamespace(witnesses={"a": dict(index=2, prefix_tokens=3)}, traces={"a": []})
        trace = CommitTrace(executor, audit)
        original = bridge.core_lanes, bridge._stage, executor.retain
        try:
            with trace.attach():
                bridge.core_lanes(lanes, rows)
                for i, path in enumerate(((0, 1, 2), (0, 1, 3))):
                    if i == 1 and fault == "ancestry":
                        path = (0, 2, 3)
                    meta = trace.bind("a", i, ["a", "a"], path)
                    audit.traces["a"].append(dict(sample=dict(token=12), lane=meta))
                executor.retain(Retention((root, chosen), (other,)))
                self.assertFalse(trace.pending)
                return trace.receipt("a", audit.traces["a"], emitted=12)
        finally:
            self.assertEqual((bridge.core_lanes, bridge._stage, executor.retain), original)

    def test_binds_staged_row_to_verified_node_and_rollback(self):
        result = self.run_trace()
        self.assertEqual((result["node"], result["readout_index"], result["loop"]), (2, 1, 1))
        self.assertEqual(result["logical_path"], [0, 1, 3])
        self.assertEqual(result["physical_path"], [5, 6, 8])
        self.assertEqual(result["physical_path_sha256"], digest([5, 6, 8]))

    def test_rejects_mismatched_mapping_commit_or_rollback(self):
        for fault, error in (("mapping", "Staged SGLang row"), ("ancestry", "Committed KV ancestry"),
                             ("rollback", "Discarded target branch")):
            with self.subTest(fault=fault), self.assertRaisesRegex(ValueError, error):
                self.run_trace(fault)

    def test_sampled_ar_and_loopfill_trace_the_same_causal_prefix_on_real_staging(self):
        import torch

        from bench.recurrent.policies import GreedyPipeline, LoopFill
        from bench.recurrent.runtime import Request, Runtime
        from bench.recurrent.sampling import PositionSampling
        from bench.recurrent.sglang_compat import SGLangRecurrentDecode
        from bench.recurrent.sglang_ouro import SGLangOuroExecutor
        from scripts.replay_specbench_shared_sampling import MethodSampleAudit

        depth, capacity, rows = 3, 96, 32
        requests = [
            Request("a", (1, 2, 3, 4, 1, 2, 7, 8, 1), 5, sampling=PositionSampling(1., 41, "a")),
            Request("b", (10, 11, 10), 5, sampling=PositionSampling(1., 41, "b")),
        ]
        expected = {"a": (2, 3, 4, 5, 6), "b": (11, 12, 13, 14, 15)}
        witness_index = 2

        def make_executor():
            bridge = SGLangRecurrentDecode.__new__(SGLangRecurrentDecode)
            bridge.mapping = torch.zeros((rows, 32), dtype=torch.int32)
            bridge.row_ids = torch.arange(rows)
            bridge.kv_capacity = depth * capacity
            bridge.batch_type = SimpleNamespace
            bridge.mode, bridge.extend_mode = "decode", "extend"
            bridge.capture_mode = bridge.spec_algorithm = None

            def forward(batch):
                hidden = batch.hidden_states.clone()
                hidden[:, 1] += 1
                bank[batch.out_cache_loc] = hidden.to(torch.bfloat16)
                return SimpleNamespace(logits_output=SimpleNamespace(hidden=hidden))

            def readout(state, batch):
                hidden = state.hidden
                if batch.forward_mode == bridge.extend_mode:
                    last = batch.extend_start_loc + batch.extend_seq_lens - 1
                    hidden = hidden[last.long()]
                logits = torch.full((len(hidden), 20), -100., dtype=torch.bfloat16)
                for i, (token, step) in enumerate(hidden.tolist()):
                    logits[i, token + 1 if token < 18 else 1] = 0.
                    if step < depth:
                        logits[i, 19] = -1.
                return logits

            bank = torch.zeros((depth * capacity + 1, 2), dtype=torch.bfloat16)
            bridge.runner = SimpleNamespace(
                forward=forward,
                model=SimpleNamespace(attention_layers={"recurrent": [SimpleNamespace(layer_id=0)]}),
                token_to_kv_pool=SimpleNamespace(get_kv_buffer=lambda _: (bank, bank)),
            )
            bridge.readout = readout
            executor = SGLangOuroExecutor.__new__(SGLangOuroExecutor)
            executor.bridge = bridge
            executor.model = SimpleNamespace(pre_executor=SimpleNamespace(
                embed_tokens=lambda tokens: torch.stack((tokens, torch.zeros_like(tokens)), dim=1),
            ))
            executor.depth, executor.capacity = depth, capacity
            executor.device = torch.device("cpu")
            executor._slot_ids = tuple(range(1, depth * capacity + 1))
            executor.free = list(range(capacity - 1, -1, -1))
            executor.sequences, executor._partial_prefills = {}, {}
            executor.make_state = SimpleNamespace
            executor.pass_timer = None
            return executor

        traces, boundaries = {}, {}
        for arm in ("ar", "loopfill"):
            with self.subTest(arm=arm):
                executor = make_executor()
                discarded = []
                retain = executor.retain

                def observe_rollback(delta):
                    discarded.extend((key, executor.sequences[key[0]].nodes[key].completed)
                                     for key in delta.discarded if key in executor.sequences[key[0]].nodes)
                    retain(delta)

                executor.retain = observe_rollback
                witnesses = {}
                for request in requests:
                    prefix = request.prompt + expected[request.request_id][:witness_index]
                    draw = request.sampling.draw(witness_index)
                    witnesses[request.request_id] = dict(
                        index=witness_index, prefix_tokens=len(prefix), prefix_sha256=digest(prefix),
                        sample_draw=dict(temperature=draw.temperature, uniform=draw.uniform), actual=18,
                        expected=expected[request.request_id][witness_index],
                    )
                audit = MethodSampleAudit(witnesses, commit_executor=executor, trace_tensors=True)
                executor.audit = audit
                policy = (lambda r: GreedyPipeline(r, depth)) if arm == "ar" else (
                    lambda r: LoopFill(r, depth, (1,), nodes=8, indexed=True, requery=False)
                )
                with audit.commit.attach():
                    result = Runtime(executor, 2, rows).run(requests, policy, prefill_chunk_tokens=5)
                self.assertEqual({rid: row.tokens for rid, row in result.requests.items()}, expected)
                self.assertEqual(result.max_forward_requests, 2)
                self.assertGreater(result.prefill_steps, 1)
                self.assertFalse(executor.sequences or executor._partial_prefills or audit.commit.pending)
                self.assertEqual(sorted(executor.free), list(range(capacity)))
                if arm == "loopfill":
                    self.assertGreater(result.max_width, 2)
                    self.assertTrue(any(steps == depth for _, steps in discarded))
                else:
                    self.assertFalse(discarded)
                for rid, readouts in audit.traces.items():
                    commit = audit.commit.receipt(rid, readouts, expected[rid][witness_index])
                    logical, physical = commit["logical_path"], commit["physical_path"]
                    self.assertEqual(len(logical), witnesses[rid]["prefix_tokens"])
                    self.assertEqual(physical, [(depth - 1) * capacity + index + 1 for index in logical])
                    chosen = readouts[commit["readout_index"]]
                    self.assertEqual(chosen["independent_sampler_token"], expected[rid][witness_index])
                    traces.setdefault(rid, set()).add(chosen["logits_sha256"])
                    boundary = dict(chosen["lane"]["boundary"])
                    self.assertGreaterEqual(boundary.pop("recurrent_rows"), 1)
                    self.assertNotEqual(boundary["hidden_in"], boundary["hidden_out"])
                    boundaries.setdefault(rid, []).append(boundary)
        self.assertEqual({rid: len(hashes) for rid, hashes in traces.items()}, {"a": 1, "b": 1})
        for ar, loopfill in boundaries.values():
            self.assertEqual(ar, loopfill)
