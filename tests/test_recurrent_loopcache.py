from importlib import import_module
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

from bench.recurrent.loopcache import LoopCacheDynamic
from bench.recurrent.runtime import Readout, Request, Runtime
from test_recurrent_runtime import OracleExecutor

try:
    import torch
except ImportError:
    torch = None

NATIVE = Path(__file__).resolve().parents[1] / "third_party/loopcache/loopcache/batching"


def decision(token, position, age, depth):
    gold = (token * 2 + position) % 11
    candidate = (gold + 1) % 11 if age < depth and (position + age) % 3 != 0 else gold
    return candidate, (0.065 if position % 2 else 0.3)


def load_pinned_decoder(module, symbol, *, shared_prefix=None, periodic=None):
    package = ModuleType("_pinned_loopcache_batching")
    package.__path__ = [str(NATIVE)]
    attention = ModuleType(package.__name__ + ".attention")
    routing = ModuleType(package.__name__ + ".routing")

    def unexpected(*args):
        raise AssertionError("Unexpected tensor-backend call in the scheduler control")

    attention.indexed_batch_attention = routing.RoutedKV = unexpected
    attention.periodic_attention = periodic or unexpected
    modules = [package, attention, routing]
    if shared_prefix is not None:
        prefix = ModuleType(package.__name__ + ".shared_prefix")
        prefix.shared_prefix_batch = shared_prefix
        modules = [package, attention, prefix]
    with (patch.object(sys, "dont_write_bytecode", True),
          patch.dict(sys.modules, {m.__name__: m for m in modules})):
        return getattr(import_module(package.__name__ + "." + module), symbol)


def load_dynamic_decoder():
    return load_pinned_decoder("dynamic", "DynamicDecoder")


@skipUnless(torch is not None and (NATIVE / "dynamic.py").is_file(),
            "Requires PyTorch and the pinned LoopCache submodule")
class LoopCacheTraceTests(TestCase):
    def test_dynamic_loopcache_matches_upstream_cycles_and_margin(self):
        DynamicDecoder = load_dynamic_decoder()
        requests = [Request("a", (2, 6), 24), Request("b", (1, 7, 8), 17),
                    Request("early_eos", (3, 4, 8, 7, 9), 23, frozenset({6})),
                    Request("short", (2, 2, 1, 6), 3)]
        for depth, shallow, margin in ((4, 1, 0.125), (4, 2, 0.125), (8, 2, None)):
            with self.subTest(depth=depth, shallow=shallow, margin=margin):
                class Packed(OracleExecutor):
                    def prefill(self, batch):
                        super().prefill(batch)
                        return {p.request.request_id: Readout(p.request.prompt[-1] % 11) for p in batch}

                    def advance(self, batch):
                        result = super().advance(batch)
                        for row in batch:
                            level = row.loop + 1
                            if level < shallow:
                                assert row.readout is None
                                continue
                            assert row.readout == ("target" if level == depth else "draft")
                            token, advantage = decision(row.token, row.position, level, depth)
                            if row.compare_token == token:
                                advantage = 0.0
                            result[row.key] = Readout(token, advantage=advantage if row.compare_token is not None
                                                      else None)
                        return result

                class NativeModel:
                    family, device, dtype = "ouro", torch.device("cpu"), torch.float32
                    batch_size = 1
                    config = SimpleNamespace(hidden_size=3)
                    total_depth = depth

                    def __init__(self):
                        self.trace = []
                        self.inner = SimpleNamespace(embed_tokens=lambda ids:
                                                     torch.stack((ids, ids * 0, ids * 0), dim=-1).float())
                        self.model = SimpleNamespace(lm_head=self.head)

                    def advance_rows(self, h, injected, positions, depths, cache, valid):
                        ids = h[..., 0].long()
                        self.trace.append(list(zip(positions[valid].tolist(), depths[valid].tolist(),
                                                   ids[valid].tolist())))
                        return torch.stack((ids, positions, depths + 1), dim=-1).float()

                    def finish_rows(self, state, positions, cache, valid):
                        return state

                    def head(self, state):
                        logits = torch.empty((*state.shape[:2], 11))
                        for i, (token, position, age) in enumerate(state[0].long().tolist()):
                            result, gap = decision(token, position, age, depth)
                            logits[0, i].fill_(1 - gap)
                            logits[0, i, result] = 1
                        return logits

                backend = Packed()
                policies = {r.request_id: LoopCacheDynamic(r, depth, shallow, margin=margin) for r in requests}
                report = Runtime(backend, 4, 32).run(requests, lambda r: policies[r.request_id])
                self.assertGreater(report.mixed_forwards, 0)
                self.assertGreater(sum(p.target_replacements + p.dynamic_replacements for p in policies.values()), 0)
                for r in requests:
                    with self.subTest(request=r.request_id):
                        model = NativeModel()
                        prefill = SimpleNamespace(
                            cache=SimpleNamespace(capacity=100), lengths=torch.tensor([len(r.prompt)]),
                            logits=torch.nn.functional.one_hot(torch.tensor([r.prompt[-1] % 11]), 11),
                        )
                        opts = {"draft_depth": shallow, "policy": "always" if margin is None else "margin",
                                "margin": margin}
                        native = DynamicDecoder(model, prefill, r.max_new_tokens, opts, tuple(r.eos_ids))
                        for _ in range(r.max_new_tokens * depth):
                            if native.finished.item():
                                break
                            native.cycle()
                        self.assertTrue(native.finished.item())
                        trace = [[(row.position, row.loop, row.token) for row in batch if row.key[0] == r.request_id]
                                 for batch in backend.batches]
                        actual = report.requests[r.request_id]
                        self.assertEqual([rows for rows in trace if rows], model.trace)
                        self.assertEqual(actual.tokens, tuple(native.output[0, :native.count.item()].tolist()))
                self.assertFalse(backend.nodes)
