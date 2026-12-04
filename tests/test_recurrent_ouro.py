import json
from itertools import count
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest import TestCase, skipIf, skipUnless

from bench.recurrent.copyloop import CopyLoop
from bench.recurrent.loopcache import LoopCacheDynamic
from bench.recurrent.loopspec import LoopSpec
from bench.recurrent.packloop import PackLoopEOQ
from bench.recurrent.policies import GreedyPipeline, LoopFill
from bench.recurrent.runtime import Lane, Prefill, Request, Retention, Runtime
from bench.recurrent.sampling import PositionSampling
from bench.recurrent.wavefront import WaveFront

try:
    import torch
    from torch import nn
except ImportError:
    torch = None

if torch is not None:
    from bench.recurrent.ouro import OuroExecutor, _readout_batch


def tiny_ouro():
    def angles(positions):
        return positions[..., None] * torch.tensor([1.0, 0.07], dtype=torch.float64)

    class Rotary(nn.Module):
        def forward(self, x, positions):
            theta = angles(positions).repeat(1, 1, 2)
            return theta.cos(), theta.sin()

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(5417)
        model = nn.Module()
        model.config = SimpleNamespace(num_attention_heads=4, num_key_value_heads=2)
        model.model = inner = nn.Module()
        inner.embed_tokens = nn.Embedding(23, 16)
        inner.rotary_emb = Rotary()
        inner.layers = nn.ModuleList()
        for _ in range(2):
            layer = nn.Module()
            layer.input_layernorm = nn.RMSNorm(16)
            layer.input_layernorm_2 = nn.RMSNorm(16)
            layer.post_attention_layernorm = nn.RMSNorm(16)
            layer.post_attention_layernorm_2 = nn.RMSNorm(16)
            layer.self_attn = a = nn.Module()
            a.head_dim = 4
            a.q_proj = nn.Linear(16, 16, bias=False)
            a.k_proj = nn.Linear(16, 8, bias=False)
            a.v_proj = nn.Linear(16, 8, bias=False)
            a.o_proj = nn.Linear(16, 16, bias=False)
            layer.mlp = nn.Sequential(nn.Linear(16, 20), nn.SiLU(), nn.Linear(20, 16))
            inner.layers.append(layer)
        inner.norm = nn.RMSNorm(16)
        model.lm_head = nn.Linear(16, 23, bias=False)
    return model.double().eval()


def dense_recurrent(model, tokens, depth):
    """Recompute one complete causal sequence without an indexed KV cache or SDPA."""
    x = model.model.embed_tokens(torch.tensor(tokens))
    cos, sin = model.model.rotary_emb(x, torch.arange(len(tokens)).unsqueeze(0))
    cos, sin = cos.squeeze(0)[:, None, :2], sin.squeeze(0)[:, None, :2]

    def rotate(z):
        a, b = z[..., :2], z[..., 2:]
        return torch.cat((a * cos - b * sin, a * sin + b * cos), dim=-1)

    future = torch.ones(len(tokens), len(tokens), dtype=torch.bool).triu(diagonal=1)
    hidden, cache = [], []
    for _ in range(depth):
        layers = []
        for layer in model.model.layers:
            a = layer.self_attn
            z = layer.input_layernorm(x)
            q = rotate(a.q_proj(z).reshape(-1, 4, 4))
            k = rotate(a.k_proj(z).reshape(-1, 2, 4))
            v = a.v_proj(z).reshape(-1, 2, 4)
            layers.append((k, v))
            scores = torch.einsum("thd,shd->hts", q, k.repeat_interleave(2, dim=1)) / 2
            weights = scores.masked_fill(future, -torch.inf).softmax(dim=-1)
            attended = torch.einsum("hts,shd->thd", weights, v.repeat_interleave(2, dim=1))
            x = x + layer.input_layernorm_2(a.o_proj(attended.reshape(-1, 16)))
            x = x + layer.post_attention_layernorm_2(layer.mlp(layer.post_attention_layernorm(x)))
        x = model.model.norm(x)
        cache.append(layers)
        hidden.append(x)
    return hidden, cache


@skipIf(torch is None, "Ouro tensor reference requires PyTorch")
class OuroExecutorTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls._threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, cls._threads)
        torch.set_num_threads(1)
        cls.model = tiny_ouro()
        cls.depth = 3

    def logits(self, prefix):
        with torch.inference_mode():
            hidden, _ = dense_recurrent(self.model, prefix, self.depth)
            return self.model.lm_head(hidden[-1][-1])

    def assert_arena_empty(self, executor):
        self.assertFalse(executor.sequences)
        self.assertEqual(sorted(executor.free), list(range(executor.capacity)))

    def test_eoq_scheduler_with_real_kv_against_dense_ar(self):
        requests = [
            Request("short", (3, 9, 3, 9), 13),
            Request("long", (5, 4, 2, 5, 4, 2, 5), 19),
        ]
        expected = {}
        for request in requests:
            prefix = request.prompt
            for _ in range(request.max_new_tokens):
                prefix += (self.logits(prefix).argmax().item(),)
            expected[request.request_id] = prefix[len(request.prompt):]

        eoq = PackLoopEOQ(self.depth, 1, lambda contexts, width: (0.8, 0.95), narrow_at=2, packed=False)
        executor = OuroExecutor(self.model, self.depth, capacity=64)
        ticks = count()
        result = Runtime(executor, 2, 2 * eoq.max_cells_per_request, clock=lambda: next(ticks) * 0.2).run(
            requests, eoq.make_policy, batch_policy=eoq,
        )
        self.assertEqual({key: r.tokens for key, r in result.requests.items()}, expected)
        self.assertEqual(result.max_forward_requests, 2)
        self.assert_arena_empty(executor)

    def test_sampled_loopfill_and_shared_ar_match_independent_dense_cdf(self):
        from math import exp

        requests = [
            Request("a", (3, 9, 3, 9), 14, sampling=PositionSampling(1, 8713, "a")),
            Request("b", (5, 4, 2, 5, 4, 2, 5), 19, sampling=PositionSampling(1, 8713, "b")),
        ]
        expected = {}
        for request in requests:
            prefix = request.prompt
            for i in range(request.max_new_tokens):
                logits = self.logits(prefix).tolist()
                peak = max(logits)
                weights = [exp(x - peak) for x in logits]
                cutoff = request.sampling.draw(i).uniform * sum(weights)
                for token, weight in enumerate(weights):
                    cutoff -= weight
                    if cutoff < 0:
                        prefix += (token,)
                        break
                else:
                    self.fail("Independent CDF did not select a token")
            expected[request.request_id] = prefix[len(request.prompt):]
        executor = OuroExecutor(self.model, self.depth, capacity=96)
        runtime = Runtime(executor, 2, 34)
        for policy, order in ((lambda r: GreedyPipeline(r, self.depth), requests),
                              (lambda r: LoopFill(r, self.depth, (1, 2), indexed=True), requests[::-1])):
            result = runtime.run(order, policy)
            self.assertEqual({key: r.tokens for key, r in result.requests.items()}, expected)
            self.assertEqual(result.max_forward_requests, 2)
            self.assert_arena_empty(executor)

    @torch.inference_mode() if torch is not None else lambda fn: fn
    def test_tree_kv_and_readout_match_dense_then_reuse_pruned_slot(self):
        executor = OuroExecutor(self.model, self.depth, capacity=11)
        a, b = Request("a", (2, 7), 8), Request("b", (11, 2, 5, 9), 8)
        prefills = tuple(Prefill(req, self.depth, (1,)) for req in (a, b))
        first = executor.prefill(prefills)
        for req in (a, b):
            with self.subTest(request=req.request_id):
                expected_hidden, expected_kv = dense_recurrent(self.model, req.prompt, self.depth)
                self.assertEqual(first[req.request_id].token,
                                 self.model.lm_head(expected_hidden[-1][-1]).argmax().item())
                slots = executor.sequences[req.request_id].prefix
                for stage, layers in enumerate(expected_kv):
                    for pools, refs in zip(executor.cache, layers, strict=True):
                        for pool, expected in zip(pools, refs, strict=True):
                            actual = pool[[stage * executor.capacity + slot for slot in slots]]
                            torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-9)

        a0, a1, a2, a3 = (("a", i) for i in range(4))
        b0, b1 = ("b", 0), ("b", 1)
        nodes = {
            a0: (None, a.prompt + (3,)),
            a1: (a0, a.prompt + (3, 4)),
            a2: (a0, a.prompt + (3, 8)),
            a3: (a1, a.prompt + (3, 4, 6)),
            b0: (None, b.prompt + (10,)),
            b1: (b0, b.prompt + (10, 1)),
        }

        def check(specs):
            lanes = []
            for key, stage, mode in specs:
                parent, path = nodes[key]
                lanes.append(Lane(key, parent, len(path) - 1, path[-1], stage, mode, topk=3))
            result = executor.advance(tuple(lanes))
            self.assertEqual(result.keys(), {lane.key for lane in lanes if lane.readout is not None})
            for lane in lanes:
                _, path = nodes[lane.key]
                hidden, cache = dense_recurrent(self.model, path, lane.loop + 1)
                node = executor.sequences[lane.key[0]].nodes[lane.key]
                torch.testing.assert_close(node.hidden, hidden[-1][-1], rtol=1e-9, atol=1e-9)
                for pools, refs in zip(executor.cache, cache[-1], strict=True):
                    for pool, expected in zip(pools, refs, strict=True):
                        slot = lane.loop * executor.capacity + node.slot
                        torch.testing.assert_close(pool[slot], expected[-1], rtol=1e-9, atol=1e-9)
                if lane.readout is not None:
                    logits = self.model.lm_head(hidden[-1][-1])
                    readout = result[lane.key]
                    self.assertEqual(readout.token, logits.argmax().item())
                    if lane.readout == "draft":
                        probs, ids = logits.float().softmax(dim=-1).topk(3)
                        self.assertEqual(tuple(t for t, _ in readout.top), tuple(ids.tolist()))
                        for (_, actual), expected in zip(readout.top, probs.tolist(), strict=True):
                            self.assertAlmostEqual(actual, expected, places=6)
                    else:
                        self.assertEqual(readout.top, ())

        # Put the child before the parent in the physical row order.
        check(((a1, 0, "draft"), (b0, 0, "draft"), (a2, 0, "draft"), (a0, 0, "draft")))
        check(((a0, 1, None), (b1, 0, "draft"), (b0, 1, None),
               (a2, 1, None), (a1, 1, None)))
        check(((a2, 2, "target"), (a1, 2, "target"), (a0, 2, "target"),
               (b1, 1, None), (b0, 2, "target")))
        self.assertFalse(executor.free)
        pruned = executor.sequences["a"].nodes[a2].slot
        executor.retain(Retention(verified=(a0, a1, b0), discarded=(a2,)))
        check(((b1, 2, "target"), (a3, 0, "draft")))
        self.assertEqual(executor.sequences["a"].nodes[a3].slot, pruned)
        executor.retain(Retention(verified=(b1,)))
        executor.close("a")
        executor.close("b")
        self.assert_arena_empty(executor)

    def test_batched_generation_matches_independent_full_prefix_ar(self):
        eos = self.logits((3, 6)).argmax().item()
        requests = [
            Request("a", (1, 4, 1, 4), 5),
            Request("b", (8,), 8),
            Request("eos", (3, 6), 8, frozenset({eos}), arrival_tick=2),
        ]
        expected = {}
        for r in requests:
            tokens = []
            for _ in range(r.max_new_tokens):
                token = self.logits(r.prompt + tuple(tokens)).argmax().item()
                tokens.append(token)
                if token in r.eos_ids:
                    break
            expected[r.request_id] = tuple(tokens)

        for make in (lambda r: GreedyPipeline(r, self.depth),
                     lambda r: LoopFill(r, self.depth, (1, 2), nodes=8)):
            with self.subTest(policy=type(make(requests[0])).__name__):
                executor = OuroExecutor(self.model, self.depth, capacity=40)
                result = Runtime(executor, 3, 20).run(requests, make, continuous=True)
                self.assertEqual({k: v.tokens for k, v in result.requests.items()}, expected)
                self.assertEqual(result.requests["eos"].stop, "eos")
                self.assertEqual(result.requests["eos"].loop_rows, 0)
                self.assertGreater(result.mixed_forwards, 0)
                self.assert_arena_empty(executor)

    def test_capacity_failure_releases_prefill_and_decode_allocations(self):
        requests = [Request("a", (1, 2), 4), Request("b", (5, 6), 4)]
        for capacity in (3, 5):
            with self.subTest(capacity=capacity):
                executor = OuroExecutor(self.model, self.depth, capacity)
                runtime = Runtime(executor, 2, 2)
                with self.assertRaisesRegex(ValueError, "Ouro KV arena exhausted"):
                    runtime.run(requests, lambda r: GreedyPipeline(r, self.depth))
                self.assert_arena_empty(executor)
                short = Request("reuse", (1, 2), 2)
                out = runtime.run([short], lambda r: GreedyPipeline(r, self.depth))
                self.assertEqual(len(out.requests["reuse"].tokens), 2)
                self.assert_arena_empty(executor)

    def test_mixed_batched_readout_keeps_probabilities_and_margin(self):
        logits = torch.tensor([[1, 3, 2, -2], [2, 1, 3, 0], [0, 1, 4, 3], [-1, 5, 2, 4]], dtype=torch.float16)
        lanes = [
            Lane(("r", 0), None, 0, 0, 0, "draft", topk=2),
            Lane(("r", 1), None, 0, 0, 0, "target"),
            Lane(("s", 0), None, 0, 0, 0, "draft", topk=1, compare_token=3),
            Lane(("s", 1), None, 0, 0, 0, "draft", topk=0, compare_token=0),
        ]
        reads = _readout_batch(logits, lanes)
        self.assertEqual([reads[lane.key].token for lane in lanes], [1, 2, 2, 1])
        self.assertEqual([reads[lane.key].advantage for lane in lanes], [None, None, 1.0, 6.0])
        for i, k in ((0, 2), (2, 1)):
            p, ids = logits[i].float().softmax(dim=-1).topk(k)
            self.assertEqual(reads[lanes[i].key].top, tuple(zip(ids.tolist(), p.tolist())))
        self.assertFalse(reads[lanes[1].key].top or reads[lanes[3].key].top)

    def test_top2_and_exact_third_rank_incumbent_gap_share_one_readout(self):
        logits = torch.tensor([[1., .98, .75, -.5], [.5, .625, .1, 0]], dtype=torch.float32)
        lanes = [Lane(('a', 0), None, 0, 0, 1, 'draft', topk=2, compare_token=2),
                 Lane(('b', 0), None, 0, 0, 2, 'draft', topk=2, compare_token=0)]
        reads = _readout_batch(logits, lanes)
        self.assertEqual(reads[('a', 0)].advantage, .25)
        self.assertEqual(reads[('b', 0)].advantage, .125)
        self.assertEqual([token for token, _ in reads[('a', 0)].top], [0, 1])
        # A Top1/Top2 proxy would wrongly hold the third-ranked incumbent.
        self.assertLess(float(logits[0, 0] - logits[0, 1]), .125)
        self.assertGreater(reads[('a', 0)].advantage, .125)


@skipUnless(os.environ.get("RECURRENT_OURO_CHECKPOINT"), "Set RECURRENT_OURO_CHECKPOINT for the CUDA smoke test")
class OuroCheckpointTests(TestCase):
    def test_heterogeneous_batch_matches_stock_checkpoint_ar(self):
        path = Path(os.environ["RECURRENT_OURO_CHECKPOINT"]).expanduser()
        self.assertTrue(path.is_dir(), f"Not a local checkpoint directory: {path}")
        self.assertTrue(torch is not None and torch.cuda.is_available(), "CUDA PyTorch is required")
        depth = 4
        budget = 24
        texts = (
            "def fib(n):",
            "The following list repeats a short pattern: 2, 7, 2, 7, 2, 7, 2,",
            "A box contains 48 apples and 12 pears. Half of the apples are removed. "
            "How many pieces of fruit remain? Think step by step.",
        )
        attention = os.environ.get("RECURRENT_OURO_ATTENTION", "sdpa")
        if attention == "sglang_triton":
            reference_python = os.environ["RECURRENT_OURO_REFERENCE_PYTHON"]
            proc = subprocess.run(
                [reference_python, "-c", "import runpy, sys; runpy.run_path(sys.argv.pop(1), run_name='__main__')",
                 __file__, "--stock-ar", str(path), str(budget), *texts],
                check=True, text=True, stdout=subprocess.PIPE,
            )
            prompts, targets = json.loads(proc.stdout.splitlines()[-1])
            from bench.common import UPSTREAM

            sys.path.insert(0, str(UPSTREAM["wfd"]))
            try:
                from src.recursive_models.ouro_wrapper import OuroWrapper

                wrapper = OuroWrapper.from_pretrained(
                    str(path), dtype=torch.float16, attn_implementation="eager",
                )
                model = wrapper.model
            finally:
                sys.path.pop(0)
        else:
            model, prompts, targets = stock_ar(path, budget, texts)
        requests = [
            Request(str(index), tuple(prompt), budget) for index, prompt in enumerate(prompts)
        ]
        self.assertEqual(len({len(req.prompt) for req in requests}), len(requests))
        expected = {r.request_id: tuple(ids) for r, ids in zip(requests, targets, strict=True)}
        rows = len(requests) * 28
        capacity = sum(len(r.prompt) + budget for r in requests) + rows
        executor = OuroExecutor(model, depth, capacity, attention=attention, max_rows=rows)
        policies = (
            ("shared_ar", lambda r: GreedyPipeline(r, depth)),
            ("loopspec_single", lambda r: LoopSpec(r, depth, stride=2)),
            ("loopspec_dual", lambda r: LoopSpec(r, depth, stride=1, second_step=2)),
            ("copyloop_depth1", lambda r: CopyLoop(r, depth, stride=1)),
            ("copyloop_depth2", lambda r: CopyLoop(r, depth, stride=2)),
            ("wavefront_depth1", lambda r: WaveFront(r, depth, draft_depth=1)),
            ("wavefront_depth2", lambda r: WaveFront(r, depth, draft_depth=2)),
            ("loopcache_method1_depth1", lambda r: LoopCacheDynamic(r, depth, draft_depth=1)),
            ("loopcache_method1_depth2", lambda r: LoopCacheDynamic(r, depth, draft_depth=2)),
            ("loopfill_reference", lambda r: LoopFill(r, depth, (1, 2))),
        )
        for name, policy in policies:
            with self.subTest(policy=name):
                report = Runtime(executor, len(requests), rows).run(requests, policy)
                self.assertGreater(report.mixed_forwards, 0)
                self.assertFalse(executor.sequences)
                self.assertEqual(sorted(executor.free), list(range(capacity)))
                for r in requests:
                    with self.subTest(request=r.request_id):
                        self.assertTupleEqual(report.requests[r.request_id].tokens, expected[r.request_id])


@skipUnless(os.environ.get("RECURRENT_OURO_ATTENTION") == "sglang_triton", "Opt-in SGLang CUDA kernel test")
class SGLangIndexedDecodeTests(TestCase):
    def test_ragged_scattered_slots_and_multiple_kv_splits(self):
        from bench.recurrent.sglang_attention import SGLangIndexedDecode

        with torch.inference_mode():
            device, dtype = torch.device("cuda"), torch.float16
            rng = torch.Generator(device=device).manual_seed(581)
            keys, values = (torch.randn((1300, 2, 64), device=device, dtype=dtype, generator=rng)
                            for _ in range(2))
            q = torch.randn((3, 1, 4, 64), device=device, dtype=dtype, generator=rng)
            route = (list(range(7, 12)), list(range(17, 1234, 2)), [1200, 40, 1007])
            kernel = SGLangIndexedDecode(device, dtype, 4, 64, max_rows=5)
            meta = kernel.prepare(route)
            self.assertEqual(meta[2].tolist(), [1, 3, 1])
            actual = kernel.forward(q, keys, values, meta)
            for i, indices in enumerate(route):
                k, v = (pool[indices].transpose(0, 1).repeat_interleave(2, dim=0).float()
                        for pool in (keys, values))
                qr = q[i, 0].float()
                probabilities = (torch.einsum("hd,hld->hl", qr, k) / 8).softmax(dim=-1)
                expected = torch.einsum("hl,hld->hd", probabilities, v)
                torch.testing.assert_close(actual[i, 0].float(), expected, rtol=2e-3, atol=7e-4)


def stock_ar(path, budget, texts):
    from bench.worker import ReferenceRuntime

    ref = ReferenceRuntime({"model": "ouro-1.4b", "total_depth": 4, "dtype": "float16"}, str(path))
    prompts = [ref.tokenizer(text, add_special_tokens=False).input_ids for text in texts]
    with torch.inference_mode():
        target = [ref.generate(ids, budget=budget)["token_ids"][0] for ids in prompts]
    return ref.model, prompts, target


if __name__ == "__main__" and sys.argv[1:2] == ["--stock-ar"]:
    _, prompts, targets = stock_ar(sys.argv[2], int(sys.argv[3]), sys.argv[4:])
    print(json.dumps((prompts, targets)))
