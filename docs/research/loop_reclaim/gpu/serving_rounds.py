"""Use the LoopMax RoundCache contract with row limits on pure decode.

No SGLang/LoopMax file is changed. Keep reserve, padding, stop handling,
fusion, window ownership and the returned scheduler tuple in RoundCache.run.
"""

from collections import Counter
from types import SimpleNamespace

import torch
from decode_budget import Budget


class Combined:
    """Both stages replay inside the finish graph. The front has no work."""

    def replay(self):
        pass


class ServingRounds:
    def __init__(self, scheduler, policies):
        from loopmax.sglang.runtime.rounds import RoundCache

        self.single = single = scheduler.draft_worker.rounds
        assert single.cap == 32 and single.depth == 1 and not scheduler.enable_overlap
        rt = self.runtime = single.runtime
        self.double = RoundCache(rt)
        self.double.depth = 2
        self.policy = "switch"
        self.stats = Counter()
        self.pool = torch.cuda.graph_pool_handle()
        # Use exactly the buffers loaded and reserved by upstream.
        self.original = entry = single._entry(32, 0, 8)
        self.choices = {"switch": entry}
        self.owned = {}
        for policy in policies:
            if policy == "switch":
                continue
            kind, f, d = policy.split("-")
            assert kind in ("draft", "flat", "defer") and int(f) >= int(d) > 32
            assert kind != "defer" or int(f) == 512
            desc = SimpleNamespace(
                rt=rt,
                n=32,
                rows=[0] * 32,
                initial=entry.visible.clone(),
                anchor=entry.anchors.clone(),
                pool=self.pool,
                graphs=self.owned,
                sustain=True,
                visible=entry.visible,
                anchors=entry.anchors,
                remaining=entry.limit,
            )
            Budget.capture(desc, policy, live_rows=entry.rows, serving=True)
            graph, out, _ = self.owned[policy]
            self.choices[policy] = SimpleNamespace(
                load=entry.load, front=Combined(), finishes={0: (graph, out)}
            )
        self.counters = single.counters
        self.actions = []

    def sizes(self):
        return [len(c.graphs) for c in (self.single, self.double)] + [len(self.single.prefills)]

    def select(self, policy):
        # Only change the unpadded size-32 **decode** entry, never a
        # mixed prompt slab. The anchor lives at the same KV location.
        self.single.graphs[32, 0, 8] = self.choices[policy]
        self.policy = policy
        self.stats.clear()
        self.actions.clear()

    def prefill(self, prompt):
        result = self.single.prefill(prompt)
        self.stats["prefill_graph" if result is not None else "prefill_eager"] += 1
        return result

    def run(self, batch, prefixes, remaining, stops, reserve, prompt=None):
        n = len(prefixes)
        source = self.double if n <= 4 else self.single
        counters = source.counters
        before = counters["rounds_2_blocks"]
        value = source.run(batch, prefixes, remaining, stops, reserve, prompt=prompt)
        if value is None:
            mode = "fallback"
        elif counters["rounds_2_blocks"] > before:
            mode = "two"
        elif prompt is None and n == 32 and max(map(len, stops)) <= 8:
            mode = self.policy
        else:
            mode = "one"
        self.actions.append((n, prompt is not None, mode))
        self.stats[("fused_" if prompt is not None else "pure_") + mode] += 1
        return value
