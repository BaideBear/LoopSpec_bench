"""Native Huginn GPU executor for a common document and independent suffixes.

Input head, four exact recurrent iterations and output head use distinct CUDA
graphs. All three use the same projection shapes for all scheduler policies.
"""
import hashlib
import os
from pathlib import Path
import sys

import torch

from bench.common import digest, read_json
from bench.depth_probe import DenseTargetCache
from bench.huginn_state import state_bank
from scripts.probe_huginn_trajectory import fork_cache, check_cache
from document_inputs import make_batch
from document_attention import Attention, plan


def load_model(path):
    from transformers import AutoModelForCausalLM
    from transformers.modeling_utils import PreTrainedModel
    original = PreTrainedModel.get_expanded_tied_weights_keys

    def expand(self, all_submodels=False):
        tied = getattr(self, "_tied_weights_keys", None)
        if isinstance(tied, list):
            self._tied_weights_keys = {
                k: "transformer.wte.weight" if k == "lm_head.weight" else k for k in tied
            }
        return original(self, all_submodels=all_submodels)

    PreTrainedModel.get_expanded_tied_weights_keys = expand
    try:
        return AutoModelForCausalLM.from_pretrained(
            str(path), trust_remote_code=True, dtype=torch.bfloat16, attn_implementation="eager"
        ).cuda().eval()
    finally:
        PreTrainedModel.get_expanded_tied_weights_keys = original


class Engine:
    def __init__(self, meta, tail=32, width=2, offset=0, joint=False, workload="sheet", defer=False,
                 stream_batch=None, request_slots=None, final_band=False):
        # Use exactly the same split prefill as the independent sheet02 control.
        base = Path(os.environ["LOOP_ROOT"]) / "runtime"
        model_dir = base / "models/Huginn-3.5B"
        cohort = base / "data/loopspec_bench/cohort.json"
        manifest = read_json(model_dir / "benchmark_manifest.json")
        assert manifest["weights_verified"] and manifest["manifest_sha256"] == meta["model_manifest_sha256"]
        assert hashlib.sha256(cohort.read_bytes()).hexdigest() == meta["cohort_sha256"]
        if request_slots is not None:
            assert stream_batch is not None and request_slots==len(stream_batch.ids)
        self.n = n = meta["datasets"]["gsm8k"] if request_slots is None else request_slots
        assert 0 < n <= 16 and width * n <= tail
        self.width = width
        self.joint = joint
        self.defer = defer
        self.narrow = False
        self.head_skip = {}
        self.streaming = stream_batch is not None
        if self.streaming:
            assert defer and joint and len(stream_batch.ids)>=n
        self.batch = batch = stream_batch if self.streaming else make_batch(cohort, model_dir, offset, n, workload)
        batch.validate(tail)
        self.ids = batch.ids[:n]
        self.document = digest(batch.docs[0])
        assert meta["math_sdpa"]
        if not self.streaming and not offset and workload in ("sheet","copies"):
            assert self.document == meta["shared_prefix_sha256"]
        self.lengths = list(map(len, batch.suffixes[:n]))
        self.tail = tail
        self.s = max(1, max(map(len,batch.docs)))
        self.m = m = load_model(model_dir)
        self.tr = tr = m.transformer
        assert len(tr.core_block) == 4 and len(tr.coda) == len(tr.prelude) == 2
        assert m.config.test_time_noise == 0 and m.config.n_embd == 5280
        self.rotate = sys.modules[m.__class__.__module__].apply_rotary_emb_complex_like
        self.bank = state_bank(2048, 5280, m.config.init_values["std"], m.emb_scale,
                               meta["seed"], "cuda", m.dtype)
        if final_band:
            assert self.streaming and request_slots and len(batch.docs)==n and joint and defer
        self.final_band=final_band
        self.att = att = Attention(n, tail, self.s, width, len(batch.docs), final_band=final_band)
        self.route(batch.owners[:n])
        self.states = torch.zeros((att.slots, 5280), dtype=m.dtype, device="cuda")
        self.embeds = torch.zeros_like(self.states)
        slots = list(range(130)) + [-1, -2]

        def prefill(tokens, pos, cache):
            return m(input_ids=torch.tensor([tokens], device="cuda"), num_steps=32,
                     use_cache=True, past_key_values=cache,
                     input_states=self.bank[:, pos:pos + len(tokens)].clone(),
                     cache_position=torch.arange(pos, pos + len(tokens), device="cuda"))

        self.seeds = [None] * n
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            for doc, tokens in enumerate(batch.docs):
                common = DenseTargetCache()
                size = len(tokens)
                if not size:
                    assert self.defer
                    # All document lanes are masked. NaNs expose any illicit read.
                    for buf in att.prefix:
                        buf[doc * 132:(doc + 1)*132].fill_(float("nan"))
                else:
                    prefill(tokens, 0, common)
                    check_cache(common, size, set(slots))
                    for target, src in zip(att.prefix, (common.key_cache, common.value_cache)):
                        for i, key in enumerate(slots):
                            target[132 * doc + i, :, :size].copy_(src[key][0])
                for rid, suffix in enumerate(batch.suffixes[:n]):
                    if batch.owners[rid] != doc:
                        continue
                    if defer:
                        self.seeds[rid] = suffix[-1]
                        self.lengths[rid] -= 1
                        continue
                    private = fork_cache(common)
                    logits = prefill(suffix, size, private).logits[0, -1]
                    self.seeds[rid] = int(logits.argmax())
                    check_cache(private, size + len(suffix), set(slots))
                    for target, src in zip(att.private, (private.key_cache, private.value_cache)):
                        for i, key in enumerate(slots):
                            start = i * att.slots + rid * tail
                            target[start:start + len(suffix)].copy_(src[key][0, :, size:].transpose(0, 1))
                    del private
                del common
        assert all(t is not None for t in self.seeds)
        self.graphs = {}
        self.split = False
        self.reset_stats()

    def route(self, owners):
        # Pointer changes only, outside timed runs. A transcript may use
        # another physical copy only when all prefix tokens agree.
        assert len(owners) == self.n
        assert all(0 <= o < len(self.batch.docs) and self.batch.docs[o] == self.batch.docs[orig]
                   for o, orig in zip(owners, self.batch.owners[:self.n], strict=True))
        self.owners = tuple(owners)
        pairs = [[o,len(self.batch.docs[o])] for o in owners]
        if self.final_band:
            pairs.append([self.n,self.s])
        self.att.routes.copy_(torch.tensor(pairs+[[0,1]]))

    def bind(self, assignments):
        """Rebind completed slots to cached documents before the next prelude.

        Each new private position must be initialized by a prelude. Only its
        current request's causal prefix is addressable, even on a dirty slot.
        """
        assert self.streaming and assignments and not self.final_band
        owners=list(self.owners)
        for slot,request in assignments.items():
            assert 0 <= slot < self.n and 0 <= request < len(self.batch.ids)
            owners[slot]=self.batch.owners[request]
        self.owners=tuple(owners)
        routes=[[o,len(self.batch.docs[o])] for o in owners]+[[0,1]]
        self.att.routes.copy_(torch.tensor(routes))

    def reset_stats(self):
        self.calls = dict(pre=0, core=0, head=0)
        self.packs = dict(pre=0, core=0, head=0)
        self.counts = dict(pre=0, core=0, head=0)

    def block(self, x, block, freq, table):
        a = block.attn
        q, k, v = (z.view(1, len(table), 55, 96)
                   for z in a.Wqkv(block.norm_1(x)).split(a.chunks, dim=-1))
        qb, kb = a.qk_bias.split(1, dim=0)
        q, k = self.rotate((q + qb).to(q.dtype), (k + kb).to(k.dtype), freq)
        y = self.att(table, q[0], k[0], v[0])
        x = block.norm_2(a.proj(y.reshape_as(x)) + x)
        table[:, 3].add_(1)
        return block.norm_4(block.mlp(block.norm_3(x)) + x)

    def stage(self, name, inputs):
        table = inputs.clone()
        idx = table[:, 0]
        lens = self.att.routes[:, 1].index_select(0, idx // self.tail)
        pos = table[:, 1] + lens - 1
        freq = self.m.freqs_cis.index_select(1, pos)
        tr = self.tr
        if name == "pre":
            e = tr.wte(table[:, 2].unsqueeze(0)) * self.m.emb_scale
            for block in tr.prelude:
                e = self.block(e, block, freq, table)
            self.embeds.index_copy_(0, idx, e[0])
            self.states.index_copy_(0, idx, self.bank[0].index_select(0, pos))
            return
        x = self.states.index_select(0, idx).unsqueeze(0)
        if name == "core":
            e = self.embeds.index_select(0, idx).unsqueeze(0)
            for _ in range(4):
                x = tr.adapter(torch.cat((x, e), dim=-1))
                for block in tr.core_block:
                    x = self.block(x, block, freq, table)
            self.states.index_copy_(0, idx, x[0])
            return
        assert name == "head"
        # Column 2 is unused by coda. For a provisional readout it holds
        # a left boundary inside the private tail. Absolute RoPE, write
        # slots and common-document attention remain unchanged.
        table[:, 1].sub_(table[:, 2])
        x = tr.ln_f(x)
        for block in tr.coda:
            x = self.block(x, block, freq, table)
        return self.m.lm_head(tr.ln_f(x))[0].argmax(-1)

    def capture(self):
        # Warm and capture only on dummy rows. Never overwrite prefill KV.
        for key in (("pre", "core", "head", "head_small") if self.joint else ("pre", "core", "head")):
            name = "head" if key == "head_small" else key
            capacity = self.n * (self.width if name == "core" or (key == "head" and self.joint) or (self.streaming and name=="pre") else 1)
            data = [[self.att.nreq * self.tail + i, 0, 0, 0, 0, 0] for i in range(capacity)]
            buf = torch.tensor(data, device="cuda")
            for _ in range(2):
                self.stage(name, buf)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                output = self.stage(name, buf)
            self.graphs[key] = (graph, buf, output)
        torch.cuda.synchronize()

    def run(self, name, rows):
        graph, buf, output = self.graphs["head_small" if name == "head" and self.narrow else name]
        owners=self.owners
        if self.final_band:
            allowed={"pre":(), "core":(98,114), "head":(130,)}[name]
            assert all(0<=rid<self.n or (rid==self.n and layer in allowed)
                       for rid,_,_,layer in rows)
            owners=(*owners,self.n)
        order = sorted(range(len(rows)), key=lambda i: (rows[i][3],owners[rows[i][0]]))
        rows = [rows[i] for i in order]
        data, count = plan(rows, len(buf), self.att.nreq, self.tail, self.split, owners)
        if name == "head":
            for row, (rid, length, _, _) in zip(data,rows):
                skip = self.head_skip.get((rid,length),self.head_skip.get(rid,0))
                if not 0 <= skip < length:
                    raise ValueError("unreadable coda window")
                row[2] = skip
        self.calls[name] += 1
        self.packs[name] += count
        self.counts[name] += len(rows)
        buf.copy_(torch.tensor(data, dtype=torch.long))
        graph.replay()
        if output is not None:
            restored = [None]*len(rows)
            for idx, value in zip(order,output[:len(rows)].tolist(),strict=True):
                restored[idx] = value
            return restored
