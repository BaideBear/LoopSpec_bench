"""Drive SGLang's normal scheduling loop with local tokenized input and output.

One process on n33. Replaces only IPC with a timed source and sink. The
scheduler owns actual queue management, prefill fusion, KV reservation,
commit, retirement and user-visible token packets up to detokenization.
"""

from array import array
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace
import time
import torch

from boundary import panel, FirstBlock
from harness import worker, allocate
from matched import fingerprint
from serving_rounds import ServingRounds


def request(i, ids, tokens, run):
    from sglang.srt.managers.io_struct import TokenizedGenerateReqInput
    from sglang.srt.sampling.sampling_params import SamplingParams

    params = SamplingParams(
        temperature=0.0, max_new_tokens=tokens, ignore_eos=True, stream_interval=1
    )
    params.normalize(None)
    assert params.top_k == 1
    return TokenizedGenerateReqInput(
        rid=f"lc-{run}-{i}",
        input_text=None,
        input_ids=array("q", ids),
        input_embeds=None,
        mm_inputs=None,
        token_type_ids=None,
        sampling_params=params,
        return_logprob=False,
        logprob_start_len=-1,
        top_logprobs_num=0,
        token_ids_logprob=None,
        stream=True,
    )


class Sink:
    def __init__(self, items, arrivals, limit):
        self.index = {r.rid: i for i, r in enumerate(items)}
        self.ledger = [[] for _ in items]
        self.arrivals = arrivals
        self.limit = limit
        self.done = set()
        self.packets = []

    def now(self):
        return 1000 * (time.perf_counter() - self.start)

    def send_output(self, batch, *_):
        stamp = self.now()
        payload = []
        for rid, tokens, reason in zip(
            batch.rids, batch.output_ids, batch.finished_reasons, strict=True
        ):
            i = self.index[rid]
            assert i not in self.done and stamp >= self.arrivals[i]
            self.ledger[i].extend(tokens)
            assert len(self.ledger[i]) <= self.limit
            if reason is not None:
                assert len(self.ledger[i]) == self.limit, (rid, reason, len(self.ledger[i]))
                self.done.add(i)
            if tokens:
                payload.append([i, len(tokens)])
        if payload:
            self.packets.append([stamp, payload])


def drive(s, bridge, policy, prompts, args, repetition):
    bridge.select(policy)
    requests = [request(i, q, args.tokens, repetition) for i, q in enumerate(prompts)]
    due = [(i // args.wave) * args.interval_ms for i in range(len(prompts))]
    sink = Sink(requests, due, args.tokens)
    s.output_streamer.send_to_detokenizer = sink
    before = bridge.sizes()
    available = s.token_to_kv_pool_allocator.available_size()
    idx = 0
    batches = []
    arrival = []
    torch.cuda.synchronize()
    sink.start = time.perf_counter()
    while len(sink.done) < len(requests):
        t = sink.now()
        j = idx
        while j < len(requests) and due[j] <= t:
            j += 1
        if j > idx:
            arrival.extend([t] * (j - idx))
        s.process_input_requests(requests[idx:j])
        idx = j
        plan = s.get_next_batch_to_run(running_batch=s.running_batch, last_batch=s.last_batch)
        s.running_batch = plan.running_batch
        batch = plan.batch_to_run
        s.cur_batch_for_debug = batch
        if batch:
            n = len(batch.reqs)
            phase = "decode" if batch.forward_mode.is_decode() else "extend"
            result = s.run_batch(batch)
            s.process_batch_result(batch, result)
            batches.append([phase, n, sink.now()])
        else:
            assert idx < len(requests) and len(sink.done) == idx, ("stalled", idx, len(sink.done))
            time.sleep(max(0, due[idx] - sink.now()) / 1000)
        s.last_batch = batch
        assert len(batches) <= len(prompts) * (args.tokens + 1)
    # Flush the last batch as a normal idle iteration would, outside timing.
    plan = s.get_next_batch_to_run(running_batch=s.running_batch, last_batch=s.last_batch)
    s.running_batch = plan.running_batch
    s.last_batch = s.cur_batch_for_debug = None
    assert plan.batch_to_run is None and not s.waiting_queue and s.running_batch.is_empty()
    torch.cuda.synchronize()
    free = s.token_to_kv_pool_allocator.available_size()
    assert available == free, (available, free)
    assert idx == len(prompts)
    stats = dict(
        sha=fingerprint(sink.ledger),
        free=free,
        scheduled=due,
        ingress=arrival,
        packets=sink.packets,
        batches=batches,
        actions=bridge.actions.copy(),
        counts=dict(bridge.stats),
        graphs_before=before,
        graphs_after=bridge.sizes(),
    )
    print(
        "SCHEDULE",
        repetition,
        policy,
        stats["sha"][:10],
        round(sink.packets[-1][0], 2),
        stats["counts"],
        before,
        bridge.sizes(),
        flush=True,
    )
    return stats, sink.ledger


def check(bridge, prompts, limit, outputs):
    rows = allocate(bridge.runtime, [max(map(len, prompts)) + limit] * 4)
    errors = {}
    for sig, ledger in outputs.items():
        bad = []
        for i in range(0, len(prompts), 4):
            qs = prompts[i : i + 4]
            test = FirstBlock(bridge.single, rows[: len(qs)], qs, SimpleNamespace(tokens=limit))
            bad.extend([i + j, k] for j, k in test.check(ledger[i : i + 4]))
        errors[sig] = bad
    return errors


def run(s, args):
    methods = args.methods.split(",")
    bridge = ServingRounds(s, methods)
    s.draft_worker.rounds = bridge
    prompts = panel(args)[0][2]
    data = dict(
        config=vars(args),
        input_sha=fingerprint(prompts),
        lengths=list(map(len, prompts)),
        deterministic=True,
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        order=[],
        results={k: [] for k in methods},
        warm={},
    )
    ledgers = {}
    for j in range(-1, args.pairs):
        order = methods if j <= 0 or j % 2 == 0 else methods[::-1]
        if j >= 0:
            data["order"].append(order)
        for k in order:
            stats, ledger = drive(
                s,
                bridge,
                k,
                prompts,
                args,
                len(ledgers) + len(data["warm"]) + sum(map(len, data["results"].values())),
            )
            ledgers[stats["sha"]] = ledger
            if j < 0:
                data["warm"][k] = stats
            else:
                data["results"][k].append(stats)
            Path(args.output + ".part").write_text(json.dumps(data, separators=(",", ":")) + "\n")
    data["target_disagreements"] = check(bridge, prompts, args.tokens, ledgers)
    data["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    print("CHECK", len(ledgers), sum(map(len, data["target_disagreements"].values())), flush=True)
    Path(args.output).write_text(json.dumps(data, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=48, help="Total input requests. 32 active slots.")
    p.add_argument("--offset", type=int, default=64)
    p.add_argument("--tokens", type=int, default=96)
    p.add_argument("--template", default="cohort", choices=["cohort", "loopmax"])
    p.add_argument("--datasets", default="gsm8k")
    p.add_argument("--methods", default="switch,draft-256-256")
    p.add_argument("--pairs", type=int, default=2)
    p.add_argument("--interval-ms", type=float, default=0)
    p.add_argument("--wave", type=int, default=1)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    args.groups = 1
    assert args.wave > 0 and args.interval_ms >= 0 and args.pairs > 0 and args.tokens >= 16
    assert "," not in args.datasets and len(set(args.methods.split(","))) == len(
        args.methods.split(",")
    )
    assert os.environ.get("RECLAIM_DETERMINISTIC") == "1"
    try:
        scheduler = worker(capacity=32)
        with torch.inference_mode():
            run(scheduler, args)
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
