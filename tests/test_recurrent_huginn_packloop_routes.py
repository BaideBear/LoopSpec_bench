"""Check real Huginn routing and PackLoop metadata with a fixed-logit CPU oracle."""
from collections import Counter
from hashlib import sha256
from itertools import accumulate
import json
import os
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import TestCase, skipIf, skipUnless
from unittest.mock import patch

from bench.common import MODELS, digest, read_json
from bench.recurrent.benchmark import run_arm
from bench.recurrent.matrix import (
    CONFIG, HUGINN_DEPTH, HUGINN_INITIAL_STATE, historical_records, independent_batches, load_reference,
    sha256_file, verify_expanded_inputs, verify_reference_job,
)
from bench.recurrent.packloop import PackLoopEOQ
from bench.recurrent.runtime import Request, Runtime
import test_recurrent_sglang_huginn as huginn


torch = huginn.torch


class FixedRouteOracle(huginn._RecordingBridge):
    def __init__(self, test, requests, outputs, max_rows, capacity, packed):
        super().__init__(test)
        from bench.recurrent.sglang_compat import SGLangRecurrentDecode
        from bench.recurrent.sglang_native_packloop import NativePackLoop

        self.requests, self.outputs, self.packed = requests, outputs, packed
        self.prompt_owners = {r.prompt: rid for rid, r in requests.items()}
        test.assertEqual(len(self.prompt_owners), len(requests))
        self.alt_token = 1 + max(t for seq in (*self.prompt_owners, *outputs.values()) for t in seq)
        self.owner = {}
        self.counters, self.trace = Counter(), sha256()
        stage = self.stage = object.__new__(SGLangRecurrentDecode)
        context = max(len(r.prompt) + r.max_new_tokens for r in requests.values())
        stage.mapping = torch.zeros((max_rows + 1, context), dtype=torch.int32)
        stage.row_ids = torch.arange(1, max_rows + 1)
        stage.batch_type = NS
        stage.mode, stage.extend_mode, stage.capture_mode, stage.spec_algorithm = "decode", "extend", None, None
        stage.kv_capacity = HUGINN_DEPTH * capacity
        self.adapter = NativePackLoop(NS(forward_extend=None, max_kv_splits=8), None)

    def _prefill(self, role, batch):
        super()._prefill(role, batch)
        for tokens, slots in batch:
            rid = self.prompt_owners[tuple(tokens)]
            self.owner.update(((role, slot), rid) for slot in slots)

    def _decode(self, role, rows):
        super()._decode(role, rows)
        self.owner.update(((role, row.kv_path[-1]), row.request_id) for row in rows)
        for row in rows:
            self.test.assertTrue(all(self.owner[role, slot] == row.request_id for slot in row.kv_path))

    def core_lanes(self, lanes, rows, hidden, injected):
        from bench.recurrent.sglang_compat import pack_causal_lanes
        from bench.recurrent.sglang_native_packloop import MIN_BLOCK, SPLIT_TILE

        test = self.test
        test.assertTrue(all(lane.pack is self.packed for lane in lanes))
        if self.packed:
            chains = pack_causal_lanes(lanes, rows)
            batch = self.stage._stage_extend(chains)
            writes = batch.out_cache_loc.tolist()
            paths = []
            for mapping_row, prefix, count, start in zip(
                    batch.req_pool_indices.tolist(), batch.extend_prefix_lens_cpu, batch.extend_seq_lens_cpu,
                    batch.extend_start_loc.tolist(), strict=True):
                history = self.stage.mapping[mapping_row, :prefix].tolist()
                paths.extend(tuple(history + writes[start:start + i + 1]) for i in range(count))
            self.counters["multicell_packs"] += sum(len(chain.writes) > 1 for chain in chains)
            groups, slots, ptr, splits = self.adapter.prepare(chains, self.stage.mapping.device)
            slots = slots.tolist()
            grouped_paths = [None] * len(rows)
            for base, query, length, count, stride in groups.tolist():
                for j in range(count):
                    test.assertIsNone(grouped_paths[query + j])
                    visible = length + j
                    grouped_paths[query + j] = tuple(slots[base:base + visible])
                    split_count = (visible + SPLIT_TILE - 1) // SPLIT_TILE
                    unit = split_count * MIN_BLOCK
                    test.assertEqual(stride, ((visible + unit - 1) // unit) * MIN_BLOCK)
            test.assertEqual(grouped_paths, paths)
            test.assertEqual(ptr.tolist(), list(accumulate(map(len, paths), initial=0)))
            test.assertEqual(splits.tolist(), [(len(path) + SPLIT_TILE - 1) // SPLIT_TILE for path in paths])
        else:
            batch = self.stage._stage(rows)
            paths = [tuple(self.stage.mapping[i, :n].tolist())
                     for i, n in zip(batch.req_pool_indices.tolist(), batch.seq_lens_cpu.tolist(), strict=True)]
        test.assertEqual(paths, [row.kv_path for row in rows])
        test.assertEqual(batch.positions.tolist(), [row.position for row in rows])
        test.assertEqual(batch.input_ids.tolist(), [row.token for row in rows])
        test.assertEqual(batch.out_cache_loc.tolist(), [path[-1] for path in paths])
        self.trace.update(bytes.fromhex(digest([(lane.key, lane.parent, lane.loop, path)
                                                for lane, path in zip(lanes, paths, strict=True)])))
        self.counters["core_passes"] += 1
        self.counters["core_rows"] += len(rows)
        self.counters["max_visible_kv"] = max(self.counters["max_visible_kv"], max(map(len, paths)))
        self._decode("recurrent", rows)
        return NS(hidden=hidden + 10)

    def coda(self, hidden, *, rows=None, batch=None):
        if batch is not None:
            self._prefill("post", batch)
            positions = accumulate(len(tokens) for tokens, _ in batch)
            items = [(self.prompt_owners[tuple(tokens)], tuple(tokens), int(hidden[end - 1, 0]) // 10)
                     for (tokens, _), end in zip(batch, positions, strict=True)]
        else:
            self._decode("post", rows)
            items = [(row.request_id, tuple(self.written["post", slot][1] for slot in row.kv_path), int(h[0]) // 10)
                     for row, h in zip(rows, hidden, strict=True)]
        selected = []
        for rid, prefix, level in items:
            prompt, expected = self.requests[rid].prompt, self.outputs[rid]
            index = len(prefix) - len(prompt)
            self.test.assertEqual(prefix[:len(prompt)], prompt)
            self.test.assertGreaterEqual(index, 0)
            # Only the target oracle on the canonical path matches the frozen output.
            on_path = index < len(expected) and prefix[len(prompt):] == expected[:index]
            miss = level < HUGINN_DEPTH and (index + len(prompt)) % 3 == 0
            selected.append(expected[index] if on_path and not miss else self.alt_token)
            self.counters["draft_misses"] += int(on_path and miss)
        logits = torch.zeros((len(selected), self.alt_token + 1))
        logits[torch.arange(len(selected)), selected] = 1.
        return logits

    @staticmethod
    def _state(tokens):
        # Keep token identities in slot records, and depth in a separate state.
        count = sum(map(len, tokens))
        return NS(hidden=torch.zeros((count, 1), dtype=torch.long), injected=torch.zeros((count, 1), dtype=torch.long))


@skipIf(torch is None, "Requires torch CPU")
class PackedHuginnRoutes(TestCase):
    def compare(self, rows, outputs, max_rows, capacity, coda_depths, *, draft=8, gate=None):
        requests = {r.request_id: r for r in rows}
        traces = {}
        for packed in (True, False):
            oracle = FixedRouteOracle(self, requests, outputs, max_rows, capacity, packed)
            executor = huginn.HuginnTimelineTests.executor(HUGINN_DEPTH, capacity, coda_depths, oracle)
            free = set(executor.free)
            shapes, admissions = [], []

            def cost(contexts, width):
                shapes.append((len(contexts), min(contexts), max(contexts), sum(contexts), width))
                # Keep ready lanes below the EOQ threshold for the high-cost control.
                return gate, 32.0

            with patch.object(executor, "retain", wraps=executor.retain) as retention:
                runtime = Runtime(executor, len(rows), max_rows)
                if gate is None:
                    arm = "packloop_fixed_packed" if packed else "packloop_fixed_split"
                    result, _ = run_arm(runtime, rows, arm, draft, target_depth=HUGINN_DEPTH)
                else:
                    eoq = PackLoopEOQ(HUGINN_DEPTH, draft, cost, narrow_at=len(rows), packed=packed, screen_all=False,
                                     device_pass_times=lambda: (1.0,), on_admission=admissions.append)
                    result = runtime.run(rows, eoq.make_policy, batch_policy=eoq)
            self.assertEqual({rid: out.tokens for rid, out in result.requests.items()}, outputs)
            self.assertEqual(result.max_forward_requests, len(rows))
            self.assertGreater(oracle.counters["draft_misses"], 0)
            self.assertFalse(executor.sequences or executor.request_coda_groups)
            self.assertEqual((set(executor.free), len(executor.free)), (free, capacity))
            events = [call.args[0] for call in retention.call_args_list]
            cancelled = sum(len(event.discarded) for event in events)
            self.assertGreater(cancelled, 0)
            traces[packed] = dict(paths_sha256=oracle.trace.hexdigest(),
                                  retention_sha256=digest([(e.verified, sorted(e.discarded)) for e in events]),
                                  discarded=cancelled, **oracle.counters)
            if gate is not None:
                self.assertEqual(len(shapes), len(admissions))
                for (active, low, high, total, width), admission in zip(shapes, admissions, strict=True):
                    self.assertEqual((active, width), (admission.active_requests, admission.width))
                    self.assertLessEqual(low * active, total)
                    self.assertLessEqual(total, high * active)
                if gate < 0.4:
                    self.assertTrue(all(a.pipeline for a in admissions))
                else:
                    self.assertTrue(any(not a.pipeline for a in admissions))
                    self.assertTrue(any(a.release == "hold" for a in admissions))
                traces[packed].update(
                    admission_shapes_sha256=digest(shapes),
                    release_counts=dict(Counter(a.release for a in admissions)),
                    active_shape_counts=[
                        dict(active=active, width=width, passes=passes)
                        for (active, width), passes in sorted(Counter((s[0], s[-1]) for s in shapes).items())
                    ],
                    context_min=min(s[1] for s in shapes), context_max=max(s[2] for s in shapes),
                    context_total_max=max(s[3] for s in shapes),
                )
        multicell_packs = traces[True].pop("multicell_packs")
        self.assertGreater(multicell_packs, 0)
        self.assertEqual(traces[True], traces[False])
        return dict(traces[True], multicell_packs=multicell_packs)

    def test_fixed_logits_ragged_pack_and_split_share_original_routes(self):
        prompts = ((1, 2, 3, 1, 2, 3), (2, 3, 1, 2, 3, 1, 2), (3, 1, 2, 3, 1))
        rows = [Request(f"r{i}", p, 13) for i, p in enumerate(prompts)]
        outputs = {r.request_id: tuple(1 + (r.prompt[-1] + i) % 3 for i in range(13)) for r in rows}
        self.compare(rows, outputs, 128, 120, (8, 32))

    def test_adaptive_huginn_ragged_routes_under_pipeline_and_eoq(self):
        rows = [Request(f"r{i}", (1, 2) * (i + 1), 20 + i) for i in range(4)]
        outputs = {r.request_id: tuple(1 + i % 3 for i in range(r.max_new_tokens)) for r in rows}
        for draft in (4, 8):
            with self.subTest(draft=draft):
                results = [
                    self.compare(rows, outputs, 512, 256, (draft, 32), draft=draft, gate=gate)
                    for gate in (0.05, 0.5)
                ]
                self.assertNotEqual(results[0]["paths_sha256"], results[1]["paths_sha256"])
                for result in results:
                    self.assertTrue(any(p["active"] == len(rows) and p["width"] == 3
                                        for p in result["active_shape_counts"]))
                    self.assertTrue(any(p["active"] < len(rows) and p["width"] == 8
                                        for p in result["active_shape_counts"]))

    def test_fixed_route_oracle_detects_corrupted_staged_positions(self):
        from bench.recurrent.sglang_compat import SGLangRecurrentDecode

        stage_extend = SGLangRecurrentDecode._stage_extend

        def corrupt(bridge, rows):
            result = stage_extend(bridge, rows)
            result.positions = result.positions + 1
            return result

        with patch.object(SGLangRecurrentDecode, "_stage_extend", corrupt), self.assertRaises(AssertionError):
            self.test_fixed_logits_ragged_pack_and_split_share_original_routes()

    @skipUnless(os.environ.get("RECURRENT_HUGINN_B64_SMOKE"), "Set archived A800 smoke inputs")
    def test_frozen_huginn_b64_archived_four_disagreements(self):
        model = "huginn-3.5b"
        archive, assets, reference = (Path(os.environ[f"RECURRENT_HUGINN_B64_{key}"])
                                      for key in ("SMOKE", "ASSETS", "REFERENCE"))
        report, config = read_json(archive), read_json(CONFIG)
        checkpoint = read_json(assets / "models" / MODELS[model] / "benchmark_manifest.json")
        manifest = checkpoint["manifest_sha256"]
        self.assertTrue(checkpoint["weights_verified"])
        self.assertEqual((report["workload"], report["batch"], report["smoke_tokens"], report["model_manifest_sha256"]),
                         ("independent", 64, 6, manifest))
        self.assertEqual(report["input_manifest"], config["independent_cohort_sha256"])
        historical, _ = historical_records(config, assets, model, manifest)
        job = verify_reference_job(reference, model, "bfloat16", config["tokens"])
        records = load_reference(reference, model, manifest, config["tokens"], job_id=job["id"],
                                 initial_state=HUGINN_INITIAL_STATE)
        verify_expanded_inputs(config, job, records, model)
        cases = independent_batches(records, historical, config["datasets"], config["independent_samples_per_dataset"], 64)
        samples = tuple(report["samples"])
        self.assertIn(samples, cases)
        budget = report["smoke_tokens"]
        rows = [Request(f"{key}/{j}", records[key][0], budget) for j, key in enumerate(samples)]
        outputs = {r.request_id: records[key][1][:budget] for r, key in zip(rows, samples, strict=True)}
        mismatches = report["arms"]["packloop_fixed_packed"]["mismatched"]
        self.assertEqual(len(mismatches), 4)
        self.assertTrue(set(mismatches) <= outputs.keys())
        traces = self.compare(rows, outputs, report["max_rows"], report["logical_slots"], tuple(report["coda_depths"]))
        print(json.dumps(dict(kind="huginn_b64_packloop_fixed_logit_routes", diagnostic_only=True,
                              archive_sha256=sha256_file(archive), reference_sha256=sha256_file(reference),
                              batch=len(rows), budget=budget, archived_mismatches=mismatches, **traces), sort_keys=True))

        for draft in (4, 8):
            for gate in (0.05, 0.5):
                adaptive = self.compare(rows, outputs, report["max_rows"], report["logical_slots"],
                                        (draft, HUGINN_DEPTH), draft=draft, gate=gate)
                print(json.dumps(dict(kind="huginn_b64_packloop_adaptive_fixed_logit_routes", diagnostic_only=True,
                                      archive_sha256=sha256_file(archive), reference_sha256=sha256_file(reference),
                                      batch=len(rows), budget=budget, draft=draft, simulated_fn_seconds=gate,
                                      **adaptive), sort_keys=True))
