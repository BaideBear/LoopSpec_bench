from pathlib import Path
import os
import sys
from unittest import TestCase, skipUnless

from bench.common import UPSTREAM
from bench.recurrent.packloop_calibration import (
    AttentionCosts, LAYOUT_SCHEMA, LAYOUTS, SCHEMA, calibration_rows, layout_costs,
)
from bench.recurrent.packloop_timing import CudaPassTimer


class CalibrationTests(TestCase):
    @staticmethod
    def artifact():
        measured = []

        def measure(batch, context, first, end, width):
            measured.append((batch, context, first, end, width))
            return batch * context * width * (end - first)

        rows = calibration_rows((1, 4), (20, 80), (3, 8), 4, 1, 8, measure)
        return (dict(schema=SCHEMA, identity={"gpu_uuid": "example"}, depth=4, draft_depth=1,
                     block=8, batches=[1, 4], contexts=[20, 80], widths=[3, 8], rows=rows), measured)

    def lookup(self, artifact, *, block=8, identity=None):
        return AttentionCosts(artifact, identity=identity or {"gpu_uuid": "example"},
                              depth=4, draft_depth=1, block=block)

    def test_measures_three_layouts_and_keeps_shallow_seconds_out_of_fn(self):
        artifact, measured = self.artifact()
        self.assertEqual(measured[:5], [(1, 20, 1, 4, 8), (1, 20, 0, 4, 3), (1, 20, 0, 1, 3),
                                        (1, 20, 0, 4, 8), (1, 20, 0, 1, 8)])
        self.assertEqual(len(measured), 20)
        costs = self.lookup(artifact)
        self.assertEqual(costs((20,), 3), (1 * 20 * 3 * 3, 1 * 20 * 8 * 3))
        self.assertEqual(costs((80,) * 4, 8), (4 * 80 * 8 * 3,) * 2)

    def test_interpolates_both_axes_and_uses_all_live_contexts(self):
        costs = self.lookup(self.artifact()[0])
        actual = costs((20, 50, 50), 3)
        expected = (3 * 40 * 3 * 3, 3 * 40 * 8 * 3)
        for observed, target in zip(actual, expected, strict=True):
            self.assertAlmostEqual(observed, target)
        self.assertEqual(actual, costs((50, 20, 50), 3))
        for contexts, width in (((), 3), ((80,) * 5, 3), ((19,), 3), ((81,), 3), ((20,), 1)):
            with self.subTest(contexts=contexts, width=width), self.assertRaises(ValueError):
                costs(contexts, width)

    def test_frozen_cell_rejects_legacy_table_and_uses_distinct_layout_costs(self):
        artifact, _ = self.artifact()
        kwargs = dict(identity=artifact["identity"], depth=4, draft_depth=1, block=8)
        with self.assertRaisesRegex(ValueError, "separately measured"):
            layout_costs(artifact, **kwargs, require_measured_layouts=True)
        legacy = layout_costs(artifact, **kwargs, require_measured_layouts=False)
        self.assertIs(legacy["packed"], legacy["split"])

        split_rows = [dict(row, all_seconds=row["all_seconds"] * 3, shallow_seconds=row["shallow_seconds"] * 3,
                           wide_seconds=row["wide_seconds"] * 3)
                      for row in artifact["rows"]]
        two = dict(artifact, schema=LAYOUT_SCHEMA, rows_by_layout={"packed": artifact["rows"], "split": split_rows})
        costs = layout_costs(two, **kwargs, require_measured_layouts=True)
        self.assertEqual(costs["split"]((20,), 3), tuple(3 * v for v in costs["packed"]((20,), 3)))
        with self.assertRaisesRegex(ValueError, "both packed and split"):
            layout_costs(dict(two, rows_by_layout={"packed": artifact["rows"]}), **kwargs,
                         require_measured_layouts=True)

    def test_role_compact_calibration_is_not_interchangeable_with_rectangular(self):
        artifact, _ = self.artifact()
        square = artifact["identity"]
        compact = dict(square, kv_layout="huginn_role_compact")
        table = dict(artifact, schema=LAYOUT_SCHEMA,
                     rows_by_layout={layout: artifact["rows"] for layout in LAYOUTS})
        for measured, requested in ((square, compact), (compact, square)):
            with self.assertRaisesRegex(ValueError, "does not match this engine"):
                layout_costs(dict(table, identity=measured), identity=requested, depth=4, draft_depth=1,
                             block=8, require_measured_layouts=True)
        self.assertEqual(set(layout_costs(dict(table, identity=compact), identity=compact, depth=4, draft_depth=1,
                                         block=8, require_measured_layouts=True)), set(LAYOUTS))

    def test_probe_rows_have_identical_physical_prefixes_and_queries(self):
        try:
            import torch
        except ImportError:
            self.skipTest("requires torch")
        from bench.recurrent.packloop_calibrate import probe_rows
        from bench.recurrent.sglang_compat import SGLangRecurrentDecode

        slots = list(range(1, 41))
        packed, split = [probe_rows(slots, 20, 10, 2, 3, 0, 2, 2, layout) for layout in LAYOUTS]
        self.assertEqual(len(packed), 4)
        self.assertEqual(len(split), 8)
        bridge = SGLangRecurrentDecode.__new__(SGLangRecurrentDecode)
        bridge.row_ids = torch.arange(8)
        bridge.mapping = torch.zeros((8, 10), dtype=torch.int32)
        bridge.kv_capacity = len(slots)
        bridge.mode, bridge.extend_mode, bridge.capture_mode, bridge.spec_algorithm = "d", "e", None, None
        bridge.batch_type = dict
        p = bridge._stage_extend(packed)
        s = bridge._stage(split)
        self.assertEqual(p["out_cache_loc"].tolist(), s["out_cache_loc"].tolist())
        self.assertEqual(p["positions"].tolist(), s["positions"].tolist())
        self.assertEqual(set(s["seq_lens"].tolist()), {4, 5})
        self.assertEqual([row.kv_path for row in split], [
            row.prefix + row.writes[:i] for row in packed for i in range(1, len(row.writes) + 1)
        ])

    def test_refuses_wrong_hardware_wrong_schedule_or_incomplete_artifact(self):
        artifact, _ = self.artifact()
        with self.assertRaisesRegex(ValueError, "does not match"):
            self.lookup(artifact, block=16)
        with self.assertRaisesRegex(ValueError, "does not match"):
            self.lookup(artifact, identity={"gpu_uuid": "another-physical-card"})
        with self.assertRaisesRegex(ValueError, "complete"):
            self.lookup(dict(artifact, rows=artifact["rows"][1:]))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.lookup(dict(artifact, rows=artifact["rows"] + artifact["rows"][:1]))
        with self.assertRaisesRegex(ValueError, "Wide block cost"):
            first, *rest = artifact["rows"]
            self.lookup(dict(artifact, rows=[dict(first, wide_seconds=1), *rest]))
        with self.assertRaisesRegex(ValueError, "recalibrate"):
            self.lookup(dict(artifact, rows=[dict(first, all_seconds=first["shallow_seconds"]), *rest]))

    def test_deep_layout_begins_after_draft_depth(self):
        measured = []

        def measure(*shape):
            measured.append(shape)
            return shape[3] - shape[2]

        calibration_rows([1], [20], [3], 8, 3, 16, measure)
        self.assertEqual(measured, [(1, 20, 3, 8, 16), (1, 20, 0, 8, 3), (1, 20, 0, 3, 3)])

    def test_device_event_samples_wait_without_blocking_or_overwriting(self):
        class Event:
            ready = False

            def record(self, stream):
                self.ready = False

            def query(self):
                return self.ready

            def elapsed_time(self, end):
                assert end.query()
                return 2.5

        start, end = Event(), Event()
        timer = CudaPassTimer(object(), [(start, end)], check_stream=lambda: True)
        timer.begin()
        timer.end()
        self.assertEqual(timer.completed(), ())
        timer.begin()
        timer.end()
        self.assertEqual(timer.dropped, 1)
        self.assertEqual(timer.completed(), ())
        end.ready = True
        self.assertEqual(timer.completed(), (0.0025,))
        timer.begin()
        with self.assertRaisesRegex(ValueError, "one forward"):
            timer.begin()
        timer.end()
        self.assertEqual(timer.completed(), ())


@skipUnless(os.environ.get("RECURRENT_PACKLOOP_CALIBRATION_OURO"),
            "Set RECURRENT_PACKLOOP_CALIBRATION_OURO for the CUDA Graph probe")
class CalibrationCUDA(TestCase):
    def test_cuda_graph_calibrates_without_cache_writes_and_drives_adaptive_runtime(self):
        import torch

        from bench.recurrent.packloop import PackLoopEOQ
        from bench.recurrent.packloop_attention_replay import replay_attention
        from bench.recurrent.packloop_calibrate import AttentionProbe, probe_rows
        from bench.recurrent.policies import GreedyPipeline
        from bench.recurrent.runtime import Request, Runtime
        from bench.recurrent.sglang_ouro import load_sglang_ouro

        self.assertEqual(torch.cuda.device_count(), 1)
        unified = os.environ.get("RECURRENT_PACKLOOP_UNIFIED") == "1"
        sys.path.insert(0, os.environ.get("RECURRENT_LOOPSPEC_REPO", str(UPSTREAM["loopspec"])))
        try:
            model = Path(os.environ["RECURRENT_PACKLOOP_CALIBRATION_OURO"])
            executor = load_sglang_ouro(model, 4, 2 * (256 + 8), 64,
                                        deterministic=unified, unified_decode=unified)
        finally:
            sys.path.pop(0)
        with torch.inference_mode():
            probe = AttentionProbe(executor, 2, 256, 8, 20, 89)
            layer = executor.model.attention_layers["recurrent"][0]
            pool = executor.bridge.runner.token_to_kv_pool
            index = torch.tensor(executor._slot_ids, device=executor.device)
            buffers = pool.get_kv_buffer(layer.layer_id)
            original = [buf.index_select(0, index) for buf in buffers]
            rows = {layout: calibration_rows([1, 2], [8, 256], [3, 8], 4, 1, 8,
                                            lambda *shape, layout=layout: probe(*shape, layout=layout))
                    for layout in LAYOUTS}
            packed = probe_rows(executor._slot_ids, executor.capacity, probe.row_stride, 2, 64, 0, 2, 3,
                                "packed")
            bridge = executor.bridge
            batch = bridge._stage_extend(packed)
            probe.backend.init_forward_metadata(batch)
            q = probe._random((batch.extend_num_tokens, layer.tp_q_head_num * layer.qk_head_dim), probe.dtype)
            k, v = [buf.index_select(0, batch.out_cache_loc) for buf in buffers]
            captured = probe.backend.forward_extend(q, k, v, layer, batch, save_kv_cache=False)
            replay = replay_attention(bridge, packed, [(layer, q, captured)], [0, 7, 11])[layer.layer_id]
            self.assertEqual(replay["packed_extend"], {"changed": [0, 0, 0], "max_abs": [0, 0, 0]})
            self.assertEqual(set(replay), {"decode_flat", "decode_by_offset", "singleton_extend", "packed_extend"})
            if unified:
                self.assertTrue(all(row == replay["packed_extend"] for row in replay.values()))
            for buf, saved in zip(buffers, original, strict=True):
                self.assertTrue(torch.equal(buf.index_select(0, index), saved))
        artifact = dict(schema=LAYOUT_SCHEMA, identity={}, depth=4, draft_depth=1, block=8,
                        batches=[1, 2], contexts=[8, 256], widths=[3, 8], rows_by_layout=rows)
        costs = layout_costs(artifact, identity={}, depth=4, draft_depth=1, block=8, require_measured_layouts=True)
        runtime = Runtime(executor, 2, 64)
        requests = [Request("a", (2, 3, 4) * 4, 24), Request("b", (10, 11) * 5, 16)]
        ar = runtime.run(requests, lambda r: GreedyPipeline(r, 4))
        for layout in LAYOUTS:
            executor.pass_timer = CudaPassTimer.for_device(executor.device)
            eoq = PackLoopEOQ(4, 1, costs[layout], narrow_at=2, packed=layout == "packed",
                              device_pass_times=executor.pass_timer.completed)
            run = runtime.run(requests, eoq.make_policy, batch_policy=eoq)
            self.assertEqual(run.max_forward_requests, 2)
            self.assertGreater(eoq.mean_pass_seconds, 0)
            for r in requests:
                self.assertEqual(run.requests[r.request_id].tokens, ar.requests[r.request_id].tokens)
            self.assertEqual(sorted(executor.free), list(range(executor.capacity)))
