from pathlib import Path
import os
import sys
from unittest import TestCase, skipUnless

from bench.common import UPSTREAM
from bench.recurrent.packloop_calibration import AttentionCosts, SCHEMA, calibration_rows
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
        from bench.recurrent.packloop_calibrate import ExtendAttentionProbe
        from bench.recurrent.policies import GreedyPipeline
        from bench.recurrent.runtime import Request, Runtime
        from bench.recurrent.sglang_ouro import load_sglang_ouro

        self.assertEqual(torch.cuda.device_count(), 1)
        sys.path.insert(0, os.environ.get("RECURRENT_LOOPSPEC_REPO", str(UPSTREAM["loopspec"])))
        try:
            model = Path(os.environ["RECURRENT_PACKLOOP_CALIBRATION_OURO"])
            executor = load_sglang_ouro(model, 4, 2 * (256 + 8), 64)
        finally:
            sys.path.pop(0)
        with torch.inference_mode():
            probe = ExtendAttentionProbe(executor, 2, 256, 8, 20, 89)
            layer = executor.model.attention_layers["recurrent"][0]
            pool = executor.bridge.runner.token_to_kv_pool
            index = torch.tensor(executor._slot_ids, device=executor.device)
            buffers = pool.get_kv_buffer(layer.layer_id)
            original = [buf.index_select(0, index) for buf in buffers]
            rows = calibration_rows([1, 2], [8, 256], [3, 8], 4, 1, 8, probe)
            for buf, saved in zip(buffers, original, strict=True):
                self.assertTrue(torch.equal(buf.index_select(0, index), saved))
        artifact = dict(schema=SCHEMA, identity={}, depth=4, draft_depth=1, block=8,
                        batches=[1, 2], contexts=[8, 256], widths=[3, 8], rows=rows)
        costs = AttentionCosts(artifact, identity={}, depth=4, draft_depth=1, block=8)
        runtime = Runtime(executor, 2, 64)
        requests = [Request("a", (2, 3, 4) * 4, 24), Request("b", (10, 11) * 5, 16)]
        ar = runtime.run(requests, lambda r: GreedyPipeline(r, 4))
        executor.pass_timer = CudaPassTimer.for_device(executor.device)
        eoq = PackLoopEOQ(4, 1, costs, narrow_at=2, device_pass_times=executor.pass_timer.completed)
        run = runtime.run(requests, eoq.make_policy, batch_policy=eoq)
        self.assertEqual(run.max_forward_requests, 2)
        self.assertGreater(eoq.mean_pass_seconds, 0)
        for r in requests:
            self.assertEqual(run.requests[r.request_id].tokens, ar.requests[r.request_id].tokens)
        self.assertEqual(sorted(executor.free), list(range(executor.capacity)))
