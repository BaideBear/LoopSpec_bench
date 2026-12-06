from contextlib import closing, nullcontext
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from bench.recurrent.nsys_window import interval_union, summarize_sqlite, trace_decode_window


class NsightWindowTests(TestCase):
    def test_overlapping_intervals_are_clipped_and_not_double_counted(self):
        total, merged = interval_union([(0, 20), (10, 30), (40, 50), (60, 60)], 5, 45)
        self.assertEqual(total, 30)
        self.assertEqual(merged, [[5, 30], [40, 45]])

    def test_missing_kernel_trace_is_rejected(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "bad.sqlite"
            sqlite3.connect(path).close()
            with self.assertRaisesRegex(ValueError, "Missing GPU"):
                summarize_sqlite(path)

    def test_kernel_union_and_launch_scope_use_observed_events(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "capture.sqlite"
            with closing(sqlite3.connect(path)) as c:
                c.executescript("""
                    CREATE TABLE StringIds(id INT,value TEXT);
                    INSERT INTO StringIds VALUES(1,'kernel'),(2,'launch');
                    CREATE TABLE NVTX_EVENTS(start INT,end INT,globalTid INT,text TEXT,textId INT);
                    INSERT INTO NVTX_EVENTS VALUES(0,100,7,'capture_window',NULL);
                    INSERT INTO NVTX_EVENTS VALUES(1,99,7,'recurrent_model',NULL);
                    CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(
                        start INT,end INT,globalTid INT,correlationId INT,nameId INT);
                    INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES(2,4,7,1,2),(5,7,7,2,2);
                    CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(
                        start INT,end INT,correlationId INT,demangledName INT);
                    INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(10,90,1,1),(50,95,2,1);
                """)
            result = summarize_sqlite(path)
            self.assertAlmostEqual(result["cuda_activity_fraction"], .85)
            self.assertAlmostEqual(result["kernel_union_ms"], 85 / 1e6)
            self.assertAlmostEqual(result["top_kernels"][0]["total_ms"], 125 / 1e6)
            self.assertEqual(result["kernel_launch_scopes"][0]["name"], "recurrent_model")
            self.assertEqual(result["kernel_launch_scopes"][0]["count"], 2)
            self.assertFalse(result["profile_is_formal_timing"])

    def test_prefill_does_not_count_and_hook_covers_quiet_core_entry(self):
        import torch
        calls = []
        def core(batch, hidden, injected):
            calls.append(batch.forward_mode)
            return hidden
        noop = lambda *a, **k: None
        bridge = SimpleNamespace(_core=core, mode="decode", _stage=noop, coda=noop,
            prelude=noop, runner=SimpleNamespace(attn_backend=SimpleNamespace(init_forward_metadata=noop)))
        executor = SimpleNamespace(bridge=bridge, _decode_routes=noop, _readout_selected=noop)
        with (patch.object(torch.cuda, "synchronize"),
              patch.object(torch.cuda.profiler, "start") as start,
              patch.object(torch.cuda.profiler, "stop") as stop,
              patch.object(torch.cuda.nvtx, "range", side_effect=lambda *a: nullcontext()),
              patch.object(torch.cuda.nvtx, "range_start", return_value=123),
              patch.object(torch.cuda.nvtx, "range_end") as end):
            with trace_decode_window(executor, first=1, count=2) as state:
                for mode in ("extend", "extend", "decode", "decode", "decode", "decode"):
                    bridge._core(SimpleNamespace(forward_mode=mode), torch.ones(3, 2), None)
            self.assertTrue(state["complete"])
            self.assertEqual(state["observed_decode_cores"], 4)
            self.assertEqual([r["ordinal"] for r in state["captured"]], [1, 2])
            start.assert_called_once()
            stop.assert_called_once()
            end.assert_called_once_with(123)
            self.assertIs(bridge._core, core)
        self.assertEqual(calls, ["extend", "extend", "decode", "decode", "decode", "decode"])
