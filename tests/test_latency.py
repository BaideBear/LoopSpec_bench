import io
import unittest
from unittest.mock import patch

from bench.latency import latency_fields, receive_stream


class LatencyTests(unittest.TestCase):
    def test_streaming_cumulative_and_incremental_tokens(self):
        for chunks in (
            b'data: {"output_ids":[7],"meta_info":{"completion_tokens":1}}\n\ndata: {"output_ids":[7,8,9],"meta_info":{"completion_tokens":3}}\n\ndata: [DONE]\n',
            b'data: {"output_ids":[7],"meta_info":{"completion_tokens":1}}\n\ndata: {"output_ids":[8,9],"meta_info":{"completion_tokens":3}}\n\ndata: [DONE]\n',
        ):
            with patch("bench.latency.time.perf_counter", side_effect=[100.1,100.5]):
                result=receive_stream(io.BytesIO(chunks),100.0,3)
            self.assertEqual(result["output_ids"],[7,8,9])
            self.assertAlmostEqual(result["ttft_seconds"],.1)
            self.assertAlmostEqual(result["tpot_seconds"],.2)

    def test_final_only_response_cannot_claim_ttft(self):
        with patch("bench.latency.time.perf_counter", side_effect=[100.1,100.5]):
            with self.assertRaisesRegex(ValueError,"final chunk"):
                receive_stream(io.BytesIO(b'data: {"output_ids":[7,8,9]}\n\ndata: [DONE]\n'),100.0,3)

    def test_tpot_uses_per_sequence_budget_and_rejects_bad_timing(self):
        self.assertAlmostEqual(latency_fields(1.5,.23,128,"engine")["tpot_seconds"],.01)
        self.assertIsNone(latency_fields(.23,.23,1,"engine")["tpot_seconds"])
        with self.assertRaises(ValueError):latency_fields(.1,.2,128,"engine")
