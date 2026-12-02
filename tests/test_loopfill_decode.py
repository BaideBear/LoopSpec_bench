from collections import Counter
from copy import deepcopy
from itertools import count
from types import SimpleNamespace
from unittest import TestCase

from bench.common import digest
from bench.recurrent.benchmark import LoopFillHistory
from bench.recurrent.runtime import Readout, Request, Runtime
from scripts.freeze_loopfill_decode import CASE_LIMIT, COUNTS, SOURCE_SEALS, freeze, verify_panel
from scripts.run_loopfill_decode import KIND, OPTIONS, audit_report, measure_case, requests_for, summarize, validate_case
from scripts.run_specbench_shared import PREFILL_TOKENS
from tests.test_recurrent_runtime import OracleExecutor


class ChunkedOracle(OracleExecutor):
    @staticmethod
    def default_prediction(prefix, kind):
        token = OracleExecutor.default_prediction(prefix, kind).token
        if kind == "draft":
            return Readout(token, ((token, 0.6), ((token + 1) % 67, 0.3)))
        return Readout(token)

    def prefill_chunks(self, chunks):
        return self.prefill(tuple(chunk.prefill for chunk in chunks if chunk.final))


class LoopFillDecodeTests(TestCase):
    def test_frozen_panel_keeps_the_same_balanced_cases_across_temperature(self):
        prompts = {name: [(str(i), f"case {i}") for i in range(size)] for name, size in COUNTS.items()}

        class Tokenizer:
            def apply_chat_template(self, messages, **kwargs):
                return list(messages[0]["content"].encode())

        models = {"ouro-1.4b": dict(manifest_sha256="weights", eos=0)}
        panel = freeze(prompts, SOURCE_SEALS, {"ouro-1.4b": Tokenizer()}, models)
        args = SimpleNamespace(model="ouro-1.4b", temperature=0, context=4096, seed=42)
        greedy = requests_for(args, panel, "weights")
        args.temperature = 1
        sampled = requests_for(args, panel, "weights")
        self.assertEqual([(d, r.request_id, r.prompt) for d, r in greedy],
                         [(d, r.request_id, r.prompt) for d, r in sampled])
        self.assertEqual(len(sampled), CASE_LIMIT)
        self.assertEqual(Counter(d for d, _ in sampled), {key: 10 if i == 0 else 9 for i, key in enumerate(COUNTS)})
        self.assertTrue(all(r.max_new_tokens == 512 and r.sampling is not None for _, r in sampled))
        altered = deepcopy(panel)
        altered["records"][0]["tokens"]["ouro-1.4b"][0] += 1
        with self.assertRaisesRegex(ValueError, "entry|panel"):
            verify_panel(altered, "ouro-1.4b", "weights")

    def test_decode_receipt_excludes_prefill_and_recomputes_dataset_ratios(self):
        executor = ChunkedOracle()
        runtime = Runtime(executor, 1, 17, clock=count().__next__)
        work, cases = [], []
        for slot, dataset in enumerate(COUNTS):
            request = Request(f"{dataset}:0", (1, 2, 3), 5)
            history = LoopFillHistory("online", indexed=True)
            case = measure_case(runtime, request, dataset, slot, 4, history)
            self.assertEqual(case["arms"]["ar"]["decode_seconds"], 1)
            self.assertEqual(case["arms"]["ar"]["loop_steps"], 16)
            self.assertIsNone(case["first_difference"])
            self.assertEqual(history.sequences, [tuple(case["loopfill_tokens"])])
            work.append((dataset, request))
            cases.append(case)
        self.assertEqual([rid for batch in executor.admissions for rid in batch],
                         [r.request_id for _, r in work for _ in range(2)])
        setup = dict(model="ouro-1.4b", batch=1, options=OPTIONS, prefill_chunk_tokens=PREFILL_TOKENS,
                     target_depth=4, gpu_uuid="GPU-test")
        report = dict(kind=KIND, schema_version=1, setup=setup, cases=cases, status="ok",
                      summary=summarize(cases, 4))
        checked = audit_report(report, dict(setup=dict(model="ouro-1.4b")), work)
        self.assertEqual(checked["arithmetic_mean"]["decode_speedup"], 1)
        report["summary"]["arithmetic_mean"]["decode_speedup"] = 2
        with self.assertRaisesRegex(ValueError, "reconstructed verdict"):
            audit_report(report, dict(setup=dict(model="ouro-1.4b")), work)

    def test_mismatch_withholds_ratio_and_binds_the_actual_tokens(self):
        executor = ChunkedOracle()
        runtime = Runtime(executor, 1, 17, clock=count().__next__)
        request = Request("gsm8k:0", (1, 2, 3), 5)
        row = measure_case(runtime, request, "gsm8k", 0, 4, history=None)
        previous = row["loopfill_tokens"]
        row["ar_tokens"] = previous
        row["loopfill_tokens"] = (previous[0] + 1, *previous[1:])
        row["arms"]["loopfill"]["output_sha256"] = digest(row["loopfill_tokens"])
        row["first_difference"] = dict(index=0, actual=previous[0] + 1, expected=previous[0])
        validate_case(row, request, "gsm8k", 0, 4)
        self.assertIsNone(summarize([row], 4)["datasets"]["gsm8k"]["decode_speedup"])
        del row["ar_tokens"]
        with self.assertRaisesRegex(ValueError, "mismatch evidence"):
            validate_case(row, request, "gsm8k", 0, 4)
