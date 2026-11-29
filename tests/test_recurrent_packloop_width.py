from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

from bench.common import ROOT, digest, read_json, write_json
from bench.recurrent import packloop_width as width
from bench.recurrent.matrix import CONFIG, DATASET_FILES, sha256_file


class PackLoopWidthTests(TestCase):
    @staticmethod
    def measurements(batches, wins):
        return [
            dict(batch=b, context=c, repeat=r, shared_ar_match=True, max_forward_requests=b,
                 width_3_seconds=0.75 if (b, c) in wins and r != 0 else 1.25,
                 width_8_seconds=1.0)
            for b, c, r in product(batches, width.CONTEXTS, range(3))
        ]

    def test_cutoff_requires_consistent_median_win_across_contexts_and_larger_batches(self):
        batches = [1, 2, 4, 8]
        wins = {(b, c) for b, c in product((1, 4, 8), width.CONTEXTS)}
        rows = self.measurements(batches, wins)
        self.assertEqual(width.select_cutoff(batches, width.CONTEXTS, 3, rows), 4)
        rows = self.measurements(batches, wins - {(8, 1024)})
        self.assertEqual(width.select_cutoff(batches, width.CONTEXTS, 3, rows), 9)
        with self.assertRaisesRegex(ValueError, "missing"):
            width.select_cutoff(batches, width.CONTEXTS, 3, rows[:-1])
        with self.assertRaisesRegex(ValueError, "token-divergent"):
            width.select_cutoff(batches, width.CONTEXTS, 3, [dict(rows[0], shared_ar_match=False), *rows[1:]])

    def test_a_width_manifest_is_not_transferable_across_gpu_or_missing_batches(self):
        config = read_json(CONFIG)
        batches = [1, 2, 4]
        identity = {field: field for field in width.HARDWARE_FIELDS}
        report = dict(schema=width.SCHEMA, status="ok", model=width.CALIBRATION_MODEL, contexts=width.CONTEXTS,
                      tokens=width.BUDGET, matrix_sha256=sha256_file(CONFIG), identity=identity, batches=batches,
                      repeats=3, heldout_start=config["independent_samples_per_dataset"], narrow_at=5,
                      crossover_observed=False, measurements=self.measurements(batches, set()))
        self.assertEqual(width.verify_width_artifact(report, identity, 4, config), 5)
        with self.assertRaisesRegex(ValueError, "different GPU"):
            width.verify_width_artifact(report, dict(identity, gpu_uuid="different"), 4, config)
        unified = dict(identity, unified_decode_sha256="adapter-and-kernel")
        with self.assertRaisesRegex(ValueError, "different GPU or engine"):
            width.verify_width_artifact(report, unified, 4, config)
        self.assertEqual(width.verify_width_artifact(dict(report, identity=unified), unified, 4, config), 5)
        native = dict(identity, native_packloop_sha256="native-adapter-and-kernel")
        with self.assertRaisesRegex(ValueError, "different GPU or engine"):
            width.verify_width_artifact(dict(report, identity=unified), native, 4, config)
        self.assertEqual(width.verify_width_artifact(dict(report, identity=native), native, 4, config), 5)
        with self.assertRaisesRegex(ValueError, "does not cover"):
            width.verify_width_artifact(report, identity, 8, config)
        with self.assertRaisesRegex(ValueError, "does not match the held-out"):
            width.verify_width_artifact(dict(report, narrow_at=2), identity, 4, config)
        with self.assertRaisesRegex(ValueError, "Expected a complete held-out"):
            width.verify_width_artifact(dict(report, status="mismatch"), identity, 4, config)

    def test_development_prompts_use_the_same_disjoint_heldout_suffix_at_both_contexts(self):
        with TemporaryDirectory(dir=ROOT) as temp:
            assets = Path(temp)
            dataset = assets / DATASET_FILES["math500"]
            dataset.parent.mkdir(parents=True)
            problems = ["eval-a", "eval-b"] + [f"fill-{i}" for i in range(16)]
            problems += ["eval-b", "z" * 300, "held-a", "held-b", "held-c"]
            dataset.write_text("".join(json.dumps({"problem": value}) + "\n" for value in problems))
            canonical = assets / "canonical.json"
            write_json(canonical, {"sources": {"math500": {"file_sha256": sha256_file(dataset)}}})
            config = {"canonical": {"path": canonical.name, "sha256": sha256_file(canonical)},
                      "independent_samples_per_dataset": 2}
            start, dataset_sha, prompts = width.heldout_prompts(
                assets, config, lambda text, special: list(map(ord, text)), 2,
            )
        self.assertEqual(start, 2)
        self.assertTrue(dataset_sha)
        for (short_id, short), (long_id, long) in zip(prompts[256], prompts[1024], strict=True):
            self.assertIn(short_id, ("math500-dev:20", "math500-dev:21"))
            self.assertEqual((short_id, len(short), len(long)), (long_id, 256, 1024))
            self.assertEqual(short, long[-256:])
            self.assertIn("Question: held-", "".join(map(chr, short[-40:])))

    def test_sweep_alternates_arms_and_checks_against_ar(self):
        calls = []
        prompts = {context: [("one", (1,) * context)] for context in width.CONTEXTS}

        def run(_, requests, arm, draft, *, packloop, trace_admissions):
            actual = 0 if arm == "ar" else 3 if packloop["narrow_at"] == 1 else 8
            calls.append(actual)
            return SimpleNamespace(max_forward_requests=1, elapsed_seconds=1 if actual == 3 else 2,
                                   requests={"one": SimpleNamespace(tokens=(1,) * width.BUDGET)}), {}

        rows = width.run_sweep(None, prompts, [1], {}, 3, lambda: None, run)
        self.assertEqual(calls, [0, 3, 8, 3, 8, 8, 3, 3, 8] * 2)
        self.assertEqual(width.select_cutoff([1], width.CONTEXTS, 3, rows), 1)

    def test_divergence_identifies_request_and_does_not_count_the_failed_pair(self):
        prompts = {context: [("one", (1,) * context)] for context in width.CONTEXTS}
        for failure_run, repeat in ((1, None), (3, 0), (5, 1)):
            with self.subTest(repeat=repeat):
                calls = 0

                def run(_, requests, arm, draft, *, packloop, trace_admissions):
                    nonlocal calls
                    tokens = [2] * width.BUDGET
                    if calls == failure_run:
                        tokens[11] = 3
                    calls += 1
                    return SimpleNamespace(max_forward_requests=1, elapsed_seconds=1,
                                           requests={"one": SimpleNamespace(tokens=tuple(tokens))}), {}

                with self.assertRaises(width.WidthSweepMismatch) as failure:
                    width.run_sweep(None, prompts, [1], {}, 3, lambda: None, run)
                error = failure.exception
                expected_width = 8 if repeat == 1 else 3
                self.assertEqual(error.failure, dict(
                    batch=1, context=256, width=expected_width, repeat=repeat, layout="packed",
                    mismatches=[dict(request_id="one", input_sha256=digest(prompts[256][0][1]),
                                     index=11, shared_ar=2, packloop=3)],
                ))
                self.assertEqual(calls, failure_run + 1)
                self.assertEqual(error.matched_measurements, 1 if repeat == 1 else 0)
