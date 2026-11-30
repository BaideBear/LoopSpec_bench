from copy import deepcopy
import gzip
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from bench.common import ROOT, read_json, write_json
from bench.recurrent.cell_checkpoint import CellCheckpoint, _payload_digest


class CellCheckpointTests(TestCase):
    cases = [("gsm8k:0", "gsm8k:1"), ("gsm8k:2", "gsm8k:3")]

    def test_correctness_reuses_only_complete_cases_and_keeps_mismatch(self):
        with TemporaryDirectory(dir=ROOT) as temp:
            path = Path(temp) / "proof.json"
            header = dict(schema_version=2, kind="shared_a800_correctness",
                          setup=dict(gpu_uuid="gpu0", cases_sha256="frozen"))
            first = dict(samples=self.cases[0], arms={"ar": {"strict_match": False,
                                                           "width_counts": {2: 3, 11: 9}}})
            with CellCheckpoint(path, header, self.cases, timing=False, resume=False).open() as run:
                self.assertEqual(run.completed_cases, 0)
                with self.assertRaisesRegex(ValueError, "Another A800 worker"):
                    with CellCheckpoint(path, header, self.cases, timing=False, resume=True).open():
                        self.fail("second writer")
                run.append([first])
                run.fail(case=2, arm="packloop_adaptive_packed", type="OutOfMemoryError")
            self.assertEqual(read_json(path)["status"], "failed")
            other = deepcopy(header)
            other["setup"]["gpu_uuid"] = "gpu1"
            with self.assertRaisesRegex(ValueError, "setup differs"):
                with CellCheckpoint(path, other, self.cases, timing=False, resume=True).open():
                    self.fail("changed device")
            with CellCheckpoint(path, header, self.cases, timing=False, resume=True).open() as run:
                self.assertEqual(run.completed_cases, 1)
                self.assertFalse(run.rows[0]["arms"]["ar"]["strict_match"])
                self.assertEqual(run.rows[0]["arms"]["ar"]["width_counts"], {"2": 3, "11": 9})
                with self.assertRaisesRegex(ValueError, "incomplete"):
                    run.finish("ok")
                run.append([dict(samples=self.cases[1], arms={"ar": {"strict_match": True}})])
                run.finish("mismatch", passed_cases_by_arm={"ar": 1})
            self.assertEqual(read_json(path)["passed_cases_by_arm"], {"ar": 1})
            with self.assertRaisesRegex(ValueError, "nonterminal"):
                with CellCheckpoint(path, header, self.cases, timing=False, resume=True).open():
                    self.fail("overwriting terminal evidence")

    def test_timing_never_commits_partial_repeats_or_mixed_provenance(self):
        with TemporaryDirectory(dir=ROOT) as temp:
            path = Path(temp) / "timing.json"
            header = dict(schema_version=2, setup=dict(methods=["loopfill", "packloop"], repeats=2,
                          correctness_sha256="proof", code_sha256={"benchmark.py": "version"}))

            def pairs(case, passed):
                return [dict(samples=case, method=method, repeat=repeat, strict_match=passed)
                        for repeat in range(2) for method in header["setup"]["methods"]]

            with CellCheckpoint(path, header, self.cases, timing=True, resume=False).open() as run:
                run.append(pairs(self.cases[0], passed=False))
                with self.assertRaisesRegex(ValueError, "out-of-order or partial"):
                    run.append(pairs(self.cases[1], passed=True)[:-1])
            archived = read_json(path)
            changed = deepcopy(archived)
            changed["pairs"][0]["strict_match"] = True
            write_json(path, changed)
            with self.assertRaisesRegex(ValueError, "checksum differs"):
                with CellCheckpoint(path, header, self.cases, timing=True, resume=True).open():
                    self.fail("edited result")
            changed = deepcopy(archived)
            changed["pairs"].pop()
            changed.pop("checkpoint_sha256")
            changed["checkpoint_sha256"] = _payload_digest(changed)
            write_json(path, changed)
            with self.assertRaisesRegex(ValueError, "ordered prefix of complete"):
                with CellCheckpoint(path, header, self.cases, timing=True, resume=True).open():
                    self.fail("partial archived group")
            write_json(path, archived)
            with CellCheckpoint(path, header, self.cases, timing=True, resume=True).open() as run:
                self.assertEqual(run.rows, archived["pairs"])
                run.append(pairs(self.cases[1], passed=True))
                run.finish("mismatch")
            result = read_json(path)
            self.assertEqual(result["status"], "mismatch")
            self.assertEqual(len(result["pairs"]), 8)
            self.assertEqual(result["pairs"][:4], archived["pairs"])
            self.assertNotIn("checkpoint_sha256", result)

    def test_compressed_timing_resumes_and_preserves_the_original_json(self):
        with TemporaryDirectory(dir=ROOT) as temp:
            root = Path(temp)
            path = root / "timing.json.gz"
            header = dict(schema_version=2, setup=dict(methods=["loopfill"], repeats=1))
            pairs = [dict(samples=case, method="loopfill", repeat=0, label=r"exact\input")
                     for case in self.cases]
            with CellCheckpoint(path, header, self.cases, timing=True, resume=False).open() as run:
                run.append(pairs[:1])
            working = path.read_bytes()
            path.write_bytes(working[:-1])
            with self.assertRaisesRegex(ValueError, "Invalid gzip JSON artifact"):
                with CellCheckpoint(path, header, self.cases, timing=True, resume=True).open():
                    self.fail("truncated compressed checkpoint")
            path.write_bytes(working)
            with CellCheckpoint(path, header, self.cases, timing=True, resume=True).open() as run:
                self.assertEqual(run.completed_cases, 1)
                run.append(pairs[1:])
                run.finish("ok")
            plain = root / "timing.json"
            write_json(plain, dict(header, status="ok", pairs=pairs))
            self.assertEqual(gzip.decompress(path.read_bytes()), plain.read_bytes())
            self.assertEqual(read_json(plain), read_json(path))
