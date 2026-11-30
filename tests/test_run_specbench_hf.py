from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from bench.common import ROOT, read_json
from bench.recurrent.cell_checkpoint import CellCheckpoint
from bench.recurrent.runtime import Request
from bench.recurrent.matrix import sha256_file
from scripts.run_specbench_hf import KIND, checkpoint_reference, collect_conversation, verify_reference
from scripts.run_specbench_shared import load_verified_reference


class Turns:
    def followup(self, request, result):
        if request.request_id == "specbench:2/0":
            return Request("specbench:2/1", (*request.prompt, *result.tokens), 1)


class Model:
    def __init__(self, calls, *, fail_on=None):
        self.calls, self.fail_on = calls, fail_on

    def generate(self, prompt, *, budget, choose_token, eos_ids):
        self.calls.append(prompt)
        if prompt == self.fail_on:
            raise RuntimeError("interrupted")
        return {"token_ids": [[7] * budget]}


class SpecBenchCheckpointTests(TestCase):
    requests = (Request("specbench:1/0", (1,), 1), Request("specbench:2/0", (2,), 1))
    turns = Turns()
    header = dict(schema_version=1, kind=KIND, setup={"conversations": 2},
                  execution=dict(batch=1, attention="hf_checkpoint_eager", gpu_uuid="test-device"))

    def test_interrupted_followup_restarts_its_entire_conversation(self):
        with TemporaryDirectory(dir=ROOT) as directory:
            path = Path(directory) / "reference.json.gz"
            calls = []
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                checkpoint_reference(path, self.header, self.turns, self.requests,
                                     lambda: Model(calls, fail_on=(2, 7)), resume=False)
            self.assertEqual(calls, [(1,), (2,), (2, 7)])
            partial = read_json(path)
            self.assertEqual(partial["completed_cases"], 1)
            self.assertEqual(partial["cases"][0]["samples"], ["specbench:1/0"])
            with self.assertRaisesRegex(ValueError, "completed standalone"):
                verify_reference(partial, self.header["setup"], self.turns, self.requests)

            wrong_device = dict(self.header, execution=dict(self.header["execution"], gpu_uuid="other"))
            with self.assertRaisesRegex(ValueError, "setup differs"):
                checkpoint_reference(path, wrong_device, self.turns, self.requests, lambda: self.fail(), resume=True)

            calls.clear()
            checkpoint_reference(path, self.header, self.turns, self.requests, lambda: Model(calls), resume=True)
            self.assertEqual(calls, [(2,), (2, 7)])
            cold = path.with_name("cold.json")
            checkpoint_reference(cold, self.header, self.turns, self.requests, lambda: Model([]), resume=False)
            self.assertEqual(read_json(path), read_json(cold))
            self.assertNotIn("cases", read_json(path))
            inputs = (self.header["setup"], self.turns, self.requests)
            self.assertEqual(len(load_verified_reference(path, sha256_file(path), *inputs)), 3)
            with self.assertRaisesRegex(ValueError, "file digest differs"):
                load_verified_reference(path, sha256_file(cold), *inputs)
            with self.assertRaisesRegex(ValueError, "nonterminal"):
                checkpoint_reference(path, self.header, self.turns, self.requests, lambda: self.fail(), resume=True)

    def test_rejects_semantically_incomplete_conversation_with_valid_checkpoint_digest(self):
        with TemporaryDirectory(dir=ROOT) as directory:
            path = Path(directory) / "reference.json"
            cases = [(first.request_id,) for first in self.requests]
            with CellCheckpoint(path, self.header, cases, resume=False, timing=False).open() as saved:
                for first in self.requests:
                    turns = collect_conversation(Model([]), self.turns, first)
                    turns.pop("specbench:2/1", None)
                    saved.append([dict(samples=[first.request_id], turns=turns)])
            with self.assertRaisesRegex(ValueError, "Unexpected HF reference coverage"):
                checkpoint_reference(path, self.header, self.turns, self.requests, lambda: self.fail(), resume=True)
