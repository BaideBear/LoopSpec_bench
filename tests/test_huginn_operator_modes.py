from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

import torch

from bench.recurrent.operator_witness import capture_decode_core, compare_witnesses, replay_core_witness


class QualifiedOperatorWitnessTests(TestCase):
    def test_widths_replay_identical_prefix_and_never_write_its_slots(self):
        class Pool:
            key = torch.full((64, 1), float("nan"))
            value = torch.full((64, 1), float("nan"))
            def get_key_buffer(self, layer): return self.key
            def get_value_buffer(self, layer): return self.value

        pool, calls = Pool(), []
        def core(rows, hidden, injected):
            self.assertEqual(hidden.shape, injected.shape)
            self.assertEqual(len(rows), len(hidden))
            self.assertTrue(torch.equal(pool.key[[2,4]], torch.tensor([[6.],[7.]])))
            self.assertTrue(torch.equal(pool.value[[2,4]], torch.tensor([[8.],[9.]])))
            writes = [r.kv_path[-1] for r in rows]
            self.assertEqual(len(writes), len(set(writes)))
            self.assertFalse(set(writes) & {2,4})
            self.assertTrue(all(r.position == 2 and r.kv_path[:-1] == (2,4) for r in rows))
            self.assertTrue(torch.equal(hidden, torch.tensor([[1.,2.]]).expand_as(hidden)))
            pool.key[writes] = hidden[:, :1]
            pool.value[writes] = injected[:, :1]
            calls.append(len(rows))
            return SimpleNamespace(hidden=hidden+injected)

        executor = SimpleNamespace(sequences={}, device="cpu", _slot_ids=list(range(1,64)),
            bridge=SimpleNamespace(row_ids=torch.arange(16), core=core,
                                   runner=SimpleNamespace(token_to_kv_pool=pool)))
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root/"input.pt"
            torch.save(dict(token=3,position=2,read_slots=(2,4),
                hidden=torch.tensor([[1.,2.]]),injected=torch.tensor([[3.,4.]]),
                caches={0:dict(key=torch.tensor([[6.],[7.]]),value=torch.tensor([[8.],[9.]]))},
                capture=dict(materialized_prefix=True,same_forward_ancestor_reads=False)),source)
            for mode in ("deterministic","native"):
                (root/mode).mkdir()
                replay_core_witness(executor,source,root/mode/"core-output.pt",2)
            report = compare_witnesses(root)
            self.assertTrue(report["finite_and_comparable"])
            self.assertTrue(all(row["exact"] for row in report["comparisons"]))
            self.assertEqual(calls,[1,2,8,1,2,8])
            executor.sequences["live"] = object()
            with self.assertRaisesRegex(ValueError,"live request"):
                replay_core_witness(executor,source,root/"bad.pt",2)

    def test_different_replay_input_digest_is_rejected(self):
        with TemporaryDirectory() as temporary:
            root=Path(temporary)
            for mode,digest in (("deterministic","first"),("native","different")):
                (root/mode).mkdir()
                torch.save(dict(input_sha256=digest,widths={}),root/mode/"core-output.pt")
            with self.assertRaisesRegex(ValueError,"inputs differ"):
                compare_witnesses(root)

    def test_matching_empty_evidence_cannot_pass(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            for mode in ("deterministic", "native"):
                (root / mode).mkdir()
                torch.save(dict(input_sha256="same", widths={}), root / mode / "core-output.pt")
            with self.assertRaisesRegex(ValueError, "multi-width"):
                compare_witnesses(root)

    def test_within_mode_width_drift_is_measured_for_every_row(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            for mode in ("deterministic", "native"):
                (root / mode).mkdir()
                widths = {}
                for w in (1, 2, 8):
                    value = torch.ones(w, 2)
                    if mode == "native" and w == 8:
                        value[-1, 0] += .5
                    widths[w] = dict(hidden=value, writes=tuple(range(10, 10 + w)),
                        caches={0: dict(key=torch.ones(w, 1), value=torch.ones(w, 1))})
                torch.save(dict(input_sha256="same", expected_widths=[1, 2, 8],
                    read_slots=(2, 4), prefix_unchanged=True, widths=widths),
                    root / mode / "core-output.pt")
            report = compare_witnesses(root)
            drift, = [r for r in report["comparisons"] if
                r["comparison"] == "within_mode_width" and r["mode"] == "native"
                and r["width"] == 8 and r["field"] == "hidden"]
            self.assertEqual(drift["max_abs"], .5)
            self.assertFalse(report["all_compared_tensors_exact"])
            self.assertTrue(report["finite_and_comparable"])

    def test_capture_waits_for_finished_prefill_and_rejects_same_forward_reads(self):
        class Pool:
            key = torch.ones(32, 1)
            value = torch.ones(32, 1)
            def get_key_buffer(self, layer): return self.key
            def get_value_buffer(self, layer): return self.value
        sequence = SimpleNamespace(prefix=(1, 2))
        layer = SimpleNamespace(layer_id=0)
        original = lambda rows, hidden, injected: SimpleNamespace(hidden=hidden)
        executor = SimpleNamespace(depth=2, capacity=8, sequences={"r": sequence},
            _slot_ids=list(range(1, 17)), _prefill_batch=lambda batch: {},
            bridge=SimpleNamespace(core=original,
                runner=SimpleNamespace(token_to_kv_pool=Pool(),
                    model=SimpleNamespace(attention_layers={"recurrent": [layer]}))))
        row = SimpleNamespace(token=3, position=2, kv_path=(2, 3, 4))
        state = torch.ones(1, 2)
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "input.pt"
            remove, seen = capture_decode_core(executor, path)
            executor.bridge.core([row], state, state)
            self.assertFalse(seen)
            executor._prefill_batch([SimpleNamespace(request=SimpleNamespace(request_id="r"))])
            dependent = SimpleNamespace(token=3, position=2, kv_path=(2, 4, 3))
            executor.bridge.core([row, dependent], state.expand(2, -1), state.expand(2, -1))
            self.assertFalse(seen)
            executor.bridge.core([row], state, state)
            self.assertTrue(seen)
            packet = torch.load(path, weights_only=True)
            self.assertEqual(packet["read_slots"], (2, 3))
            self.assertTrue(packet["capture"]["materialized_prefix"])
            remove()
            self.assertIs(executor.bridge.core, original)
