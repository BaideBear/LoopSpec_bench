from types import SimpleNamespace as NS
from unittest import TestCase, skipIf

from scripts.huginn_norm_counterfactual import NormCounterfactual, checkpoint_norm, compare_norms, history_fingerprint

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    torch = None


@skipIf(torch is None, "requires torch")
class CounterfactualTests(TestCase):
    def setUp(self):
        class NativeNorm(torch.nn.Module):
            variance_epsilon = 1e-6

            def __init__(self):
                super().__init__()
                self.weight = torch.tensor([0.7, 2.0], dtype=torch.bfloat16)

            def forward(self, x):
                return x * self.weight

        self.norm = norm = NativeNorm()
        self.x = torch.tensor([[2., 4.], [6., 1.]], dtype=torch.bfloat16)
        buffers = [(torch.zeros(20, 1, 2), torch.ones(20, 1, 2)) for _ in range(3)]
        self.buffers = buffers
        self.ex = NS(model=NS(pre_executor=NS(blocks=[NS(norm_1=norm)]),
                              post_executor=NS(final_norm=norm, huginn_pre_norm=True),
                              attention_layers={role: [NS(layer_id=i)]
                                                for i, role in enumerate(("pre", "recurrent", "post"))}),
                     bridge=NS(prelude=lambda *, rows, batch: norm(self.x),
                               coda=lambda x, *, rows, batch: norm(norm(x)),
                               runner=NS(token_to_kv_pool=NS(get_kv_buffer=buffers.__getitem__))),
                     depth=2, capacity=10, prelude_timeline=0,
                     sequences={"a": NS(prefix=[1, 2, 3, 4]), "b": NS(prefix=[1, 2, 5])},
                     request_coda_groups={"a": {2: 0}, "b": {2: 0}}, _phys=tuple)
        self.rows = [NS(request_id="a", token=8, position=4, kv_path=(1, 2, 3, 4, 6)),
                     NS(request_id="b", token=7, position=3, kv_path=(1, 2, 5, 7))]
        self.witness = dict(index=2, prefix_tokens=5)

    def make(self, role, replace=False):
        return NormCounterfactual(self.ex, NS(request_id="a"), self.witness, role, replace=replace)

    def test_only_selected_final_coda_call_is_replaced_and_hooks_are_restored(self):
        combo = self.make("coda", replace=True)
        original = self.ex.bridge.coda
        with combo.install():
            self.assertTrue(torch.equal(self.ex.bridge.coda(self.x, rows=self.rows[1:]), self.norm(self.norm(self.x))))
            native_input = self.norm(self.x)
            expected = checkpoint_norm(native_input, self.norm.weight, self.norm.variance_epsilon)
            observed = self.ex.bridge.coda(self.x, rows=self.rows)
            self.assertTrue(torch.equal(observed, expected))
        self.assertIs(self.ex.bridge.coda, original)
        self.assertTrue(torch.equal(combo.tensors["norm_input"], native_input))
        self.assertEqual(combo.record["calls"], 2)
        self.assertEqual(len(combo.record["routes"]), 2)

    def test_baseline_and_intervention_require_same_real_input_and_native_output(self):
        baseline, changed = self.make("prelude"), self.make("prelude", replace=True)
        for observer in (baseline, changed):
            with observer.install():
                self.ex.bridge.prelude(rows=self.rows)
        readout = dict(prefix_sha256="test", prefix_tokens=5, physical_slots=[1, 2], logits_dtype="torch.bfloat16")
        a = NS(result=dict(**readout, actual=0), logits=torch.tensor([2., 1.]))
        b = NS(result=dict(**readout, actual=1), logits=torch.tensor([1., 2.]))
        result = compare_norms(baseline, changed, a, b, expected=1)
        self.assertEqual((result["status"], result["native_margin"], result["counterfactual_margin"]),
                         ("restored_reference_token", 1., -1.))
        self.assertGreater(result["norm_changed_elements"], 0)
        history = changed.history
        changed.history = dict(history, sha256_by_role={"pre": "different"})
        with self.assertRaisesRegex(ValueError, "cached historical KV"):
            compare_norms(baseline, changed, a, b, expected=1)
        changed.history = history
        changed.record["routes"][1]["position"] = 6
        with self.assertRaisesRegex(ValueError, "batch or causal route"):
            compare_norms(baseline, changed, a, b, expected=1)

    def test_unknown_norm_call_count_and_second_hit_fail_closed(self):
        observer = self.make("prelude")
        with observer.install():
            self.ex.bridge.prelude(rows=self.rows)
            with self.assertRaisesRegex(ValueError, "Ambiguous"):
                self.ex.bridge.prelude(rows=self.rows)
        self.ex.bridge.coda = lambda x, *, rows, batch: self.norm(x)
        with self.make("coda").install(), self.assertRaisesRegex(ValueError, "unexpected point"):
            self.ex.bridge.coda(self.x, rows=self.rows)

    def test_history_hash_covers_values_and_recurrent_timelines_but_not_new_slots(self):
        old = history_fingerprint(self.ex, self.rows, "prelude")
        self.assertEqual(old["layer_timelines"], {"pre": 1, "recurrent": 2, "post": 1})
        self.buffers[1][1][16, 0, 0] = 2.
        self.assertEqual(history_fingerprint(self.ex, self.rows, "prelude"), old)
        self.buffers[1][1][15, 0, 0] = 2.
        new = history_fingerprint(self.ex, self.rows, "prelude")
        self.assertNotEqual(new["sha256_by_role"]["recurrent"], old["sha256_by_role"]["recurrent"])
        self.assertEqual(new["sha256_by_role"]["pre"], old["sha256_by_role"]["pre"])
        self.rows[0].kv_path = (1, 3, 2, 4, 6)
        with self.assertRaisesRegex(ValueError, "committed history"):
            history_fingerprint(self.ex, self.rows, "prelude")

    def test_recurrent_probe_only_changes_the_selected_loop_and_block(self):
        class OtherNorm(torch.nn.Module):
            def forward(self, x):
                return x + 1

        other = OtherNorm()
        self.ex.model.recurrent_executor = NS(blocks=[NS(norm_4=other), NS(norm_4=self.norm)])

        def core(lanes, rows, hidden, injected):
            return self.norm(other(hidden))

        self.ex.bridge.core_lanes = core
        probe = NormCounterfactual(self.ex, NS(request_id="a"), self.witness, "recurrent",
                                   replace=True, recurrent_loop=1, recurrent_block=1)
        native = self.norm(other(self.x))
        expected = checkpoint_norm(other(self.x), self.norm.weight, self.norm.variance_epsilon)

        def lanes(loop, rows):
            return [NS(key=(row.request_id, 0), position=row.position, token=row.token, loop=loop, pack=False)
                    for row in rows]

        selected = [NS(request_id=r.request_id, position=r.position, token=r.token,
                       kv_path=tuple(slot + 10 for slot in r.kv_path)) for r in self.rows]
        with probe.install():
            self.assertTrue(torch.equal(self.ex.bridge.core_lanes(lanes(0, self.rows), self.rows, self.x, None), native))
            self.assertIsNone(probe.record)
            wrong = lanes(1, selected)
            wrong[-1].loop = 0
            with self.assertRaisesRegex(ValueError, "native AR lane order"):
                self.ex.bridge.core_lanes(wrong, selected, self.x, None)
            with self.assertRaisesRegex(ValueError, "committed history"):
                self.ex.bridge.core_lanes(lanes(1, self.rows), self.rows, self.x, None)
        probe = NormCounterfactual(self.ex, NS(request_id="a"), self.witness, "recurrent",
                                   replace=True, recurrent_loop=1, recurrent_block=1)
        with probe.install():
            actual = self.ex.bridge.core_lanes(lanes(1, selected), selected, self.x, None)
            self.assertTrue(torch.equal(actual, expected))
        self.assertFalse(torch.equal(actual, native))
        self.assertIs(self.ex.bridge.core_lanes, core)
        self.assertEqual((probe.record["loop"], probe.record["block"], probe.record["module"]), (1, 1, "norm_4"))
        self.assertEqual(probe.history["layer_timelines"], {"pre": 1, "recurrent": 2, "post": 1})
