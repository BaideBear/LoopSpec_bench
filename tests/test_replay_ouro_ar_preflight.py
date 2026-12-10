from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase, skipIf
from unittest.mock import patch

from bench.common import digest
from bench.recurrent.cell_checkpoint import _payload_digest
from bench.recurrent.matrix import OURO_DEPTH
from scripts.audit_a800_drift_collection import audit
from scripts.huginn_norm_counterfactual import fingerprint
from scripts.replay_ouro_ar_preflight import LastStepNorm, LogitWitnesses, load_archived_runner, plan_drift_groups, plan_groups
from scripts.summarize_a800_attributed_drift import load_evidence, verify_ouro_report
import test_audit_a800_drift_collection as fixtures

try:
    import torch
    from safetensors.torch import save
except ModuleNotFoundError:
    torch = None


class OuroReplayPlanTests(TestCase):
    records = {"gsm8k:0": ((6, 7), (3, 2)), "gsm8k:1": ((8, 9, 10), (3, 1)),
               "gsm8k:2": ((7, 7), (3, 2))}
    setup = dict(model="ouro-2.6b", batch=3, target_depth=4, deterministic=True, audit_target_logits=False,
                 native_packloop_attention=True, arena=dict(layout="rectangular", shared_prompt_kv=False),
                 host="n1", gpu_uuid="device", git_commit="commit",
                 code_sha256={"benchmark.py": "1" * 64, "sglang_compat.py": "2" * 64})

    def report(self):
        rows = [dict(request_id=f"{sample}/{i}", output_sha256=digest(tokens),
                     first_hf_ar_difference=diff)
                for i, (sample, tokens, diff) in enumerate(zip(
                    self.records, ((4, 2), (3, 2), (3, 2)),
                    (dict(index=0, actual=4, expected=3), dict(index=1, actual=2, expected=1), None),
                    strict=True,
                ))]
        return dict(status="mismatch", setup=self.setup,
                    cases=[dict(samples=list(self.records), arms={"ar": {"requests": rows}})])

    def test_groups_keep_matching_peers_and_bind_each_causal_prefix(self):
        plan = plan_groups(self.report(), self.records, "a" * 64, case_index=0)
        [group] = plan["groups"]
        self.assertEqual(group["samples"], list(self.records))
        self.assertEqual(group["ar_output_sha256"], [digest((4, 2)), digest((3, 2)), digest((3, 2))])
        self.assertEqual([(w["request_row"], w["prefix_sha256"]) for w in group["witnesses"]],
                         [(0, digest((6, 7))), (1, digest((8, 9, 10, 3)))])
        self.assertEqual(plan["source_sha256"], "a" * 64)
        with self.assertRaisesRegex(ValueError, "No verified"):
            plan_groups(self.report(), self.records, "a" * 64, case_index=1)
        wrong = dict(self.report(), setup=dict(self.setup, model="huginn-3.5b"))
        with self.assertRaisesRegex(ValueError, "native deterministic Ouro"):
            plan_groups(wrong, self.records, "a" * 64)

    @skipIf(torch is None, "requires torch")
    def test_readout_captures_prefill_and_decode_on_real_routes_and_restores_hooks(self):
        [group] = plan_groups(self.report(), self.records, "a" * 64)["groups"]
        ids = [f"{sample}/{i}" for i, sample in enumerate(self.records)]
        prefixes = [[1, 2], [3, 4, 5], [6, 7]]

        def no_op(*args):
            return "unmodified call"

        ex = NS(sequences={rid: NS(prefix=p) for rid, p in zip(ids, prefixes, strict=True)},
                _audit_prompt_writes=no_op, _audit_decode_writes=no_op, _prefill_selected=no_op,
                _readout_selected=no_op)
        prefill = [NS(request=NS(request_id=rid)) for rid in ids]
        lane = NS(key=(ids[1], 0), token=3, readout="target")
        scores = torch.tensor([[0., 0., 0., 3., 4.], [0., 3., 4., 0., 0.], [0., 0., 0., 4., 0.]])
        capture = LogitWitnesses(ex, group)
        with capture.install():
            ex._audit_prompt_writes([r[0] for r in self.records.values()], prefixes)
            self.assertEqual(ex._prefill_selected(scores, prefill, [0, 1, 2]), "unmodified call")
            ex._audit_decode_writes([lane], [NS(slot=8)])
            self.assertEqual(ex._readout_selected(scores[1:2], [lane], [([], (99,)), (prefixes[1], (8,))], [1]),
                             "unmodified call")
        self.assertIs(ex._prefill_selected, no_op)
        self.assertEqual(set(capture.logits), {"case0_row0", "case0_row1"})
        self.assertEqual(capture.observed["case0_row1"]["logical_slots_sha256"], digest((3, 4, 5, 8)))
        self.assertEqual(capture.observed["case0_row1"]["native_minus_hf_logit"], 1.)
        capture = LogitWitnesses(ex, group)
        capture.tokens.update({1: 7, 2: 6})
        with self.assertRaisesRegex(ValueError, "lost the archived prefix"):
            capture.observe(ids[0], [1, 2], scores[0], 0)

    @skipIf(torch is None, "requires torch")
    def test_final_norm_counterfactual_does_not_change_native_generation(self):
        class Norm(torch.nn.Module):
            cast_x_before_out_mul = False

            def __init__(self):
                super().__init__()
                self.weight = torch.ones(2, dtype=torch.float16)

            def forward(self, x):
                return x.flip(-1) if self.cast_x_before_out_mul else x.clone()

        @dataclass
        class State:
            hidden: torch.Tensor

        norm = Norm()
        readout_calls = []

        def readout(state, batch):
            readout_calls.append(batch)
            return state.hidden.float()

        ex = NS(depth=2, bridge=NS(readout=readout),
                model=NS(post_executor=NS(blocks=[], final_norm=None), attention_layers={"post": []},
                         recurrent_executor=NS(step_norm=norm)))
        probe = LastStepNorm(ex, dict(witnesses=[dict(index=0)]))
        x = torch.tensor([[4., 2.]], dtype=torch.float16)
        batch = object()
        with probe.install():
            norm(x)
            state = State(norm(x))
            native = ex.bridge.readout(state, batch)
            self.assertTrue(torch.equal(native, x.float()))
            self.assertFalse(norm.cast_x_before_out_mul)
            self.assertTrue(torch.equal(state.hidden, x))
            scores, evidence = probe.witness(0, 0, native[0], 0, 1)
            self.assertEqual((int(scores.argmax()), evidence["restored_hf_token"]), (1, True))
            self.assertEqual(evidence["changed_logit_elements"], 2)
            self.assertTrue(torch.equal(probe.tensors["step0_input"], x))
            self.assertTrue(torch.equal(probe.tensors["step0_replacement"], x.flip(-1)))
            norm(x)
            ex.bridge.readout(State(norm(x)), batch)
            with self.assertRaisesRegex(ValueError, "same readout"):
                probe.witness(1, 0, native[0], 0, 1)
        self.assertEqual(readout_calls, [batch] * 3)
        self.assertIs(ex.bridge.readout, readout)

    @skipIf(torch is None, "requires torch")
    def test_replay_uses_legacy_runner_signature_and_runtime_identity(self):
        identity = dict(host="n1", gpu_uuid="original", gpu="A800")
        args = dict(self.setup, context=2048, seed=20261125,
                    arena=dict(logical_kv_slots=100, mapping_rows=12, sglang_memory_fraction=None))

        def archived(path, depth, capacity, max_rows, *, deterministic, mem_fraction_static, native_packloop):
            self.assertEqual((path, depth, capacity, max_rows), (Path("model"), 4, 100, 12))
            self.assertEqual((deterministic, mem_fraction_static, native_packloop), (True, None, True))
            return "executor"

        with patch("scripts.replay_ouro_ar_preflight.verify_archived_runner", return_value=(Path("model"), identity)), \
                patch("bench.recurrent.sglang_ouro.load_sglang_ouro", archived):
            self.assertEqual(load_archived_runner(Path("assets"), args), ("executor", identity))


class OuroDriftReplayPlanTests(TestCase):
    fixture = fixtures.DriftCollectionTests()
    config = dict(speculative_methods=["wavefront"], datasets=["gsm8k"])
    native = (30, 41, 51)
    setup = dict(fixture.setup, model="ouro-2.6b", target_depth=OURO_DEPTH, deterministic=True,
                 audit_target_logits=False, native_packloop_attention=True, host="n1", git_commit="commit",
                 arena=dict(fixture.setup["arena"], logical_kv_slots=64))

    def timing(self, *outcomes, running=False):
        pairs = [dict(self.fixture.pair(ar, spec), repeat=i,
                      order=["wavefront", "ar"] if i % 2 else ["ar", "wavefront"])
                 for i, (ar, spec) in enumerate(outcomes)]
        setup = dict(self.setup, repeats=len(outcomes))
        if running:
            setup.update(case_count=2, cases_sha256=digest(self.cases(running=True)))
        report = dict(kind="shared_a800_numeric_drift_collection", schema_version=2,
                      status="running" if running else "ok", setup=setup, pairs=pairs)
        if running:
            report["completed_cases"] = 1
            report["checkpoint_sha256"] = _payload_digest(report)
        return report

    def cases(self, *, running):
        if running:
            return [*self.fixture.cases, ("gsm8k:1",)]
        return self.fixture.cases

    def plan(self, timing, case_index=None):
        cases = self.cases(running=timing["status"] == "running")
        records = dict(self.fixture.records)
        if len(cases) > 1:
            records["gsm8k:1"] = self.fixture.prompt, self.fixture.target
        return plan_drift_groups(timing, "a" * 64, cases, records, self.config, case_index=case_index)

    def test_replays_sealed_prefix_and_never_replays_method_disagreement_as_ar(self):
        timing = self.timing((self.native, self.native), (self.native, (30, 41, 52)), running=True)
        records = {**self.fixture.records, "gsm8k:1": (self.fixture.prompt, self.fixture.target)}
        checked = audit(timing, self.cases(running=True), records, self.config["speculative_methods"],
                        self.config["datasets"])
        pending = checked["attribution_worklist"]
        method, ar = pending["pending"]
        plan = self.plan(timing, case_index=0)
        self.assertEqual(plan["kind"], "ouro_native_ar_drift_replay_plan")
        self.assertEqual(plan["settings_sha256"], pending["settings_sha256"])
        self.assertEqual(plan["source_sha256"], "a" * 64)
        self.assertEqual(plan["method_witnesses_not_replayed"], [method["witness_id"]])
        self.assertEqual(plan["groups"], [dict(
            case_index=0, samples=["gsm8k:0"], ar_output_sha256=[digest(self.native)],
            witnesses=[dict(request_row=0, request_id="gsm8k:0/0", witness_id=ar["witness_id"],
                            **ar["difference"])],
        )])
        with self.assertRaisesRegex(ValueError, "No verified"):
            self.plan(timing, case_index=1)
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            self.plan(dict(timing, checkpoint_sha256="0" * 64))

    def test_rejects_ambiguous_shared_ar_trajectories_even_with_same_first_token_difference(self):
        other = (30, 41, 52)
        with self.assertRaisesRegex(ValueError, "multiple shared AR trajectories"):
            self.plan(self.timing((self.native, self.native), (other, other)))

    def test_method_only_disagreement_is_not_replayable_by_this_tool(self):
        with self.assertRaisesRegex(ValueError, "No verified"):
            self.plan(self.timing((self.fixture.target, self.native)))

    def replay_fixture(self, source, raw, *, flip=True):
        plan = plan_drift_groups(source, sha256(raw).hexdigest(), self.fixture.cases, self.fixture.records, self.config)
        [witness] = plan["groups"][0]["witnesses"]
        actual, expected = witness["actual"], witness["expected"]
        left, right = torch.zeros(64), torch.zeros(64)
        left[actual], left[expected] = 2., 1.
        right[actual], right[expected] = (1., 2.) if flip else (2., 1.5)
        slots = list(range(witness["prefix_tokens"]))
        x = torch.tensor([[4., 2.]], dtype=torch.float16)
        operands = dict(input=x, weight=torch.ones_like(x[0]), native=x.clone(), replacement=x.flip(-1))
        tensors = save(dict(case0_row0=left, case0_row0_counterfactual=right,
                            **{f"case0_step{witness['index']}_{k}": v for k, v in operands.items()}))
        op = dict(operator="final_step_rmsnorm_cast_before_multiply", token=int(right.argmax()),
                  restored_hf_token=flip, changed_token=flip, changed_norm_elements_in_batch=2,
                  changed_logit_elements=int((left != right).sum()),
                  native_minus_hf_logit=float(right[actual] - right[expected]),
                  norm_inputs={k: fingerprint(v) for k, v in operands.items() if k != "replacement"})
        readout = dict(witness, logical_slots=slots, logical_slots_sha256=digest(slots),
                       logits_dtype=str(left.dtype), native_minus_hf_logit=1., counterfactual=op)
        report = dict(kind="ouro_native_ar_drift_replay", schema_version=2, diagnostic_only=True,
                      plan=plan, groups=[dict(case_index=0, native_tokens=[list(self.native)],
                                             readouts=dict(case0_row0=readout))],
                      runtime_identity={k: source["setup"][k] for k in ("host", "gpu", "gpu_uuid")},
                      logits_sha256=sha256(tensors).hexdigest())
        return report, tensors, plan, witness["witness_id"]

    @skipIf(torch is None, "requires torch and safetensors")
    def test_only_bound_original_card_operator_flips_are_admitted(self):
        source = self.timing((self.native, self.native))
        raw = json.dumps(source).encode()
        # Use the serialized shape that the production reader supplies.
        source = json.loads(raw)
        report, tensors, plan, key = self.replay_fixture(source, raw)
        args = (plan, source["setup"], self.fixture.records)
        self.assertEqual(set(verify_ouro_report(report, tensors, *args)), {key})
        no_flip, sidecar, _, _ = self.replay_fixture(source, raw, flip=False)
        self.assertEqual(verify_ouro_report(no_flip, sidecar, *args), {})
        no_flip["groups"][0]["readouts"]["case0_row0"]["counterfactual"]["restored_hf_token"] = True
        with self.assertRaisesRegex(ValueError, "recorded logit"):
            verify_ouro_report(no_flip, sidecar, *args)
        with self.assertRaisesRegex(ValueError, "original A800"):
            verify_ouro_report(dict(report, runtime_identity=dict(report["runtime_identity"], gpu_uuid="wrong")),
                               tensors, *args)
        with self.assertRaisesRegex(ValueError, "tensor digest"):
            verify_ouro_report(report, tensors + b"x", *args)
        for field, value, error in (("native_tokens", [[30, 41, 52]], "batch output"),
                                    ("case_index", 1, "batch output")):
            bad = deepcopy(report)
            bad["groups"][0][field] = value
            with self.assertRaisesRegex(ValueError, error):
                verify_ouro_report(bad, tensors, *args)
        bad = deepcopy(report)
        bad["groups"][0]["readouts"]["case0_row0"]["logical_slots"][-1] = 65
        with self.assertRaisesRegex(ValueError, "KV route"):
            verify_ouro_report(bad, tensors, *args)
        with self.assertRaisesRegex(ValueError, "sealed timing"):
            verify_ouro_report(dict(report, kind="ouro_native_ar_preflight_replay"), tensors, *args)
        with TemporaryDirectory() as tmp:
            src, proof = Path(tmp) / "timing.json", Path(tmp) / "proof.json"
            src.write_bytes(raw)
            proof.write_text(json.dumps(report))
            proof.with_suffix(".logits.safetensors").write_bytes(tensors)
            inputs = self.fixture.cases, self.fixture.records, self.config
            self.assertEqual(set(load_evidence([(src, proof)], source, *inputs)), {key})
            bad = deepcopy(source)
            bad["pairs"][0]["arms"]["ar"]["batch_seconds"] += 1.
            with self.assertRaisesRegex(ValueError, "exact prefix"):
                load_evidence([(src, proof)], bad, *inputs)
