from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipIf
from unittest.mock import patch

from bench.common import digest, read_json
from bench.recurrent.cell_checkpoint import _payload_digest
from bench.recurrent.matrix import CONFIG, HUGINN_DEPTH, HUGINN_INITIAL_STATE
from scripts.audit_a800_drift_collection import audit
from scripts.audit_shared_a800 import audit as matrix_audit
from scripts.huginn_norm_counterfactual import fingerprint
from scripts.replay_huginn_drift import gpu_uuid, plan_witness
from scripts.summarize_a800_attributed_drift import load_evidence, summarize, verify_norm_report
import test_audit_a800_drift_collection as fixtures

try:
    import torch
    from safetensors.torch import save
except ModuleNotFoundError:
    torch = None


class AttributedSummaryTests(TestCase):
    methods, datasets = ["wavefront"], ["gsm8k"]
    config = dict(speculative_methods=methods, datasets=datasets)
    fixture = fixtures.DriftCollectionTests()
    common = (30, 41, 51)
    setup = dict(fixture.setup, target_depth=HUGINN_DEPTH, initial_state=HUGINN_INITIAL_STATE,
                 git_commit="pinned")

    def timing(self, arms=None, *, status="ok"):
        if arms is None:
            arms = [(self.common, self.common)]
        pairs = []
        for i, (ar, method) in enumerate(arms):
            pair = self.fixture.pair(ar, method)
            pair["repeat"] = i
            pair["order"] = ["ar", "wavefront"] if i % 2 == 0 else ["wavefront", "ar"]
            pair["arms"]["ar"]["batch_seconds"] = 6
            pair["arms"]["ar"]["decode_seconds"] = 4
            pairs.append(pair)
        result = dict(kind="shared_a800_numeric_drift_collection", schema_version=2, status=status,
                      setup=dict(self.setup, repeats=len(arms)), pairs=pairs)
        if status == "running":
            result["completed_cases"] = 1
            result["checkpoint_sha256"] = _payload_digest(result)
        return result

    def summarize(self, timing, evidence=None):
        return summarize(timing, self.fixture.cases, self.fixture.records, self.methods, self.datasets, evidence or {})

    def coverage(self, path, sources=(), *, profile="default"):
        config = read_json(CONFIG)
        config.update(self.config)
        with patch("scripts.audit_shared_a800.load_cell", return_value=(self.fixture.cases, self.fixture.records)):
            return matrix_audit(config, path.parent, (), {}, profile=profile, drift_cells=[(path, sources)])

    def test_only_complete_attributed_common_ar_gets_separate_speedup(self):
        timing = self.timing()
        report = self.summarize(timing)
        self.assertEqual(report["status"], "unattributed")
        self.assertIsNone(report["results"][0]["performance"])
        [key] = report["unresolved_witnesses"]
        evidence = {key: dict(witness_id=key, replay_sha256="a" * 64, source_timing_sha256="b" * 64,
                              sidecar_sha256="c" * 64)}
        report = self.summarize(timing, evidence)
        self.assertEqual(report["status"], "ok")
        self.assertFalse(report["eligible_for_strict_matrix"])
        self.assertEqual(report["results"][0]["common_hf_drift"], 1)
        values = report["results"][0]["performance"]["speedup"]
        self.assertEqual({k: v["value"] for k, v in values.items()}, {"batch": 2., "decode": 2.})
        running = self.summarize(self.timing(status="running"), evidence)
        self.assertEqual(running["status"], "incomplete")
        self.assertIsNone(running["results"][0]["performance"])

    def test_distinct_failure_categories_never_report_a_ratio(self):
        for arms, status in (
            ([(self.common, (30, 41, 52))], "method_review_required"),
            ([(self.common, self.common), (self.fixture.target, self.fixture.target)], "multiple_ar_outcomes"),
            ([(self.fixture.target, self.fixture.target)], "use_formal_pipeline"),
        ):
            with self.subTest(status=status):
                report = self.summarize(self.timing(arms))
                self.assertEqual(report["status"], status)
                self.assertIsNone(report["results"][0]["performance"])

    def test_matrix_never_counts_pending_drift_as_accepted(self):
        for timing, status, counts in (
            (self.timing(status="running"), "incomplete", (0, 1, 0)),
            (self.timing(), "unattributed", (0, 1, 0)),
            (self.timing([(self.common, (30, 41, 52))]), "method_review_required", (0, 0, 1)),
            (self.timing([(self.fixture.target, self.fixture.target)]), "use_formal_pipeline", (1, 0, 0)),
        ):
            with self.subTest(status=status), TemporaryDirectory() as tmp:
                path = Path(tmp) / "timing.json"
                raw = json.dumps(timing).encode()
                path.write_bytes(raw)
                coverage = self.coverage(path)
                self.assertEqual(coverage["accepted_cells"], 0)
                self.assertEqual(coverage["counts"]["drift_pending"], 1)
                cell, = (c for c in coverage["cells"] if c["status"] == "drift_pending")
                self.assertEqual(cell["attribution_status"], status)
                self.assertEqual(tuple(cell[k] for k in (
                    "strict_pairs", "common_hf_drift_pairs", "method_vs_shared_drift_pairs")), counts)
                self.assertEqual(cell["drift_timing"], dict(path=str(path), sha256=sha256(raw).hexdigest()))
                self.assertNotIn("performance", cell)
                with self.assertRaisesRegex(ValueError, "attention profile"):
                    self.coverage(path, profile="native-packloop")

    def test_nvidia_smi_and_torch_gpu_uuid_formats_match(self):
        self.assertEqual(gpu_uuid("GPU-" + self.setup["gpu_uuid"]), gpu_uuid(self.setup["gpu_uuid"]))

    @skipIf(torch is None, "requires torch and safetensors")
    def test_evidence_recomputes_logits_and_only_accepts_exact_checkpoint_prefix(self):
        fixture = self.fixture
        timing = json.loads(json.dumps(self.timing()))
        with TemporaryDirectory() as tmp:
            src, path = Path(tmp) / "checkpoint.json", Path(tmp) / "replay.json"
            raw = json.dumps(self.timing(status="running")).encode()
            src.write_bytes(raw)
            witness = plan_witness(json.loads(raw), sha256(raw).hexdigest(), fixture.cases, fixture.records,
                                   self.config, 0, 0)
            x = torch.tensor([[2., 4.]], dtype=torch.bfloat16)
            weight = torch.tensor([1., 2.], dtype=torch.bfloat16)
            norm, replacement = x * weight, x.clone()
            left, right = torch.zeros(48), torch.zeros(48)
            left[41], right[40] = 2., 3.
            inputs = dict(norm_input=x, norm_weight=weight, norm_native=norm)
            tensors = save(dict(**inputs, norm_replacement=replacement, logits=left, counterfactual_logits=right))
            path.with_suffix(".logits.safetensors").write_bytes(tensors)
            prefix = witness["difference"]["prefix_sha256"]
            readout = dict(prefix_sha256=prefix, prefix_tokens=3, physical_slots=[1, 2, 3],
                           logits_dtype=str(left.dtype))
            history = dict(request_positions_sha256=digest([("gsm8k:0/0", 2)]),
                           layer_timelines=dict(pre=2, recurrent=4 * HUGINN_DEPTH, post=2),
                           sha256_by_role=dict(pre="1" * 64, recurrent="2" * 64, post="3" * 64))
            changed = [30, 40, 55]
            report = dict(
                kind="huginn_native_ar_drift_replay", schema_version=1, diagnostic_only=True, plan=witness,
                original_gpu=True, replay_gpu_uuid=witness["gpu_uuid"], logits_sha256=sha256(tensors).hexdigest(),
                readout=dict(**readout, actual=41),
                norm_counterfactual=dict(
                    status="restored_reference_token", operator=dict(
                        role="coda", calls=2, eps=1e-6, inputs={k: fingerprint(v) for k, v in inputs.items()},
                        routes=[dict(request_id="gsm8k:0/0", position=2, token=30, kv_path=[1, 2, 3])],
                    ),
                    historical_kv=dict(native=history, counterfactual=deepcopy(history)),
                    native_argmax=41, counterfactual_argmax=40, reference_token=40, norm_changed_elements=1,
                    logits_changed_elements=2, native_margin=2., counterfactual_margin=-3.,
                    readout=dict(**readout, actual=40), observed_tokens=dict(native=[self.common], counterfactual=[changed]),
                    output_sha256=[digest(changed)],
                ),
            )
            path.write_text(json.dumps(report))
            args = fixture.cases, fixture.records, self.config
            evidence = load_evidence([(src, path)], timing, *args)
            self.assertEqual(self.summarize(timing, evidence)["status"], "ok")
            final = Path(tmp) / "timing.json"
            final.write_text(json.dumps(timing))
            coverage = self.coverage(final, [(src, path)])
            self.assertEqual((coverage["accepted_cells"], coverage["counts"]["ok"],
                               coverage["counts"]["kernel_attributed"]), (1, 0, 1))
            cell, = (c for c in coverage["cells"] if c["status"] == "kernel_attributed")
            self.assertEqual((cell["strict_pairs"], cell["kernel_attributed_pairs"]), (0, 1))
            self.assertEqual(cell["verified_witnesses"], list(evidence.values()))
            self.assertEqual(cell["unresolved_witnesses"], [])
            self.assertNotIn("performance", cell)
            changed_timing = Path(tmp) / "changed-timing.json"
            mutated = deepcopy(timing)
            mutated["pairs"][0]["arms"]["ar"]["batch_seconds"] = 12.
            changed_timing.write_text(json.dumps(mutated))
            with self.assertRaisesRegex(ValueError, "exact prefix"):
                self.coverage(changed_timing, [(src, path)])
            with path.with_suffix(".logits.safetensors").open("ab") as sidecar:
                sidecar.write(b"0")
            with self.assertRaisesRegex(ValueError, "tensor digest"):
                self.coverage(final, [(src, path)])
            path.with_suffix(".logits.safetensors").write_bytes(tensors)
            self.assertEqual(len(audit(timing, *args[:2], self.methods, self.datasets)["attribution_worklist"]["pending"]), 1)
            short = deepcopy(report)
            arm = short["norm_counterfactual"]
            arm["counterfactual_scope"] = "through_witness"
            with self.assertRaisesRegex(ValueError, "batch prefix"):
                verify_norm_report(short, tensors, witness, fixture.records)
            arm["observed_tokens"]["counterfactual"] = [changed[:2]]
            arm["output_sha256"] = [digest(changed[:2])]
            self.assertEqual(verify_norm_report(short, tensors, witness, fixture.records),
                             verify_norm_report(report, tensors, witness, fixture.records))
            arm["observed_tokens"]["native"] = [self.common[:2]]
            with self.assertRaisesRegex(ValueError, "batch prefix"):
                verify_norm_report(short, tensors, witness, fixture.records)
            with self.assertRaisesRegex(ValueError, "original A800"):
                verify_norm_report(dict(report, original_gpu=False), tensors, witness, fixture.records)
            with self.assertRaisesRegex(ValueError, "tensor digest"):
                verify_norm_report(report, tensors + b"0", witness, fixture.records)
            bogus = deepcopy(report)
            bogus["norm_counterfactual"]["historical_kv"]["counterfactual"]["sha256_by_role"]["post"] = "4" * 64
            with self.assertRaisesRegex(ValueError, "actual historical KV"):
                verify_norm_report(bogus, tensors, witness, fixture.records)
            bogus = deepcopy(report)
            for arm in ("native", "counterfactual"):
                bogus["norm_counterfactual"]["historical_kv"][arm]["layer_timelines"]["recurrent"] = HUGINN_DEPTH
            with self.assertRaisesRegex(ValueError, "actual historical KV"):
                verify_norm_report(bogus, tensors, witness, fixture.records)
            bogus = deepcopy(report)
            del bogus["norm_counterfactual"]["historical_kv"]
            with self.assertRaisesRegex(ValueError, "actual historical KV"):
                verify_norm_report(bogus, tensors, witness, fixture.records)
            recurrent = deepcopy(report)
            op = recurrent["norm_counterfactual"]["operator"]
            op.update(role="recurrent", calls=1, loop=2, block=3, module="norm_4")
            verified = verify_norm_report(recurrent, tensors, witness, fixture.records)
            self.assertEqual((verified["operator"], verified["loop"], verified["block"], verified["module"]),
                             ("recurrent_rmsnorm", 2, 3, "norm_4"))
            for key, invalid in (("loop", HUGINN_DEPTH), ("block", 4), ("module", "norm_1"), ("block", True)):
                with self.subTest(key=key, invalid=invalid), self.assertRaisesRegex(ValueError, "RMSNorm site"):
                    bad = deepcopy(recurrent)
                    bad["norm_counterfactual"]["operator"][key] = invalid
                    verify_norm_report(bad, tensors, witness, fixture.records)
            bogus = deepcopy(report)
            bogus["norm_counterfactual"]["counterfactual_margin"] = 0.
            with self.assertRaisesRegex(ValueError, "recorded token flip"):
                verify_norm_report(bogus, tensors, witness, fixture.records)
            bogus = deepcopy(report)
            arm = bogus["norm_counterfactual"]
            arm["observed_tokens"]["counterfactual"][0][0] = 2
            arm["output_sha256"] = [digest(arm["observed_tokens"]["counterfactual"][0])]
            with self.assertRaisesRegex(ValueError, "batch prefix"):
                verify_norm_report(bogus, tensors, witness, fixture.records)
            bogus = deepcopy(timing)
            bogus["pairs"][0]["arms"]["ar"]["batch_seconds"] = 12.
            with self.assertRaisesRegex(ValueError, "exact prefix"):
                load_evidence([(src, path)], bogus, *args)
