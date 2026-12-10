from copy import deepcopy
import gzip
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, skipIf
from unittest.mock import patch

from bench.common import ROOT, digest, read_json, write_json
from bench.recurrent.cell_checkpoint import _payload_digest
from bench.recurrent.matrix import CONFIG, HUGINN_DEPTH, HUGINN_INITIAL_STATE
from bench.recurrent.runtime import Request
from scripts.audit_a800_drift_collection import audit
from scripts.audit_huginn_norm_replay import audit_reports
from scripts.audit_shared_a800 import audit as matrix_audit
from scripts.huginn_norm_counterfactual import checkpoint_norm, fingerprint
from scripts.huginn_prefill_head_counterfactual import HEAD_OPERATOR, PrefillHeadCounterfactual
from scripts.refresh_a800_timing_seals import refresh
from scripts.replay_huginn_drift import gpu_uuid, plan_witness
from scripts.summarize_a800_attributed_drift import (
    inspect_norm_report, load_evidence, summarize, verify_norm_replacement, verify_norm_report, verify_prefill_head_report,
)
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
                 git_commit="pinned", dtype="bfloat16")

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

    def coverage(self, path, sources=(), *, profile="default", include_performance=False, sealed=False,
                 prefixes=(), cell_inputs=None):
        config = read_json(CONFIG)
        config.update(self.config)
        inputs = dict(drift_pipelines=[(path.parent, sources)]) if sealed else dict(drift_cells=[(path, sources)])
        with patch("scripts.audit_shared_a800.load_cell",
                   return_value=cell_inputs or (self.fixture.cases, self.fixture.records)):
            return matrix_audit(config, path.parent, (), {}, profile=profile,
                                include_performance=include_performance, drift_prefixes=prefixes, **inputs)

    def test_sealed_drift_is_audited_but_not_accepted_without_replays(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "drift-timing.json.gz"
            timing = self.timing()
            setup = timing["setup"]
            setup["matrix_sha256"] = "a" * 64
            calibration = root / "calibration.json"
            calibration.write_text("{}")
            setup["packloop_adaptive"] = dict(calibration_sha256=sha256(calibration.read_bytes()).hexdigest())
            path.write_bytes(gzip.compress(json.dumps(timing).encode()))
            terminal = root / "pipeline.json"
            identity = dict(gpu_uuid="GPU-" + setup["gpu_uuid"], git_commit=setup["git_commit"],
                            matrix_sha256=setup["matrix_sha256"], code_sha256=setup["code_sha256"])
            names = [("calibration", calibration), ("drift-timing", path)]
            manifest = dict(identity, inputs={}, steps=[
                ["calibration", "module", []],
                ["drift-timing", "module", ["--packloop-calibration", str(calibration)]],
            ])
            receipt = dict(status="ok", stage=None, manifest=manifest,
                           completed=[dict(name=name, sha256=sha256(file.read_bytes()).hexdigest())
                                      for name, file in names])
            terminal.write_text(json.dumps(receipt))
            previous = root / "previous.json.gz"
            checkpoint = dict(timing, status="running", completed_cases=0, pairs=[])
            checkpoint["checkpoint_sha256"] = _payload_digest(checkpoint)
            previous.write_bytes(gzip.compress(json.dumps(checkpoint).encode()))
            report = self.coverage(path, sealed=True, include_performance=True, prefixes={path: previous})
            self.assertEqual((report["counts"]["drift_pending"], report["accepted_cells"]), (1, 0))
            self.assertFalse(report["performance_rows"])
            [cell] = [row for row in report["cells"] if row["status"] == "drift_pending"]
            self.assertEqual(cell["pipeline"], dict(path=str(terminal),
                                                    sha256=sha256(terminal.read_bytes()).hexdigest()))
            self.assertEqual(cell["sealed_prefix"], dict(
                path=str(previous), timing_sha256=sha256(previous.read_bytes()).hexdigest(),
                previous_cases=0, previous_pairs=0, appended_cases=1, appended_pairs=1,
                appended_classifications=dict(strict=0, common_hf_drift=1, method_vs_shared_drift=0),
            ))
            for mutate, error in (
                (lambda r: r.update(status="running", stage="drift-timing"), "complete, sealed"),
                (lambda r: r["manifest"].update(gpu_uuid="GPU-other"), "identity differs"),
                (lambda r: r["manifest"]["code_sha256"].update({"benchmark.py": "0" * 64}), "identity differs"),
                (lambda r: r["completed"][-1].update(sha256="0" * 64), "drift-timing digest mismatch"),
                (lambda r: r["completed"][0].update(sha256="0" * 64), "calibration digest mismatch"),
                (lambda r: r["manifest"]["steps"][-1][2].clear(), "calibration digest differs"),
            ):
                damaged = deepcopy(receipt)
                mutate(damaged)
                terminal.write_text(json.dumps(damaged))
                with self.assertRaisesRegex(ValueError, error):
                    self.coverage(path, sealed=True)

    def test_matrix_drift_prefix_rejects_rewritten_pairs_and_unregistered_inputs(self):
        early, final, cases, records = self.fixture.two_seals()
        for timing in (early, final):
            timing["setup"]["git_commit"] = self.setup["git_commit"]
        early.pop("checkpoint_sha256")
        early["checkpoint_sha256"] = _payload_digest(early)
        with TemporaryDirectory() as tmp:
            current = Path(tmp) / "current.json"
            previous = Path(tmp) / "previous.json"
            previous.write_text(json.dumps(early))
            current.write_text(json.dumps(final))
            args = dict(cell_inputs=(cases, records), include_performance=True)
            for prefixes, error in (
                ({previous: current}, "registered drift timing"),
                ({current: current}, "separate snapshot"),
            ):
                with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                    self.coverage(current, prefixes=prefixes, **args)
            report = self.coverage(current, prefixes={current: previous}, **args)
            [cell] = [row for row in report["cells"] if row["status"] == "drift_pending"]
            self.assertEqual(cell["sealed_prefix"]["previous_pairs"], 1)
            self.assertEqual(cell["sealed_prefix"]["appended_classifications"],
                             dict(strict=0, common_hf_drift=1, method_vs_shared_drift=0))
            self.assertEqual(report["performance_rows"], [])

            final["pairs"][0]["arms"]["ar"]["batch_seconds"] += .01
            current.write_text(json.dumps(final))
            self.coverage(current, **args)
            with self.assertRaisesRegex(ValueError, "not a preserved sealed prefix"):
                self.coverage(current, prefixes={current: previous}, **args)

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

    def prefill_report(self, plan, outputs, *, mutate_weight=False):
        prompt = self.fixture.prompt
        head = SimpleNamespace(weight=torch.ones((64, 3), dtype=torch.bfloat16))
        meta = SimpleNamespace(next_token_logits_buffer=None, extend_return_logprob=False)
        processor = SimpleNamespace(do_tensor_parallel_all_gather=False, do_tensor_parallel_all_gather_dp_attn=False)
        diff = plan["difference"]

        def project(hidden, layer, metadata):
            self.assertIs(layer, head)
            self.assertIs(metadata, meta)
            logits = torch.zeros((len(hidden), 64))
            logits[:, diff["actual"]] = 2.
            if len(hidden) > 1:
                logits[:, diff["expected"]] = 3.
                if mutate_weight:
                    layer.weight[diff["actual"], 0] = 0.
            return logits

        processor._get_logits = project
        processor.forward = lambda ids, hidden, lm_head, batch: processor._get_logits(hidden[-1:], lm_head, meta)
        post = SimpleNamespace(logits_processor=processor, lm_head=head)
        executor = SimpleNamespace(model=SimpleNamespace(post_executor=post))
        requests = [Request(f"{sample}/{j}", prompt, 3) for j, sample in enumerate(plan["samples"])]
        hook = PrefillHeadCounterfactual(executor, requests, plan["request_row"], diff, share_prompt_kv=True)
        batch = SimpleNamespace(extend_seq_lens_cpu=[len(prompt)], extend_prefix_lens_cpu=[0],
                                forward_mode=SimpleNamespace(is_extend=lambda: True),
                                out_cache_loc=torch.tensor([12, 13]))
        hidden = torch.arange(6, dtype=torch.bfloat16).reshape(2, 3)
        with hook.install():
            logits = processor.forward(torch.tensor(prompt), hidden, head, batch)[0]
        self.assertIs(processor._get_logits, project)
        self.assertEqual(int(logits.argmax()), diff["actual"])
        tensors = dict(hook.tensors, logits=logits.clone())
        report = dict(kind="huginn_native_ar_drift_replay", schema_version=1, diagnostic_only=True,
                      plan=plan, original_gpu=True, replay_gpu_uuid=plan["gpu_uuid"],
                      readout=dict(prefix_sha256=diff["prefix_sha256"], prefix_tokens=len(prompt),
                                   physical_slots=[12, 13], actual=diff["actual"], logits_dtype=str(logits.dtype)),
                      prefill_head_counterfactual=dict(hook.report(logits), observed_native_tokens=outputs))
        payload = save(tensors)
        return dict(report, logits_sha256=sha256(payload).hexdigest()), payload, tensors

    @skipIf(torch is None, "requires torch and safetensors")
    def test_same_forward_prefill_evidence_reaches_attributed_tier_and_rejects_mutations(self):
        changed = (31, 40, 50)
        timing = self.timing([(changed, changed)])
        cases, records = self.fixture.cases, self.fixture.records
        raw = json.dumps(timing).encode()
        timing = json.loads(raw)
        plan = plan_witness(timing, sha256(raw).hexdigest(), cases, records, self.config, case_index=0)
        report, payload, tensors = self.prefill_report(plan, [changed])
        with TemporaryDirectory() as tmp:
            source, path = [Path(tmp) / name for name in ("source.json", "prefill.json")]
            source.write_bytes(raw)
            path.write_text(json.dumps(report))
            path.with_suffix(".logits.safetensors").write_bytes(payload)
            evidence = load_evidence([(source, path)], timing, cases, records, self.config)
            proof, = evidence.values()
            self.assertEqual((proof["operator"], proof["native_rows"], proof["shadow_rows"]), (HEAD_OPERATOR, 1, 2))
            self.assertEqual(self.summarize(timing, evidence)["status"], "ok")
            self.assertEqual(self.coverage(source, [(source, path)])["counts"]["kernel_attributed"], 1)
            self.assertEqual(self.coverage(source, include_performance=True)["performance_rows"], [])
            coverage = self.coverage(source, [(source, path)], include_performance=True)
            row, = coverage["performance_rows"]
            self.assertEqual((row["acceptance_tier"], row["strict_pairs"], row["kernel_attributed_pairs"],
                              row["cases"], row["repeats"], row["batch_speedup"], row["decode_speedup"]),
                             ("kernel_attributed", 0, 1, 1, 1, 2., 2.))
            self.assertEqual(row["timing_sha256"], sha256(raw).hexdigest())
            self.assertIsNone(row["batch_speedup_ci95_lo"])

        op_key = "prefill_head_counterfactual"
        for key, value, pattern in (
            ("proof_schema", 0, "schema"),
            ("observed_native_tokens", [(31, 41, 50)], "full batch"),
            ("coda_physical_slots", [13, 12], "coda path"),
            ("native_rows", 2, "coda path"),
            ("reference_token", 32, "token flip"),
        ):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, pattern):
                invalid = deepcopy(report)
                invalid[op_key][key] = value
                verify_prefill_head_report(invalid, payload, plan, timing["setup"], records)
        with self.assertRaisesRegex(ValueError, "original A800"):
            verify_prefill_head_report(dict(report, original_gpu=False), payload, plan, timing["setup"], records)
        with self.assertRaisesRegex(ValueError, "tensor digest"):
            verify_prefill_head_report(report, payload + b"0", plan, timing["setup"], records)
        invalid = deepcopy(report)
        name = "prefill_head_shadow_input"
        altered = dict(tensors, **{name: tensors[name] + 1})
        invalid[op_key]["tensors"][name] = fingerprint(altered[name])
        modified = save(altered)
        invalid["logits_sha256"] = sha256(modified).hexdigest()
        with self.assertRaisesRegex(ValueError, "operands or logit geometry"):
            verify_prefill_head_report(invalid, modified, plan, timing["setup"], records)
        with self.assertRaisesRegex(ValueError, "changed the operands"):
            self.prefill_report(plan, [changed], mutate_weight=True)

        alias = dict(plan, samples=["gsm8k:0", "gsm8k:0"], request_row=1,
                     ar_output_sha256=[digest(changed)] * 2)
        report, payload, _ = self.prefill_report(alias, [changed] * 2)
        shared_setup = dict(timing["setup"], arena=dict(timing["setup"]["arena"], shared_prompt_kv=True))
        self.assertEqual(verify_prefill_head_report(report, payload, alias, shared_setup, records)["native_rows"], 1)
        with self.assertRaisesRegex(ValueError, "coda path"):
            verify_prefill_head_report(report, payload, alias, timing["setup"], records)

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
    def test_norm_replacement_checks_bf16_rounding_and_negative_weights(self):
        x = torch.ones((2, 1), dtype=torch.bfloat16)
        weight = torch.tensor([-1.], dtype=torch.bfloat16)
        midpoint = 1. - 2**-9
        eps = 1 / midpoint**2 - 1
        adjacent = torch.tensor([[-1.], [-(1. - 2**-8)]], dtype=x.dtype)
        verify_norm_replacement(x, weight, adjacent, eps)
        invalid = adjacent.clone()
        invalid[1, 0] = -(1. - 2**-7)
        with self.assertRaisesRegex(ValueError, "not the checkpoint RMSNorm"):
            verify_norm_replacement(x, weight, invalid, eps)

    @skipIf(torch is None, "requires torch and safetensors")
    def test_evidence_recomputes_logits_and_only_accepts_exact_checkpoint_prefix(self):
        fixture = self.fixture
        timing = json.loads(json.dumps(self.timing()))
        with TemporaryDirectory(dir=ROOT) as tmp:
            src, path = Path(tmp) / "checkpoint.json", Path(tmp) / "replay.json"
            raw = json.dumps(self.timing(status="running")).encode()
            src.write_bytes(raw)
            witness = plan_witness(json.loads(raw), sha256(raw).hexdigest(), fixture.cases, fixture.records,
                                   self.config, 0, 0)
            x = torch.tensor([[2., 4.]], dtype=torch.bfloat16)
            weight = torch.tensor([1., 2.], dtype=torch.bfloat16)
            replacement = checkpoint_norm(x, weight, 1e-6)
            norm = replacement.clone()
            norm[0, 1] += 1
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
            root = Path(tmp).resolve()
            config = dict(read_json(CONFIG), **self.config)
            previous = self.coverage(src)
            with patch("scripts.audit_shared_a800.load_cell", return_value=args[:2]):
                with patch("scripts.summarize_a800_attributed_drift.load_evidence", return_value={}):
                    out = root / "no-contribution"
                    with self.assertRaisesRegex(ValueError, "must verify at least one new"):
                        refresh(config, root, previous, [], out, {}, new_evidence=[(src, path)])
                    self.assertFalse((out / "overall.csv").exists())

                partial = refresh(config, root, previous, [], root / "evidence", {}, new_evidence=[(src, path)])
                cell = next(c for c in partial["cells"] if c["status"] == "drift_pending")
                self.assertEqual(cell["verified_witnesses"], list(evidence.values()))
                self.assertEqual(cell["unresolved_witnesses"], [])
                self.assertEqual((partial["accepted_cells"], partial["overall_export"]["rows"]), (0, 0))
                with self.assertRaisesRegex(ValueError, "Duplicate replay"):
                    refresh(config, root, partial, [], root / "duplicate", {}, new_evidence=[(src, path)])

                finished = root / "finished.json.gz"
                write_json(finished, timing)
                path.write_text(json.dumps(report, indent=2))
                with self.assertRaisesRegex(ValueError, "changed previous verified_witnesses"):
                    refresh(config, root, partial, [finished], root / "reencoded-replay", {})
                path.write_text(json.dumps(report))
                final_review = refresh(config, root, partial, [finished], root / "accepted", {})
                cell = next(c for c in final_review["cells"] if c["status"] == "kernel_attributed")
                self.assertEqual(cell["verified_witnesses"], list(evidence.values()))
                self.assertEqual((final_review["accepted_cells"], final_review["overall_export"]["rows"]), (1, 1))
                with self.assertRaisesRegex(ValueError, "registered pending drift cell"):
                    refresh(config, root, final_review, [], root / "already-accepted", {},
                            new_evidence=[(src, path)])
            for extra in ("prefill_head_counterfactual", "qkv_counterfactual", "recurrent_norm_screen",
                          "future_counterfactual"):
                with self.subTest(extra=extra):
                    path.write_text(json.dumps(dict(report, **{extra: {"status": "ok"}})))
                    with self.assertRaisesRegex(ValueError, "exactly one Huginn operator intervention"):
                        load_evidence([(src, path)], timing, *args)
            diagnostic = dict(report, qkv_counterfactual=report["norm_counterfactual"])
            del diagnostic["norm_counterfactual"]
            path.write_text(json.dumps(diagnostic))
            with self.assertRaisesRegex(ValueError, "eligible for attribution"):
                load_evidence([(src, path)], timing, *args)
            path.write_text(json.dumps(report))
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
            invalid = replacement.clone()
            invalid[0, 1] += 2
            invalid_tensors = save(dict(**inputs, norm_replacement=invalid, logits=left, counterfactual_logits=right))
            with self.assertRaisesRegex(ValueError, "not the checkpoint RMSNorm"):
                verify_norm_report(dict(report, logits_sha256=sha256(invalid_tensors).hexdigest()),
                                   invalid_tensors, witness, fixture.records)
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

            for token, alternative, status in (
                (41, left.clone(), "same_token"),
                (41, left * 2, "same_token"),
                (42, torch.nn.functional.one_hot(torch.tensor(42), num_classes=48).float(),
                 "changed_to_other_token"),
            ):
                with self.subTest(token=token, status=status, changed=not torch.equal(left, alternative)):
                    candidate = deepcopy(short)
                    arm = candidate["norm_counterfactual"]
                    output = [30, token]
                    arm.update(status=status, counterfactual_argmax=token, output_sha256=[digest(output)],
                               observed_tokens=dict(native=[self.common], counterfactual=[output]),
                               logits_changed_elements=int((left != alternative).sum()),
                               counterfactual_margin=float(alternative[41] - alternative[40]))
                    arm["readout"]["actual"] = token
                    sidecar = save(dict(**inputs, norm_replacement=replacement, logits=left,
                                         counterfactual_logits=alternative))
                    candidate["logits_sha256"] = sha256(sidecar).hexdigest()
                    inspected = inspect_norm_report(candidate, sidecar, witness, fixture.records)
                    self.assertTrue(inspected["diagnostic_only"])
                    self.assertEqual(inspected["outcome"]["status"], status)
                    self.assertEqual(inspected["outcome"]["logits_changed_elements"], int((left != alternative).sum()))
                    with self.assertRaisesRegex(ValueError, "did not restore"):
                        verify_norm_report(candidate, sidecar, witness, fixture.records)
                    path.write_text(json.dumps(candidate))
                    path.with_suffix(".logits.safetensors").write_bytes(sidecar)
                    resolve = lambda **kwargs: witness if kwargs == {"witness_id": witness["witness_id"]} else None
                    [replay] = audit_reports([path], resolve, fixture.records)
                    self.assertEqual(replay["outcome"], inspected["outcome"])
                    with self.assertRaisesRegex(ValueError, "one replay per witness"):
                        audit_reports([path, path], resolve, fixture.records)
                    with self.assertRaisesRegex(ValueError, "did not restore"):
                        load_evidence([(src, path)], timing, *args)
                    candidate["norm_counterfactual"]["status"] = "restored_reference_token"
                    with self.assertRaisesRegex(ValueError, "recorded token flip"):
                        inspect_norm_report(candidate, sidecar, witness, fixture.records)
