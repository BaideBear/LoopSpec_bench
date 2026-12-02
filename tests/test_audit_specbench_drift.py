from copy import deepcopy
from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

from bench.common import digest
from bench.recurrent.runtime import Readout, Request, Runtime
from bench.recurrent.sampling import FIXED_CDF_PROTOCOL, PositionSampling
from scripts.audit_specbench_drift import (
    audit, audit_first_ar, audit_method_pair, audit_pair, classify_differences, select_input_only_witnesses,
)
from scripts.freeze_specbench_inputs import SpecBenchTurns, freeze
from scripts.replay_specbench_hf_sampling import replay_cases
from scripts.replay_specbench_shared_sampling import select_examples, select_method_witnesses
from scripts.run_specbench_hf import PAPER_THROUGHPUT, collect_conversation
from scripts.run_specbench_shared import DRIFT_KIND, SINGLE_PASS_KIND, compare_hf, measure_arm, run_pair, run_repeats
from test_run_specbench_shared import ChunkOracle, Turns


class ReplayOracle(ChunkOracle):
    supports_position_sampling = True

    def __init__(self, bias):
        self.bias = bias
        super().__init__()

    def predict_token(self, prefix, kind):
        token = (sum(prefix) + len(prefix) + self.bias) % 256
        return Readout(token, ((token, 0.9),) if kind == "draft" else ())


class SpecBenchDriftAuditTests(TestCase):
    def setUp(self):
        self.requests = [Request("specbench:1/0", (2, 3), 5, sampling=PositionSampling(1, 42, "specbench:1/0")),
                         Request("specbench:2/0", (20, 11), 8, sampling=PositionSampling(1, 42, "specbench:2/0"))]
        self.turns = Turns()
        self.common = dict(depth=4, loopfill=dict(nodes=3, indexed=True), history_mode="online",
                           synchronize=lambda: None)
        packet, outputs = measure_arm(Runtime(ReplayOracle(2), 2, 8), self.turns, self.requests, "ar", **self.common)
        self.hf = {rid: dict(row, token_ids=outputs[rid]) for rid, row in packet["turns"].items()}
        self.setup = dict(profile=PAPER_THROUGHPUT)

    def capture(self, spec_bias=0):
        runtime = Runtime(ReplayOracle(0), 2, 8)

        def measure(runtime, turns, requests, arm, **kwargs):
            if arm == "loopfill" and spec_bias:
                runtime = Runtime(ReplayOracle(spec_bias), 2, 8)
            return measure_arm(runtime, turns, requests, arm, **kwargs)

        with patch("scripts.run_specbench_shared.FULL_COUNTS", (2, 3)), \
                patch("scripts.run_specbench_shared.measure_arm", side_effect=measure):
            return run_pair(runtime, self.turns, self.requests, 0, hf_turns=self.hf, archive_outputs=True, **self.common)

    def report(self, pair, status="collected"):
        return dict(kind=DRIFT_KIND, schema_version=1, diagnostic_only=True, independent_reference_verified=False,
                    independent_reference_sha256="reference", status=status,
                    setup=dict(self.setup, batch=2, repeats=1, history="online"), pairs=[pair])

    def test_unpaired_ar_audit_rebuilds_the_same_witnesses_as_a_completed_pair(self):
        runtime = Runtime(ReplayOracle(0), 2, 8)
        report = dict(self.report(None, status="running"), pairs=[])
        saved = []
        with patch("scripts.run_specbench_shared.FULL_COUNTS", (2, 3)), \
                patch("scripts.audit_specbench_drift.FULL_COUNTS", (2, 3)):
            run_repeats(report, runtime, self.turns, self.requests, self.hf, paper_full=True,
                        save=lambda _: None, save_first_ar=saved.append, **self.common)
            [transcript] = saved
            result = audit_first_ar(transcript, self.setup, self.turns, self.requests, self.hf, "reference")
            self.assertEqual((result["status"], result["compared_repeats"]), ("unpaired", 0))
            self.assertTrue(result["full_concurrency_observed"])
            paired = audit(report, self.setup, self.turns, self.requests, self.hf, "reference")["pairs"][0]
            self.assertEqual(result["witnesses"], [w for w in paired["witnesses"] if w["comparison"] == "shared_ar_vs_hf"])
            self.assertEqual(len(result["witnesses"]), 2)
            self.assertEqual(len(result["changed_inputs"]), 1)
            reference = dict(setup=self.setup, turns=self.hf)
            replay = replay_cases(transcript, reference, "reference", self.turns, self.requests, 0)
            self.assertEqual(replay, replay_cases(report, reference, "reference", self.turns, self.requests, 0))
            first_id = self.requests[0].request_id
            self.assertEqual(select_examples(transcript, reference, "reference", self.turns, self.requests, [first_id]),
                             [case for case in replay if case[0].request_id == first_id])
            with self.assertRaisesRegex(ValueError, "only the first AR execution"):
                replay_cases(transcript, reference, "reference", self.turns, self.requests, 1)
            with self.assertRaisesRegex(ValueError, "terminal full SpecBench pair"):
                select_method_witnesses(transcript, reference, "reference", self.turns, self.requests, [first_id], 0)
            damaged = deepcopy(transcript)
            damaged["layout"] = dict.fromkeys(damaged["layout"], 1)
            with self.assertRaisesRegex(ValueError, "fully batched standalone"):
                replay_cases(damaged, reference, "reference", self.turns, self.requests, 0)
            damaged = deepcopy(transcript)
            original = damaged["output_token_ids"]["specbench:1/0"]
            damaged["output_token_ids"]["specbench:1/0"] = (original[0] + 1, *original[1:])
            with self.assertRaisesRegex(ValueError, "Archived inputs"):
                replay_cases(damaged, reference, "reference", self.turns, self.requests, 0)
            damaged = deepcopy(transcript)
            damaged["turns"]["specbench:1/0"]["seconds"] = 1.0
            with self.assertRaisesRegex(ValueError, "Malformed"):
                audit_first_ar(damaged, self.setup, self.turns, self.requests, self.hf, "reference")

    def test_detects_global_and_method_drift_without_counting_followup_as_same_prefix(self):
        pair = self.capture(spec_bias=1)
        with patch("scripts.audit_specbench_drift.FULL_COUNTS", (2, 3)):
            result = audit(self.report(pair, status="method_disagreement"), self.setup,
                           self.turns, self.requests, self.hf, "reference")
        [result] = result["pairs"]
        self.assertEqual(result["shared_turn_differences"], 3)
        self.assertEqual(result["hf_changed_inputs"], {"ar": 1, "loopfill": 1})
        self.assertEqual([(w["comparison"], w["request_id"]) for w in result["witnesses"]], [
            ("loopfill_vs_shared_ar", "specbench:1/0"), ("loopfill_vs_shared_ar", "specbench:2/0"),
            ("shared_ar_vs_hf", "specbench:1/0"), ("shared_ar_vs_hf", "specbench:2/0"),
        ])
        self.assertEqual(result["witnesses"][0]["prefix_sha256"], digest(self.requests[0].prompt))
        self.assertEqual(result["witnesses"][0]["actual"], pair["output_token_ids"]["loopfill"]["specbench:1/0"][0])
        self.assertEqual(result["witnesses"][0]["expected"], pair["output_token_ids"]["ar"]["specbench:1/0"][0])
        draw = self.requests[0].sampling.draw(0)
        self.assertEqual(result["witnesses"][0]["sample_draw"], dict(temperature=draw.temperature, uniform=draw.uniform))
        self.assertEqual(result["termination_differences"], [])
        self.assertEqual([(r["comparison"], r["request_id"], r["parent_request_id"])
                          for r in result["changed_inputs"]], [
            (comparison, "specbench:1/1", "specbench:1/0") for comparison in
            ("loopfill_vs_hf", "loopfill_vs_shared_ar", "shared_ar_vs_hf")
        ])
        for row in result["changed_inputs"]:
            self.assertNotEqual(row["actual_prompt_sha256"], row["expected_prompt_sha256"])
            self.assertNotEqual(row["actual_parent_output_sha256"], row["expected_parent_output_sha256"])

    def test_terminal_length_difference_is_never_a_sampling_witness(self):
        request = self.requests[0]
        rid = request.request_id
        transcript = {rid: request}, {rid: None}
        differences = {rid: dict(input_differs=False, stop_differs=True,
                                 first_token_difference=dict(index=1, actual=None, expected=8))}
        witnesses, changed, termination = classify_differences(
            "shared_ar_vs_hf", differences, 0, transcript, transcript, {rid: [7]}, {rid: [7, 8]},
        )
        self.assertFalse(witnesses or changed)
        self.assertEqual(termination[0]["difference"], differences[rid]["first_token_difference"])
        self.assertEqual((termination[0]["actual_output_tokens"], termination[0]["expected_output_tokens"]), (1, 2))

    def test_rejects_reference_followup_not_built_from_its_own_answer(self):
        pair = self.capture()
        hf = deepcopy(self.hf)
        hf["specbench:1/1"]["prompt_sha256"] = pair["arms"]["ar"]["turns"]["specbench:1/1"]["prompt_sha256"]
        # Update the serialized comparison so only reconstructing the frozen HF input detects the error.
        pair["hf_differences"] = {name: compare_hf(name, arm, pair["output_token_ids"][name], hf)
                                  for name, arm in pair["arms"].items()}
        with patch("scripts.audit_specbench_drift.FULL_COUNTS", (2, 3)), \
                self.assertRaisesRegex(ValueError, "Archived inputs"):
            audit_pair(pair, 0, self.turns, self.requests, hf, 2)

    def test_rejects_leaked_history_and_reordered_completions(self):
        pair = self.capture()
        loopfill = pair["arms"]["loopfill"]
        outputs = pair["output_token_ids"]["loopfill"]
        digests = [digest(outputs[rid]) for rid in loopfill["turns"]]
        self.assertEqual(loopfill["final_history"], dict(sequences=3, sha256=digest(digests)))
        extra = digest([99, 99])
        with patch("scripts.audit_specbench_drift.FULL_COUNTS", (2, 3)):
            for history in (dict(sequences=4, sha256=digest([extra, *digests])),
                            dict(sequences=3, sha256=digest([extra, *digests[1:]]))):
                corrupted = deepcopy(pair)
                corrupted["arms"]["loopfill"]["final_history"] = history
                with self.assertRaisesRegex(ValueError, "History fingerprint"):
                    audit_pair(corrupted, 0, self.turns, self.requests, self.hf, 2)
            corrupted = deepcopy(pair)
            arm = corrupted["arms"]["loopfill"]
            order = ["specbench:1/1", "specbench:1/0", "specbench:2/0"]
            arm["turns"] = {rid: arm["turns"][rid] for rid in order}
            arm["final_history"] = dict(sequences=3, sha256=digest([digest(outputs[rid]) for rid in order]))
            with self.assertRaisesRegex(ValueError, "follow-up before its parent"):
                audit_pair(corrupted, 0, self.turns, self.requests, self.hf, 2)
            with self.assertRaisesRegex(ValueError, "History fingerprint"):
                audit_pair(pair, 0, self.turns, self.requests, self.hf, 2, history_mode="local-only")
            arm = deepcopy(pair)
            arm["arms"]["loopfill"]["final_history"] = dict(sequences=0, sha256=digest([]))
            self.assertTrue(audit_pair(arm, 0, self.turns, self.requests, self.hf, 2,
                                       history_mode="local-only")["shared_ar_match"])

    def test_shared_and_hf_replay_select_audited_archive_and_reject_tampered_outputs(self):
        pair = self.capture()
        raw = self.report(pair)
        reference = dict(setup=self.setup, turns=self.hf)
        expected = self.requests[0]
        with patch("scripts.audit_specbench_drift.FULL_COUNTS", (2, 3)):
            first, second = replay_cases(raw, reference, "reference", self.turns, self.requests, 0)
            self.assertEqual({first[0].request_id, second[0].request_id}, {"specbench:1/0", "specbench:2/0"})
            witness, = select_examples(raw, reference, "reference", self.turns, self.requests, [expected.request_id])
            self.assertEqual(witness[0], expected)
            self.assertEqual(witness[3], digest(expected.prompt))
            for field, replacement in (("prompt_sha256", "wrong"), ("output_sha256", "wrong"), ("stop", "eos")):
                corrupt = deepcopy(pair)
                corrupt["arms"]["loopfill"]["turns"]["specbench:1/1"][field] = replacement
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, "Archived inputs"):
                    audit_pair(corrupt, 0, self.turns, self.requests, self.hf, 2)
            corrupt = dict(pair, shared_ar_match=False)
            with self.assertRaisesRegex(ValueError, "Pair flags"):
                replay_cases(self.report(corrupt), reference, "reference", self.turns, self.requests, 0)

    def test_method_replay_selects_same_prefix_but_not_propagated_followup(self):
        pair = self.capture(spec_bias=1)
        reference = dict(setup=self.setup, turns=self.hf)
        raw = self.report(pair, status="method_disagreement")
        with patch("scripts.audit_specbench_drift.FULL_COUNTS", (2, 3)):
            archived, selected = select_method_witnesses(raw, reference, "reference", self.turns, self.requests,
                                                        ["specbench:1/0"], 0)
            self.assertIs(archived, pair)
            self.assertEqual(selected["specbench:1/0"]["comparison"], "loopfill_vs_shared_ar")
            for ids in (["specbench:1/1"], ["specbench:1/0", "specbench:1/0"]):
                with self.assertRaisesRegex(ValueError, "unique same-prefix"):
                    select_method_witnesses(raw, reference, "reference", self.turns, self.requests, ids, 0)
            with self.assertRaisesRegex(ValueError, "terminal full"):
                select_method_witnesses(dict(raw, status="running"), reference, "reference", self.turns, self.requests,
                                        ["specbench:1/0"], 0)

    def test_method_only_audit_needs_no_hf_and_validates_single_pass_transcript(self):
        pair = self.capture(spec_bias=1)
        setup = dict(self.setup, temperature=1)
        legacy = self.report(pair, status="method_disagreement")
        legacy["setup"].update(setup)
        legacy.update(first_rejected_repeat=0, rejected_stage="paired_run")
        new = dict(legacy, kind=SINGLE_PASS_KIND, status="mismatch", independent_reference_sha256=None,
                   pairs=[dict(pair, independent_hf_match=None, hf_differences=None)])
        with patch("scripts.audit_specbench_drift.FULL_COUNTS", (2, 3)):
            old_result = audit_method_pair(legacy, setup, self.turns, self.requests)
            result = audit_method_pair(new, setup, self.turns, self.requests)
            self.assertEqual(result, old_result)
            self.assertEqual(result["shared_turn_differences"], 3)
            self.assertFalse(result["kernel_attributed"])
            self.assertEqual({row["request_id"] for row in result["witnesses"]}, {"specbench:1/0", "specbench:2/0"})
            self.assertEqual([row["request_id"] for row in result["changed_inputs"]], ["specbench:1/1"])
            self.assertTrue(all(set(row["completion_rank"]) == {"ar", "loopfill"} for row in result["witnesses"]))
            ids = ["specbench:2/0", "specbench:1/0"]
            _, legacy_selection = select_method_witnesses(
                legacy, dict(setup=setup, turns=self.hf), "reference", self.turns, self.requests, ids, 0,
            )
            selected_pair, selected = select_input_only_witnesses(new, setup, self.turns, self.requests, ids)
            self.assertIs(selected_pair, new["pairs"][0])
            self.assertEqual(selected, legacy_selection)
            self.assertEqual(list(selected), ids)
            for invalid in ([], ["specbench:1/1"], [ids[0], ids[0]]):
                with self.assertRaisesRegex(ValueError, "unique same-prefix"):
                    select_input_only_witnesses(new, setup, self.turns, self.requests, invalid)
            corrupt = deepcopy(new)
            saved = corrupt["pairs"][0]["output_token_ids"]["ar"]["specbench:1/0"]
            corrupt["pairs"][0]["output_token_ids"]["ar"]["specbench:1/0"] = [99, *saved[1:]]
            with self.assertRaisesRegex(ValueError, "Archived inputs"):
                audit_method_pair(corrupt, setup, self.turns, self.requests)
            with self.assertRaisesRegex(ValueError, "terminal sampled"):
                audit_method_pair(dict(new, status="ok"), setup, self.turns, self.requests)

    def test_fixed_cdf_witness_retains_protocol_in_method_only_worklist(self):
        self.requests = [replace(r, sampling=replace(r.sampling, protocol=FIXED_CDF_PROTOCOL)) for r in self.requests]
        pair = self.capture(spec_bias=1)
        setup = dict(self.setup, temperature=1, sampling_protocol=FIXED_CDF_PROTOCOL)
        report = self.report(pair, status="mismatch")
        report["setup"].update(setup)
        report.update(kind=SINGLE_PASS_KIND, independent_reference_sha256=None, first_rejected_repeat=0,
                      rejected_stage="paired_run", pairs=[dict(pair, independent_hf_match=None, hf_differences=None)])
        rid = self.requests[0].request_id
        with patch("scripts.audit_specbench_drift.FULL_COUNTS", (2, 3)):
            _, selected = select_input_only_witnesses(report, setup, self.turns, self.requests, [rid])
        self.assertEqual(selected[rid]["sample_draw"]["protocol"], FIXED_CDF_PROTOCOL)

    def test_fixed_logits_sampled_transcripts_with_real_followup_and_chunked_prefill(self):
        import torch
        from bench.recurrent.ouro import _prefill_readouts, _readout_batch

        eos = 15

        class Tokenizer:
            chat_template = "specbench-test"

            def apply_chat_template(self, messages, **kwargs):
                if len(messages) == 1:
                    return [1, 2, 3] * 45 if messages[0]["content"] == "first" else [7, 8, 9]
                assert [m["role"] for m in messages] == ["user", "assistant", "user"]
                answer = [int(t) for t in messages[1]["content"].split()]
                return [1, 3, *answer, 14, 2]

            def decode(self, tokens, *, skip_special_tokens, clean_up_tokenization_spaces):
                assert skip_special_tokens and not clean_up_tokenization_spaces
                return " ".join(str(t) for t in tokens if t != eos)

        def logits(prefix, position, *, draft=False):
            values = torch.full((16,), -torch.inf, dtype=torch.bfloat16)
            candidate = sum(prefix) % 9 + 1
            other = candidate + 1
            if draft:
                values[13], values[candidate] = 1., 0.
            elif position >= 4:
                values[eos] = 0.
            else:
                values[candidate], values[other] = 0., 0.
            return values

        class FixedLogits(ChunkOracle):
            supports_position_sampling = True

            def __init__(self, *, perturb=False):
                super().__init__()
                self.draws = {}
                self.perturb = perturb

            def prefill(self, batch):
                if not batch:
                    return {}
                super().prefill(batch)
                for row in batch:
                    request = row.request
                    self.draws[request.request_id] = request.sampling
                return _prefill_readouts(torch.stack([logits(row.request.prompt, 0) for row in batch]), batch)

            def advance(self, batch):
                super().advance(batch)
                lanes = [lane for lane in batch if lane.readout is not None]
                rows = []
                for lane in lanes:
                    rid = lane.key[0]
                    pos = lane.position + 1 - len(self.prompts[rid])
                    target = lane.readout == "target"
                    if lane.sample != (self.draws[rid].draw(pos) if target else None):
                        raise AssertionError("Candidate order changed the RNG stream")
                    values = logits(self.nodes[lane.key][0], pos, draft=not target)
                    if self.perturb and target and rid == "specbench:1/0" and pos == 1:
                        values[12] = 20.
                    rows.append(values)
                return _readout_batch(torch.stack(rows), lanes) if lanes else {}

            def close(self, request_id):
                self.draws.pop(request_id, None)
                super().close(request_id)

        class ScalarAR:
            def generate(self, prompt, *, budget, choose_token, eos_ids):
                output = []
                for position in range(budget):
                    output.append(int(choose_token(logits((*prompt, *output), position)[None], position)))
                    if output[-1] in eos_ids:
                        break
                return {"token_ids": [output]}

        tokenizer, model = Tokenizer(), "ouro-1.4b"
        questions = [(1, "coding", ["first", "followup"]), (2, "qa", ["single"])]
        panel = freeze(questions, {model: tokenizer},
                       {model: dict(manifest_sha256="pinned", chat_template_sha256=digest(tokenizer.chat_template))},
                       versions={})
        with patch("scripts.freeze_specbench_inputs.CATEGORIES", {"coding": (1, 2), "qa": (1, 1)}):
            turns = SpecBenchTurns(questions, panel, model, "pinned", tokenizer, max_new_tokens=8,
                                   context=256, eos_ids=(eos,), temperature=1, seed=41)
        hf = {rid: row for first in turns.requests
              for rid, row in collect_conversation(ScalarAR(), turns, first).items()}
        self.assertEqual({len(row["token_ids"]) for row in hf.values()}, {5})
        self.assertEqual({row["stop"] for row in hf.values()}, {"eos"})
        oracle = FixedLogits()
        runtime = Runtime(oracle, 2, 16)
        common = dict(hf_turns=hf, archive_outputs=True, depth=4, loopfill=dict(nodes=5, indexed=True),
                      history_mode="online", synchronize=lambda: None)
        with patch("scripts.run_specbench_shared.FULL_COUNTS", (2, 3)), \
                patch("scripts.audit_specbench_drift.FULL_COUNTS", (2, 3)):
            for repeat in range(2):
                pair = run_pair(runtime, turns, turns.requests, repeat, **common)
                result = audit_pair(pair, repeat, turns, turns.requests, hf, 2)
                self.assertTrue(result["shared_ar_match"])
                self.assertTrue(result["full_concurrency_observed"])
                self.assertEqual(result["hf_turn_differences"], {"ar": 0, "loopfill": 0})
                self.assertEqual(result["witnesses"], [])
                for arm, packet in pair["arms"].items():
                    self.assertEqual(packet["max_prefill_tokens"], 128)
                    self.assertGreater(packet["prefill_steps"], 2)
                    self.assertEqual(packet["turns"]["specbench:1/1"]["prompt_sha256"],
                                     hf["specbench:1/1"]["prompt_sha256"], arm)
                self.assertFalse(oracle.nodes or oracle.prompts or oracle.draws)
            perturbed = Runtime(FixedLogits(perturb=True), 2, 16)

            def measure(current, turns, requests, arm, **kwargs):
                return measure_arm(perturbed if arm == "loopfill" else current, turns, requests, arm, **kwargs)

            with patch("scripts.run_specbench_shared.measure_arm", side_effect=measure):
                pair = run_pair(runtime, turns, turns.requests, 0, **common)
            result = audit_pair(pair, 0, turns, turns.requests, hf, 2)
            [witness] = result["witnesses"]
            self.assertEqual((witness["comparison"], witness["request_id"], witness["index"], witness["actual"]),
                             ("loopfill_vs_shared_ar", "specbench:1/0", 1, 12))
            self.assertFalse(result["shared_ar_match"])
            self.assertEqual(result["hf_changed_inputs"], {"ar": 0, "loopfill": 1})
        self.assertTrue(oracle.discarded)
