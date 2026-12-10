from copy import deepcopy
from unittest import TestCase

from bench.common import digest
from bench.recurrent.runtime import Request
from bench.recurrent.sampling import PositionSampling
from scripts.replay_specbench_hf_sampling import replay_cases, replay_turn, select_case_ids


class Turns:
    def followup(self, request, result):
        if request.request_id == "first":
            return sampled("second", (*request.prompt, *result.tokens))


def sampled(rid, prompt):
    return Request(rid, prompt, 3, sampling=PositionSampling(1, 1234, rid))


class SpecBenchHFReplayTests(TestCase):
    def setUp(self):
        self.requests = [sampled("first", (7,)), sampled("other", (8,))]
        self.turns = Turns()
        self.hf = dict(setup={"model": "ouro-1.4b", "temperature": 1.0},
                       turns={"first": {"token_ids": [8, 9]}, "second": {"token_ids": [1, 2]},
                              "other": {"token_ids": [4]}})
        self.diff = dict(first=dict(input_differs=False, first_token_difference=dict(index=1, actual=3, expected=9)),
                         second=dict(input_differs=True, first_token_difference=None))
        self.shared = dict(schema_version=1, status="mismatch", kind="specbench_shared_continuous_pair",
                           independent_reference_sha256="hf", setup=dict(self.hf["setup"], batch=2),
                           pairs=[dict(full_concurrency_observed=True, independent_hf_match=False,
                                       hf_differences=dict(ar=self.diff))])

    def plan(self, shared=None):
        return replay_cases(self.shared if shared is None else shared, self.hf, "hf", self.turns, self.requests, 0)

    def test_only_same_input_turns_are_selected_and_followups_use_the_hf_answer(self):
        first, = self.plan()
        self.assertEqual(first[:4], (self.requests[0], (8, 9), 3, digest((7, 8))))
        self.diff["second"] = dict(input_differs=False, first_token_difference=dict(index=0, actual=0, expected=1))
        _, second = self.plan()
        self.assertEqual(second[:4], (sampled("second", (7, 8, 9)), (1,), 0, digest((7, 8, 9))))

    def test_preflight_requires_matching_actual_prefix_and_draw(self):
        draw = self.requests[0].sampling.draw(1)
        trace = dict(index=1, prefix_sha256=digest((7, 8)), hf_token=9,
                     sample=dict(token=3, temperature=draw.temperature, uniform=draw.uniform))
        shared = dict(self.shared, kind="specbench_shared_ar_preflight", full_concurrency_observed=True,
                      hf_differences=self.diff, first_sample_disagreements={"first": trace})
        self.assertEqual(self.plan(shared)[0][-1], trace)
        wrong = deepcopy(shared)
        wrong["first_sample_disagreements"]["first"]["prefix_sha256"] = "other"
        with self.assertRaisesRegex(ValueError, "verified prefix or draw"):
            self.plan(wrong)
        wrong = dict(shared, independent_reference_sha256="other")
        with self.assertRaisesRegex(ValueError, "same frozen replay"):
            self.plan(wrong)

    def test_only_verified_case_ids_can_filter_gpu_replay(self):
        cases = self.plan()
        self.assertEqual(select_case_ids(cases, ["first"]), cases)
        for ids in (["second"], ["first", "first"]):
            with self.assertRaisesRegex(ValueError, "verified same-prefix"):
                select_case_ids(cases, ids)

    def test_replay_compares_two_samplers_on_the_same_logits_and_refuses_prefix_drift(self):
        import torch

        class FakeHF:
            def __init__(self, winners):
                self.winners = winners

            def generate(self, prompt, *, budget, choose_token, eos_ids):
                tokens = []
                for pos in range(budget):
                    row = torch.full((1, 10), -80., dtype=torch.bfloat16)
                    row[0, self.winners[pos]] = 3.
                    tokens.append(int(choose_token(row, pos)))
                return {"token_ids": [tokens]}

        case, = self.plan()
        record = replay_turn(FakeHF((8, 9)), case, 2)
        self.assertEqual(record["prefix_sha256"], digest((7, 8)))
        self.assertEqual(record["hf_logits_intervals"]["hf_token"]["token"], 9)
        self.assertEqual(record["hf_logits_intervals"]["shared_token"]["token"], 3)
        self.assertEqual({k: v["token"] for k, v in record["shared_sampler_on_replicated_hf_logits"].items()},
                         {"1": 9, "2": 9})
        with self.assertRaisesRegex(ValueError, "output 0"):
            replay_turn(FakeHF((7, 9)), case, 2)
