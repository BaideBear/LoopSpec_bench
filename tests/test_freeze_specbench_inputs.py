from copy import deepcopy
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest import TestCase

from bench.common import digest
from bench.recurrent.runtime import RequestResult
from scripts.freeze_specbench_inputs import CATEGORIES, SpecBenchTurns, freeze, load_questions, verify_panel


class Tokenizer:
    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, return_dict):
        assert tokenize and add_generation_prompt and not return_dict
        assert len(messages) == 1 and messages[0]["role"] == "user"
        text = messages[0]["content"]
        assert text.startswith("first:")
        return [1, int(text.split(":")[-1]), 2]


class SpecBenchFreezeTests(TestCase):
    def setUp(self):
        questions = []
        for category, (count, turns) in CATEGORIES.items():
            for _ in range(count):
                i = len(questions) + 1
                messages = [f"first:{i}"] + ["second turn"] * (turns - 1)
                questions.append((i, category, messages))
        self.model, self.questions = "ouro-1.4b", questions
        self.panel = freeze(questions, {self.model: Tokenizer()}, {self.model: {"manifest_sha256": "verified"}},
                            versions={"tokenizer": "test"})

    def test_full_cohort_has_one_prompt_per_question_in_source_order(self):
        rows = verify_panel(self.panel, self.model, "verified")
        self.assertEqual(len(rows), 480)
        self.assertEqual([row["request_id"] for row in rows], [f"specbench:{i}/0" for i in range(1, 481)])
        self.assertEqual(sum(row["source_turns"] == 2 for row in rows), 80)
        self.assertEqual(rows[0]["inputs"][self.model]["ids"], [1, 1, 2])

    def test_rejects_wrong_model_modified_tokens_and_duplicate_question(self):
        with self.assertRaisesRegex(ValueError, "different checkpoint"):
            verify_panel(self.panel, self.model, "other")
        for change, message in (
            (lambda r: r[0]["inputs"][self.model]["ids"].append(12), "Invalid canonical input"),
            (lambda r: r[1].update(request_id=r[0]["request_id"]), "question identity"),
        ):
            panel = deepcopy(self.panel)
            change(panel["records"])
            panel["records_sha256"] = digest(panel["records"])
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                verify_panel(panel, self.model, "verified")

    def test_rejects_unpinned_source_before_parsing(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "question.jsonl"
            path.write_text("not the pinned fixture")
            with self.assertRaisesRegex(ValueError, "pinned upstream source"):
                load_questions(path)

    def test_second_turn_uses_this_arm_answer_and_a_distinct_sampler(self):
        class ConversationTokenizer:
            chat_template = "verified-chat"

            def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, return_dict):
                assert tokenize and add_generation_prompt and not return_dict
                self.messages = messages
                return [10, 11, 12, 13]

            def decode(self, tokens, *, skip_special_tokens, clean_up_tokenization_spaces):
                assert skip_special_tokens and not clean_up_tokenization_spaces
                return f"generated {tokens}"

        tokenizer = ConversationTokenizer()
        self.panel["models"][self.model]["chat_template_sha256"] = digest(tokenizer.chat_template)
        turns = SpecBenchTurns(self.questions, self.panel, self.model, "verified", tokenizer,
                               max_new_tokens=4, context=12, eos_ids=(2,), temperature=1, seed=41)
        self.assertEqual(len(turns.next_turn), 80)
        first = turns.requests[0]
        second = turns.followup(first, RequestResult((56, 57, 2), "eos", 2, 2, 0.1, 0.2))
        self.assertEqual(second.request_id, "specbench:1/1")
        self.assertEqual(second.prompt, (10, 11, 12, 13))
        self.assertEqual(second.eos_ids, first.eos_ids)
        self.assertNotEqual(second.sampling.draw(0).uniform, first.sampling.draw(0).uniform)
        self.assertEqual(tokenizer.messages, [
            {"role": "user", "content": "first:1"},
            {"role": "assistant", "content": "generated [56, 57, 2]"},
            {"role": "user", "content": "second turn"},
        ])
        self.assertIsNone(turns.followup(second, RequestResult((4,), "eos", 0, 0, 0.1, 0.1)))
