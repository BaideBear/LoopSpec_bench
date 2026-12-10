from io import StringIO
import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock, patch

from scripts.specbench_tokenizer import ChatTokenizerClient, serve


class SpecBenchTokenizerTests(TestCase):
    def test_chat_and_answer_use_exact_frozen_options(self):
        messages = [{"role": "assistant", "content": "two lines\n\u03bb"}]
        tokens = [23, 5, 6]
        tokenizer = Mock(chat_template="test-template", eos_token_id=5)
        tokenizer.apply_chat_template.return_value = tokens
        tokenizer.decode.return_value = messages[0]["content"]
        identity = {"transformers": "frozen", "tokenizers": "fixed"}
        requests, responses = StringIO(), StringIO()
        requests.write(json.dumps(("chat", messages)) + "\n" + json.dumps(("answer", tokens)) + "\n")
        requests.seek(0)
        with patch("scripts.specbench_tokenizer.load_tokenizer", return_value=(tokenizer, identity)):
            serve(Path("/test/model"), requests, responses)
        tokenizer.apply_chat_template.assert_called_once_with(
            messages, tokenize=True, add_generation_prompt=True, return_dict=False,
        )
        tokenizer.decode.assert_called_once_with(tokens, skip_special_tokens=True,
                                                 clean_up_tokenization_spaces=False)

        responses.seek(0)
        sent = StringIO()
        client = ChatTokenizerClient(responses, sent)
        self.assertEqual((client.identity, client.chat_template, client.eos_token_id), (identity, "test-template", 5))
        self.assertEqual(client.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                    return_dict=False), tokens)
        self.assertEqual(client.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False),
                         messages[0]["content"])
        self.assertEqual([json.loads(line) for line in sent.getvalue().splitlines()],
                         [["chat", messages], ["answer", tokens]])

    def test_rejects_wrong_options_and_worker_eof(self):
        client = ChatTokenizerClient(StringIO('{"tokenizer_runtime":{},"chat_template":"tpl","eos_token_id":1}\n'),
                                     StringIO())
        with self.assertRaisesRegex(ValueError, "Unexpected SpecBench"):
            client.decode([1], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        with self.assertRaisesRegex(ValueError, "exited before returning"):
            client.decode([1], skip_special_tokens=True, clean_up_tokenization_spaces=False)
