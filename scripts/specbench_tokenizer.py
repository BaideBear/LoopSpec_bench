"""Run SpecBench chat tokenization in the frozen tokenizer environment."""
import argparse
from contextlib import contextmanager, redirect_stdout
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys

from bench.common import ROOT


def load_tokenizer(model):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True, local_files_only=True)
    identity = {pkg: version(pkg) for pkg in ("transformers", "tokenizers")}
    return tokenizer, identity


def _write(stream, packet):
    print(json.dumps(packet, ensure_ascii=False), file=stream, flush=True)


def serve(model, source, sink):
    with redirect_stdout(sys.stderr):
        tokenizer, identity = load_tokenizer(model)
    _write(sink, dict(tokenizer_runtime=identity, chat_template=tokenizer.chat_template,
                      eos_token_id=tokenizer.eos_token_id))
    for line in source:
        op, value = json.loads(line)
        with redirect_stdout(sys.stderr):
            if op == "chat":
                result = tokenizer.apply_chat_template(
                    value, tokenize=True, add_generation_prompt=True, return_dict=False,
                )
            elif op == "answer":
                result = tokenizer.decode(value, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            else:
                raise ValueError(f"Unknown tokenizer operation: {op}")
        _write(sink, {"result": result})


class ChatTokenizerClient:
    def __init__(self, source, sink):
        self._source, self._sink = source, sink
        handshake = self._receive()
        self.identity = handshake["tokenizer_runtime"]
        self.chat_template = handshake["chat_template"]
        self.eos_token_id = handshake["eos_token_id"]

    def _receive(self):
        line = self._source.readline()
        if not line:
            raise ValueError("The frozen tokenizer process exited before returning a response")
        return json.loads(line)

    def _request(self, op, value):
        _write(self._sink, (op, value))
        return self._receive()["result"]

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, return_dict):
        if (tokenize, add_generation_prompt, return_dict) != (True, True, False):
            raise ValueError("Unexpected SpecBench chat tokenization options")
        return self._request("chat", messages)

    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        if (skip_special_tokens, clean_up_tokenization_spaces) != (True, False):
            raise ValueError("Unexpected SpecBench answer decoding options")
        return self._request("answer", ids)


@contextmanager
def tokenizer_process(python, model):
    command = [str(python), "-u", "-m", "scripts.specbench_tokenizer", str(model)]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", PYTHONIOENCODING="utf-8",
               TOKENIZERS_PARALLELISM="false")
    with subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          encoding="utf-8", bufsize=1) as child:
        client = ChatTokenizerClient(child.stdout, child.stdin)
        yield client, client.identity
        child.stdin.close()
        if child.wait():
            raise ValueError("The frozen tokenizer process did not exit cleanly")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    serve(args.model, sys.stdin, sys.stdout)


if __name__ == "__main__":
    main()
