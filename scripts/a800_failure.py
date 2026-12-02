"""Recognize explicit benchmark memory errors without inferring OOM."""
import re


RANK_PREFIX = r"(?:\[rank[0-9]+\]: )?"
EXCEPTION_LINE = re.compile(rf"^{RANK_PREFIX}(?P<exception>[\w.]+(?:Error|Exception): .*)")
CUDA_OOM = re.compile(
    r"^(?:torch(?:\.cuda)?\.OutOfMemoryError|OutOfMemoryError|RuntimeError): "
    r"(?:CUDA out of memory\b|CUDA error: out of memory\b)", re.IGNORECASE,
)


def memory_failure(line):
    exception = EXCEPTION_LINE.match(line)
    if exception is None:
        return None
    message = exception["exception"]
    if CUDA_OOM.match(message):
        return dict(kind="cuda_oom", signal=line[:1024])
    if message.startswith(("ValueError: Compact Huginn KV pool needs ",
                           "ValueError: SGLang KV pool is too small:",
                           "ValueError: Ouro KV arena exhausted:")):
        return dict(kind="kv_capacity_rejected", signal=line[:1024])
    return None
