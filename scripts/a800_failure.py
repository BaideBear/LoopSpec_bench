"""Recognize explicit benchmark memory errors without inferring OOM."""
import re


EXCEPTION_LINE = re.compile(r"^[\w.]+(?:Error|Exception): ")
CUDA_OOM = re.compile(
    r"^(?:torch(?:\.cuda)?\.OutOfMemoryError|OutOfMemoryError|RuntimeError): "
    r"(?:CUDA out of memory\b|CUDA error: out of memory\b)", re.IGNORECASE,
)


def memory_failure(line):
    if CUDA_OOM.match(line):
        return dict(kind="cuda_oom", signal=line[:1024])
    if line.startswith(("ValueError: Compact Huginn KV pool needs ",
                        "ValueError: SGLang KV pool is too small:")):
        return dict(kind="kv_capacity_rejected", signal=line[:1024])
    return None
