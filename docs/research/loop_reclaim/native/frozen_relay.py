"""Retrieve the exact scheduling module used for trials 53 to 56."""
from hashlib import sha256
from pathlib import Path
import subprocess


def source_at_56(base,name):
    b=(base/name).read_bytes()
    if name!="relay.py":
        return b
    digest="98edcc4f8e59bd934792d63f7b7b52e6918abdd7ea9886eaed5438f8b594f497"
    if sha256(b).hexdigest()!=digest:
        copy=Path("source_86f3352e")/name
        b=copy.read_bytes() if copy.exists() else subprocess.check_output(
            ["git","-C",str(base),"show","86f3352e:docs/research/loop_reclaim/native/relay.py"])
    assert sha256(b).hexdigest()==digest
    return b
