"""Prepare pinned native MFH on CPU without modifying the active GPU checkout."""
from datetime import datetime, timezone
from hashlib import sha256
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

SOURCE = "061b91dde835416da085ddc0276d058e33dd818f"
UPSTREAM = "d0b01f7386d3b1856845f5ab41798783db2c27cf"
ROOT = Path("/root/gs/huginn-mfh-native-qualifier-" + SOURCE[:7])
FORMAL = Path("/root/gs/huginn-protected64-independent-88d3015")
PYTHON = "/root/gs/LoopSpec_runtime/.venvs/loopspec/bin/python"


def call(argv, *, cwd=None, env=None):
    subprocess.run(argv, cwd=cwd, env=env, check=True)


def main():
    if Path(sys.executable).resolve() != Path(PYTHON).resolve():
        raise ValueError("Use the existing Python3.11 benchmark runtime")
    receipt = ROOT / "preparation.json"
    if receipt.exists() or (ROOT / "repo").exists():
        raise ValueError("Preserve existing preparation; choose an explicitly reviewed recovery")
    inputs = json.loads((ROOT / "preparation-inputs.json").read_text())
    for name, checksum in inputs["files"].items():
        if Path(name).name != name or sha256((ROOT / name).read_bytes()).hexdigest() != checksum:
            raise ValueError("Preparation source transfer checksum differs")
    repo = ROOT / "repo"
    # A read-only shared clone reuses existing source objects, never weights.
    call(["git", "clone", "--shared", "--no-checkout", str(FORMAL / "repo"), str(repo)])
    call(["git", "-C", str(repo), "fetch", str(ROOT / "main.bundle"), "HEAD"])
    call(["git", "-C", str(repo), "checkout", "--detach", SOURCE])
    upstream = repo / "third_party/loopahead"
    with tarfile.open(ROOT / "upstream.tar.gz") as archive:
        archive.extractall(upstream, filter="data")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", XDG_CACHE_HOME="/root/gs/LoopSpec_runtime/cache",
               LD_LIBRARY_PATH="/usr/local/cuda-13.0/compat",
               PYTHONPATH=str(repo / "tests") + ":" + str(repo) + ":" + str(upstream))
    call([PYTHON, "-c", "from bench.recurrent.mfh_native import source_identity; "
          "import json; print(json.dumps(source_identity()))"], cwd=repo, env=env)
    build_code = """
from setuptools import Extension, setup
setup(ext_modules=[Extension('loopahead._automaton',
    sources=[CPP_SOURCE], include_dirs=[INCLUDE_DIRECTORY], language='c++',
    extra_compile_args=['-std=c++17', '-O2'])],
    script_args=['build_ext', '--inplace', '--build-temp', BUILD_DIRECTORY])
""".replace("CPP_SOURCE", repr(str(ROOT / "_automaton.cpp"))).replace(
        "INCLUDE_DIRECTORY", repr(str(upstream / "loopahead/csrc"))).replace(
        "BUILD_DIRECTORY", repr(str(ROOT / "build")))
    call([PYTHON, "-c", build_code], cwd=upstream, env=env)
    # These are the author's unmodified delayed-FINAL reward unit tests.
    call([PYTHON, "-m", "unittest", "discover", "-s", str(upstream / "tests"),
          "-p", "test_final_tree_admission.py", "-v"], cwd=repo, env=env)
    call([PYTHON, "-m", "unittest", "test_mfh_native_qualification", "-v"],
         cwd=repo, env=env)
    automaton_check = """
import json, torch
from loopahead.engine.draft_tree import load_automaton, CandidateMemory, DraftTree
automaton=load_automaton()(1000)
memory=CandidateMemory(automaton, [1,2,3,4,2,3,5,6], 4)
memory.prepare_history_match((1,2,3))
assert (3,4) in [tuple(p) for p in automaton.retrieve(3,8,True).candidates]
memory.prepare_history_match((1,2,3,5))
assert automaton.retrieve(5,8,True).candidates==[[5]]
memory.prepare_history_match((1,2,3,5),rebuild_links=True)
assert (5,6) in [tuple(p) for p in automaton.retrieve(5,8,True).candidates]
assert memory.history_rebuilds==1
empty=CandidateMemory(load_automaton()(1000), list(range(20)), 4,
    history_span=8, history_enabled=False)
empty.commit(tuple(range(20)), (20,), 20)
tree=DraftTree.from_buffer(empty.retrieve_history((18,19,20),8,True),20)
assert tree.tokens==(20,) and empty.history_retrieval_calls==0
assert torch.cuda.device_count()==0 and not torch.cuda.is_initialized()
print(json.dumps(dict(native_extension_imported=True,upstream_automaton_checks=2,
                     cuda_initialized=False)))
"""
    call([PYTHON, "-c", automaton_check], cwd=repo, env=env)
    call([PYTHON, "-m", "scripts.run_mfh_native_qualifier", "--assets",
          "/root/gs/LoopSpec_runtime", "--cohort",
          "/root/gs/LoopSpec_runtime/data/loopspec_bench/cohort.json",
          "--formal-root", str(FORMAL), "--gpu-uuid",
          "GPU-58be08bf-a633-ff91-026d-3b66305e451e", "--output",
          str(repo / "results/mfh-native"), "--input-only"], cwd=repo, env=env)
    extensions = sorted(upstream.glob("loopahead/_automaton*.so"))
    if len(extensions) != 1:
        raise ValueError("Require exactly one native CPython extension")
    versions = json.loads(subprocess.check_output([PYTHON, "-c",
        "import importlib.metadata,json; print(json.dumps({p:importlib.metadata.version(p) "
        "for p in ('torch','sglang','transformers','setuptools')}))"], env=env))
    result = dict(status="cpu_ready", observed_at=datetime.now(timezone.utc).isoformat(),
                  execution_source=SOURCE, upstream_source=UPSTREAM, versions=versions,
                  inputs=inputs, extension=str(extensions[0]),
                  extension_sha256=sha256(extensions[0].read_bytes()).hexdigest(),
                  generated_cpp_sha256=sha256((ROOT / "_automaton.cpp").read_bytes()).hexdigest(),
                  source_only_transfer=True, existing_environment_unchanged=True,
                  gpu_executions=0, gpu_initialized=False,
                  next_step="Wait for formal64 completion, then guarded native B1 qualification")
    receipt.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
