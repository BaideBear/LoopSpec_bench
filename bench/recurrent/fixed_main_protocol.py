"""Compare measurement semantics while allowing checkpoint-only runner changes."""
import ast
from functools import cache
from hashlib import sha256
import subprocess

from bench.common import ROOT, digest

RUNNER = "scripts/run_h800_fixed_main.py"
ORCHESTRATION = "bench/recurrent/fixed_main_evaluation.py"


@cache
def source_bytes(commit, path):
    return subprocess.check_output(["git", "-C", str(ROOT), "show", commit + ":" + path])


def function(tree, name):
    found = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
             and node.name == name]
    if len(found) != 1:
        raise ValueError("Missing unique measurement function " + name)
    return found[0]


def assignment(node, name):
    return isinstance(node, ast.Assign) and any(
        any(isinstance(item, ast.Name) and item.id == name for item in ast.walk(target))
        for target in node.targets)


def protocol_signature(commit, read_source=None):
    read_source = read_source or source_bytes
    tree = ast.parse(read_source(commit, RUNNER))
    worker = function(tree, "worker")
    pieces = {name: ast.dump(function(worker, name), include_attributes=False)
              for name in ("configure", "measure")}
    for name in ("opts", "executor"):
        nodes = [node for node in worker.body if assignment(node, name)]
        if len(nodes) != 1:
            raise ValueError("Missing measurement loader assignment " + name)
        pieces[name] = ast.dump(nodes[0], include_attributes=False)
    warm_index = next((i for i, node in enumerate(worker.body) if assignment(node, "warm")), None)
    if warm_index is None or len(worker.body[warm_index:warm_index + 3]) != 3:
        raise ValueError("Missing warmup protocol")
    pieces["warmup"] = [ast.dump(node, include_attributes=False)
                        for node in worker.body[warm_index:warm_index + 3]]
    for path, names in {
        "scripts/run_forest_mixed64.py": ("load_executor", "configure_execution", "memory_fraction", "arm_options"),
        "scripts/probe_forest.py": ("canonical_free_slot_placement",),
    }.items():
        imported = ast.parse(read_source(commit, path))
        for name in names:
            pieces[path + ":" + name] = ast.dump(function(imported, name), include_attributes=False)
    return digest(pieces)


def verify_measurement_protocol(old, new):
    for binding in (old, new):
        if RUNNER not in binding["sources"]:
            raise ValueError("Carried measurement lacks a runner source fingerprint")
        actual = sha256(source_bytes(binding["code_commit"], RUNNER)).hexdigest()
        if actual != binding["sources"][RUNNER]:
            raise ValueError("Carried runner file differs from its committed source")
    old_signature = protocol_signature(old["code_commit"])
    if old_signature != protocol_signature(new["code_commit"]):
        raise ValueError("Carried measurement changes loader, warmup or timing protocol")
    return old_signature
