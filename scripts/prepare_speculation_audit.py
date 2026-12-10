"""Copy pinned native backends locally and add CPU counters only.

The original submodules and model kernels remain untouched. Audit copies are
diagnostic runs and must not replace the published latency measurements.
"""
import hashlib
import argparse
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.common import UPSTREAM, digest, git_revision, project_path, write_json


def replace_once(source, old, new):
    assert source.count(old) == 1, (old, source.count(old))
    return source.replace(old, new, 1)


def prepare(name, original, method, output_root):
    destination = output_root / name
    if destination.exists():
        raise FileExistsError(f"Do not overwrite an existing audit backend: {destination}")
    shutil.copytree(original / "sglang_recurrent", destination / "sglang_recurrent",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    source_hashes = {str(p.relative_to(original)): hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in (original / "sglang_recurrent").rglob("*.py")}
    package = destination / "sglang_recurrent"
    path = package / "loopspec/executor.py"
    text = path.read_text()
    text = replace_once(text, '    "second_rejections",\n)', '''    "second_rejections",
    "audit_q1_readouts",
    "audit_q2_readouts",
    "audit_q2_proposals",
    "audit_q1_branch_starts",
    "audit_q2_branch_starts",
    "audit_q2_full_comparisons",
    "audit_q2_full_mismatches",
    "audit_q2_mismatches_when_x1_failed",
)''')
    text = replace_once(text, '        if endpoint_kind == "final":\n', '''        if endpoint_kind == "q1":
            self.metrics["audit_q1_readouts"] += 1
        elif endpoint_kind == "q2":
            self.metrics["audit_q2_readouts"] += 1
            self.metrics["audit_q2_proposals"] += int(outcome.proposed)
            lane._audit_q2_prediction = outcome.prediction

        if endpoint_kind == "final" and hasattr(lane, "_audit_q2_prediction"):
            second_mismatch = outcome.prediction != lane._audit_q2_prediction
            self.metrics["audit_q2_full_comparisons"] += 1
            self.metrics["audit_q2_full_mismatches"] += int(second_mismatch)
            self.metrics["audit_q2_mismatches_when_x1_failed"] += int(second_mismatch and outcome.first_rejected)

        if endpoint_kind == "final":
''')
    text = replace_once(text, '        self.metrics["pre_rows"] += len(cycle.pre_rows)\n', '''        self.metrics["pre_rows"] += len(cycle.pre_rows)
        for row in cycle.pre_rows:
            origin = lanes[row].origin_stage
            if origin == self.schedule.proposal_stage:
                self.metrics["audit_q1_branch_starts"] += 1
            if self.schedule.second_stage is not None and origin == self.schedule.second_stage:
                self.metrics["audit_q2_branch_starts"] += 1
''')
    path.write_text(text)
    if method == "loopspec":
        path = package / "server/metrics.py"
        text = replace_once(path.read_text(), '    if loopspec_stats is not None:\n',
                            '    if loopspec_stats is not None:\n        metrics.update(loopspec_stats)\n')
        path.write_text(text)
    else:
        path = package / "loopspec/chain_pipeline.py"
        text = path.read_text()
        text = replace_once(text, '    serialized_frontiers = 0\n', '''    serialized_frontiers = 0
    verification_comparisons = 0
    verification_mismatches = 0
    compared_blocks = 0
    mismatched_blocks = 0
''')
        text = replace_once(text, '            mismatch = False\n', '''            mismatch = False
            event_comparisons = 0
''')
        text = replace_once(text, '                    mismatch = result.prediction != group.lanes[offset + 1].token\n', '''                    mismatch = result.prediction != group.lanes[offset + 1].token
                    event_comparisons += 1
                    verification_comparisons += 1
                    verification_mismatches += int(mismatch)
''')
        text = replace_once(text, '            hist[str(accepted)] = hist.get(str(accepted), 0) + 1\n', '''            compared_blocks += int(event_comparisons > 0)
            mismatched_blocks += int(mismatch)
            hist[str(accepted)] = hist.get(str(accepted), 0) + 1
''')
        text = replace_once(text, '    executor.metrics.update(chain_acceptance_histogram=hist,\n', '''    executor.metrics.update(audit_chain_token_comparisons=verification_comparisons,
                            audit_chain_token_mismatches=verification_mismatches,
                            audit_chain_compared_blocks=compared_blocks,
                            audit_chain_mismatched_blocks=mismatched_blocks,
                            chain_acceptance_histogram=hist,
''')
        path.write_text(text)
    patched_hashes = {str(p.relative_to(destination)): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in package.rglob("*.py")}
    write_json(destination / "audit_manifest.json", {
        "native_commit": git_revision(UPSTREAM[method]), "native_files": source_hashes,
        "patched_files": patched_hashes, "instrumentation_sha256": digest(patched_hashes),
        "changes": "Integer CPU counters only; unchanged GPU computations, policy and branch selection",
    })
    print(name, digest(patched_hashes), flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=project_path,default=ROOT/"local/speculation_audit_backends")
    parser.add_argument("--only",choices=["all","loopspec","copyloop"],default="all")
    args=parser.parse_args()
    if args.only in ("all","loopspec"):
        prepare("loopspec", UPSTREAM["loopspec"], "loopspec", args.root)
    if args.only in ("all","copyloop"):
        for model in ("ouro14", "ouro26"):
            prepare("copyloop_" + model, UPSTREAM["copyloop"] / "src/copyloop/_backends" / model, "copyloop", args.root)
