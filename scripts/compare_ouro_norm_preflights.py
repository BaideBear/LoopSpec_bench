"""Verify a one-factor Ouro RMSNorm A/B against the archived native AR."""
import argparse
from collections import Counter
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.common import project_path, read_json, write_json
from bench.recurrent.a800_summary import load_cell
from bench.recurrent.acceptance import SCHEMA_VERSION
from bench.recurrent.benchmark import correctness_methods
from bench.recurrent.matrix import CONFIG, sha256_file
from scripts.audit_shared_a800 import A800, PREFLIGHT, _profile, _verified_checks


NORM = "ouro_checkpoint_rmsnorm_sha256"
OVERLAY = frozenset({"benchmark.py", "sglang_ouro.py"})


def _without(setup, *fields):
    return {key: value for key, value in setup.items() if key not in fields}


def compare_runs(archive, control, candidate):
    a, b, c = (run["setup"] for run in (archive, control, candidate))
    if (NORM in a or NORM in b or not isinstance(c.get(NORM), str) or len(c[NORM]) != 64
            or any(ch not in "0123456789abcdef" for ch in c[NORM])
            or b != _without(c, NORM)
            or _without(a, "git_commit", "code_sha256") != _without(b, "git_commit", "code_sha256")):
        raise ValueError("Expected the same GPU, runtime, cohort and arena with only the norm switch changed")
    before, after = a["code_sha256"], b["code_sha256"]
    changed = {key for key in before.keys() | after.keys() if before.get(key) != after.get(key)}
    if changed != OVERLAY:
        raise ValueError(f"The experimental overlay changed unexpected execution sources: {sorted(changed)}")
    changes, requests, datasets = [], Counter(), {}
    for old, baseline, trial in zip(archive["cases"], control["cases"], candidate["cases"], strict=True):
        samples = baseline["samples"]
        ar = "ar"
        if old["arms"][ar] != baseline["arms"][ar]:
            raise ValueError(f"Control did not reproduce archived AR for {samples[0]}")
        for sample, b_row, c_row in zip(samples, baseline["arms"][ar]["requests"],
                                        trial["arms"][ar]["requests"], strict=True):
            left, right = (row["first_hf_ar_difference"] for row in (b_row, c_row))
            if left is None:
                status = "both_exact" if right is None else "introduced"
            elif right is None:
                status = "recovered"
            else:
                status = "both_differ"
            dataset = sample.split(":", 1)[0]
            counts = datasets.setdefault(dataset, Counter())
            requests[status] += 1
            counts[status] += 1
            if left is not None or right is not None:
                changes.append(dict(sample=sample, request_id=b_row["request_id"], status=status,
                                    control=left, candidate=right, same_first_difference=left == right,
                                    same_output=b_row["output_sha256"] == c_row["output_sha256"]))
    return dict(changed_source_files=sorted(changed), archived_control_reproduced=True,
                passed_cases={name: run["passed_cases_by_arm"]["ar"]
                              for name, run in (("control", control), ("candidate", candidate))},
                requests=dict(requests), requests_by_dataset={k: dict(v) for k, v in datasets.items()},
                disagreements=changes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("assets", "reference", "archive", "control", "candidate"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--output", required=True, type=project_path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output")
    config = read_json(CONFIG)
    paths = {key: getattr(args, key) for key in ("archive", "control", "candidate")}
    runs = {key: read_json(path) for key, path in paths.items()}
    try:
        for run in runs.values():
            setup = run["setup"]
            if (run["kind"] != PREFLIGHT or run["schema_version"] != SCHEMA_VERSION
                    or run["status"] not in ("ok", "mismatch") or setup["mode"] != "ar_preflight"
                    or setup["workload"] != "independent" or setup["gpu"] != A800
                    or _profile(setup) != "native-packloop" or not setup["model"].startswith("ouro-")
                    or setup["methods"] != [] or setup["planned_methods"] != correctness_methods(
                        config["speculative_methods"]
                    )):
                raise ValueError("Expected terminal native A800 independent Ouro AR preflights")
            cases, records = load_cell(config, dict(setup, repeats=config["repeats"]), args.assets,
                                       args.reference, ar_preflight=True)
            _verified_checks(run, setup, cases, records)
        report = compare_runs(**runs)
    except (KeyError, TypeError, ValueError) as error:
        parser.exit(2, f"AR A/B rejected: {error}\n")
    write_json(args.output, dict(schema="ouro-norm-ar-ab-v1", diagnostic_only=True,
                                input_sha256={key: sha256_file(path) for key, path in paths.items()},
                                **report))
    print(report["passed_cases"], report["requests"], flush=True)


if __name__ == "__main__":
    main()
