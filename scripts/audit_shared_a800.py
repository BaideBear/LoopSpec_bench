"""Revalidate formal A800 cell artifacts and report frozen matrix coverage."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.common import project_path, read_json, write_json
from bench.recurrent.a800_summary import load_cell, require_formal_timing, summarize_cell
from bench.recurrent.matrix import CONFIG, planned_cells, sha256_file


PROFILES = ("native-packloop", "unified-decode", "default")
CELL_FIELDS = ("workload", "model", "draft", "batch")
A800 = "NVIDIA A800-SXM4-80GB"


def _key(setup):
    if type(setup["draft"]) is not int or type(setup["batch"]) is not int:
        raise ValueError("Cell draft and batch must be integers")
    return tuple(setup[k] for k in CELL_FIELDS)


def _profile(setup):
    native, unified = (setup.get(k, False) for k in ("native_packloop_attention", "unified_decode_attention"))
    if type(native) is not bool or type(unified) is not bool or native and unified:
        raise ValueError("Invalid attention profile")
    return "native-packloop" if native else "unified-decode" if unified else "default"


def _load_artifacts(proof_path, timing_path):
    proof_bytes, timing_bytes = (path.read_bytes() for path in (proof_path, timing_path))
    proof_sha, timing_sha = (sha256(data).hexdigest() for data in (proof_bytes, timing_bytes))
    timing, proof = (json.loads(data) for data in (timing_bytes, proof_bytes))
    return timing, proof, proof_sha, timing_sha


def audit(config, assets, bundles, references, *, profile):
    planned = {_key(cell): dict(cell, status="missing") for cell in planned_cells(config)}
    model_signatures = {}
    for proof_path, timing_path in bundles:
        timing, proof, proof_sha, timing_sha = _load_artifacts(proof_path, timing_path)
        setup = require_formal_timing(timing, proof_sha)
        key = _key(setup)
        if key not in planned or planned[key]["status"] != "missing":
            raise ValueError(f"Unknown or duplicate frozen matrix cell: {key}")
        if _profile(setup) != profile:
            raise ValueError(f"{key}: attention profile differs from {profile}")
        if setup["gpu"] != A800:
            raise ValueError(f"{key}: timing artifact was not produced on an {A800}")
        workload, model, _, _ = key
        reference = references.get(model) if workload == "independent" else None
        cases, records = load_cell(config, setup, assets, reference)
        summary = summarize_cell(
            timing, proof, proof_sha, cases, records, config["speculative_methods"], config["datasets"],
        )
        signature = tuple(setup.get(name) for name in (
            "model_manifest_sha256", "backend_manifest_sha256", "dtype", "deterministic", "runtime",
            "ouro_checkpoint_rmsnorm_sha256",
        ))
        if model_signatures.setdefault(model, signature) != signature:
            raise ValueError(f"{key}: model checkpoint, runtime versions, or arithmetic differs across cells")
        planned[key].update(
            status=summary["status"], expected_pairs=summary["expected_pairs"],
            observed_pairs=summary["observed_pairs"], strict_pairs=summary["strict_pairs"],
            gpu_uuid=setup["gpu_uuid"], commit=setup["git_commit"],
            correctness=dict(path=str(proof_path), sha256=proof_sha),
            timing=dict(path=str(timing_path), sha256=timing_sha),
        )
    counts = Counter(cell["status"] for cell in planned.values())
    return dict(schema_version=1, kind="shared_a800_matrix_coverage", matrix_sha256=sha256_file(CONFIG),
                attention_profile=profile, status="ok" if counts["ok"] == len(planned) else "incomplete",
                counts={state: counts[state] for state in ("ok", "incomplete", "mismatch", "missing")},
                cells=list(planned.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--profile", required=True, choices=PROFILES)
    parser.add_argument("--cell", action="append", nargs=2, metavar=("CORRECTNESS", "TIMING"), default=[])
    parser.add_argument("--reference", action="append", nargs=2, metavar=("MODEL", "HF_JSONL"), default=[])
    parser.add_argument("--output", type=project_path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new matrix audit output")
    config = read_json(CONFIG)
    reference_paths = {model: Path(path).resolve() for model, path in args.reference}
    if len(reference_paths) != len(args.reference) or set(reference_paths) - config["models"].keys():
        parser.error("Use at most one independent reference per configured model")
    bundles = [(Path(proof).resolve(), Path(timing).resolve()) for proof, timing in args.cell]
    try:
        report = audit(config, args.assets, bundles, reference_paths, profile=args.profile)
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(2, f"Matrix audit rejected an artifact: {error}\n")
    write_json(args.output, report)
    print(f"{report['status']}: {report['counts']['ok']}/{len(report['cells'])} complete strict cells")
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
