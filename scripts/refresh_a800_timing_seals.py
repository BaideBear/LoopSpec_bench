"""Reaudit a frozen A800 matrix with sealed timing updates and verified replays."""
import argparse
from hashlib import sha256
from itertools import chain
from pathlib import Path

from bench.common import decode_json_bytes, project_path, read_json, write_json
from bench.recurrent.matrix import CONFIG, planned_cells, sha256_file
from scripts.audit_shared_a800 import (
    CELL_FIELDS, OVERALL_FIELDS, PROFILES, _overall_rows, _write_performance_csv, audit,
)


def cell_key(row):
    return tuple(row[field] for field in CELL_FIELDS)


def checked_path(record):
    path = Path(record["path"]).resolve()
    if sha256_file(path) != record["sha256"]:
        raise ValueError(f"Previous artifact digest differs: {path}")
    return path


def refresh(config, assets, previous, timings, output_dir, references, *,
            new_strict=(), new_drift=(), new_evidence=()):
    profile = previous["attention_profile"]
    cells = {cell_key(row): row for row in previous["cells"]}
    if ((previous["kind"], previous["schema_version"], previous["matrix_sha256"]) !=
            ("shared_a800_matrix_coverage", 3, sha256_file(CONFIG))
            or profile not in PROFILES or len(cells) != len(previous["cells"])
            or cells.keys() != {cell_key(row) for row in planned_cells(config)}):
        raise ValueError("Expected a report for the current frozen matrix")
    output_dir.mkdir(parents=True, exist_ok=False)
    replacements, admissions, seen = {}, {}, set()

    def snapshot(source, raw, key, field):
        if source.suffixes[-2:] != [".json", ".gz"]:
            raise ValueError("Live timings must use .json.gz")
        target = output_dir / f"{key[1]}-{key[0]}-d{key[2]}-b{key[3]}.{field}.json.gz"
        target.write_bytes(raw)
        return target

    for source in timings:
        raw = source.read_bytes()
        timing = decode_json_bytes(source, raw)
        key = cell_key(timing["setup"])
        old = cells.get(key)
        if (key in seen or old is None or old["status"] not in ("incomplete", "drift_pending")
                or "pipeline" in old):
            raise ValueError(f"Only one replacement per registered live timing cell is allowed: {key}")
        seen.add(key)
        field = "timing" if "timing" in old else "drift_timing"
        prior = checked_path(old[field])
        if sha256(raw).hexdigest() == old[field]["sha256"]:
            continue
        if old["observed_pairs"] == old["expected_pairs"] and not (
            decode_json_bytes(prior, prior.read_bytes())["status"] == "running" and timing["status"] != "running"
        ):
            raise ValueError(f"All pairs already sealed; only terminal finalization is allowed: {key}")
        destination = snapshot(source, raw, key, field)
        replacements[key] = (destination, prior)

    for proof, source in chain(new_strict, ((None, path) for path in new_drift)):
        raw = source.read_bytes()
        key = cell_key(decode_json_bytes(source, raw)["setup"])
        if key in seen or key not in cells or cells[key]["status"] != "missing":
            raise ValueError(f"New timing requires an unregistered frozen matrix cell: {key}")
        seen.add(key)
        field = "drift_timing" if proof is None else "timing"
        target = snapshot(source, raw, key, field)
        sealed_proof = None
        if proof is not None:
            sealed_proof = target.with_name(target.name.removesuffix(".timing.json.gz") + ".correctness.json")
            sealed_proof.write_bytes(proof.read_bytes())
        admissions[key] = (sealed_proof, target)

    additions, evidence_digests = {}, {}
    for source, replay in new_evidence:
        source, replay = source.resolve(), replay.resolve()
        raw = source.read_bytes()
        key = cell_key(decode_json_bytes(source, raw)["setup"])
        old = cells.get(key)
        if old is None or old["status"] != "drift_pending":
            raise ValueError(f"Replay requires a registered pending drift cell: {key}")
        known = {(Path(row["sealed_timing"]).resolve(), Path(row["replay"]).resolve())
                 for row in old["replay_sources"]}
        sources = additions.setdefault(key, [])
        hashes = evidence_digests.setdefault(key, set())
        receipt = (sha256(raw).hexdigest(), sha256_file(replay))
        if (source, replay) in known or receipt in hashes:
            raise ValueError(f"Duplicate replay for pending drift cell: {key}")
        sources.append((source, replay))
        hashes.add(receipt)

    strict, checks, drift, strict_pipes, drift_pipes = [], [], [], [], []
    guards, drift_guards, check_guards = {}, {}, {}
    for key, old in cells.items():
        if key in admissions:
            proof, source = admissions[key]
            if proof is None:
                drift.append((source, []))
            else:
                strict.append((proof, source))
            continue
        proof = checked_path(old["correctness"]) if "correctness" in old else None
        pipeline = checked_path(old["pipeline"]).parent if "pipeline" in old else None
        source = None
        if "timing" in old or "drift_timing" in old:
            field = "timing" if "timing" in old else "drift_timing"
            prior = checked_path(old[field])
            if key in replacements:
                source, prefix = replacements[key]
            else:
                source = prior
                prefix = checked_path(old["sealed_prefix"]) if (
                    field == "timing" and "sealed_prefix" in old) else None
                if field == "drift_timing" and "sealed_prefix" in old:
                    seal = old["sealed_prefix"]
                    prefix = checked_path(dict(path=seal["path"], sha256=seal["timing_sha256"]))
            if prefix is not None:
                (guards if field == "timing" else drift_guards)[source] = prefix
            if field == "timing":
                if pipeline is not None and (proof, source) != (pipeline / "correctness.json", pipeline / "timing.json.gz"):
                    raise ValueError("Strict pipeline paths differ from pinned artifacts")
                (strict if pipeline is None else strict_pipes).append(
                    (proof, source) if pipeline is None else pipeline)
            else:
                if pipeline is not None and source != pipeline / "drift-timing.json.gz":
                    raise ValueError("Drift pipeline timing differs from pinned artifact")
                replay = [(Path(item["sealed_timing"]), Path(item["replay"])) for item in old["replay_sources"]]
                replay.extend(additions.get(key, ()))
                (drift if pipeline is None else drift_pipes).append((source if pipeline is None else pipeline, replay))
        elif "evidence" in old:
            proof = checked_path(old["evidence"])
            checks.append(proof)
        if "correctness_prefix" in old:
            check_guards[proof] = checked_path(old["correctness_prefix"])

    report = audit(config, assets, strict, references, profile=profile, checks=checks, drift_cells=drift,
                   pipelines=strict_pipes, drift_pipelines=drift_pipes, strict_prefixes=guards,
                   drift_prefixes=drift_guards, check_prefixes=check_guards, include_performance=True)
    rows = report.pop("performance_rows")
    for cell in report["cells"]:
        key = cell_key(cell)
        old = cells[key]
        if key in admissions:
            if cell["status"] == "missing":
                raise ValueError(f"Audit did not register the new timing: {key}")
        elif key in additions:
            prior = {row["witness_id"]: row for row in old["verified_witnesses"]}
            verified = {row["witness_id"]: row for row in cell["verified_witnesses"]}
            if (cell.get("pipeline") != old.get("pipeline")
                    or cell["status"] not in ("drift_pending", "kernel_attributed")
                    or any(verified.get(witness) != row for witness, row in prior.items())):
                raise ValueError(f"Replay refresh changed previously sealed evidence: {key}")
            receipts = {(verified[w]["source_timing_sha256"], verified[w]["replay_sha256"])
                        for w in verified.keys() - prior.keys()}
            if receipts != evidence_digests[key]:
                raise ValueError(f"Every new replay must verify at least one new drift witness: {key}")
        else:
            for name in ("verified_witnesses", "pipeline"):
                if cell.get(name) != old.get(name):
                    raise ValueError(f"Refresh changed previous {name}: {key}")
        if (key not in replacements and key not in admissions and key not in additions
                and cell["status"] != old["status"]):
            raise ValueError(f"Refresh changed an unselected cell: {key}")
    pooled = list(_overall_rows(rows, config["datasets"]))
    report["overall_export"] = _write_performance_csv(output_dir / "overall.csv", pooled, OVERALL_FIELDS)
    write_json(output_dir / "coverage.json", report)
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, required=True)
    cli.add_argument("--previous", type=Path, required=True)
    cli.add_argument("--previous-sha256", required=True)
    cli.add_argument("--timing", type=Path, action="append", default=[])
    cli.add_argument("--new-strict", type=Path, nargs=2, action="append", default=[],
                     metavar=("CORRECTNESS", "TIMING"), help="Seal a first strict timing and its correctness proof")
    cli.add_argument("--new-drift", type=Path, action="append", default=[], metavar="TIMING",
                     help="Seal a first drift-collection timing without granting acceptance")
    cli.add_argument("--new-drift-evidence", type=Path, nargs=2, action="append", default=[],
                     metavar=("SEALED_TIMING", "REPLAY"), help="Add a verified replay for a pending drift cell")
    cli.add_argument("--reference", nargs=2, action="append", default=[], metavar=("MODEL", "HF_JSONL"))
    cli.add_argument("--output-dir", type=project_path, required=True)
    args = cli.parse_args()
    if not (args.timing or args.new_strict or args.new_drift or args.new_drift_evidence):
        cli.error("Provide at least one timing to refresh or register, or a new drift replay")
    try:
        config = read_json(CONFIG)
        previous = args.previous.read_bytes()
        if sha256(previous).hexdigest() != args.previous_sha256:
            raise ValueError("Previous matrix report digest differs")
        references = {model: Path(path).resolve() for model, path in args.reference}
        if len(references) != len(args.reference) or set(references) - config["models"].keys():
            raise ValueError("Use at most one independent reference per configured model")
        report = refresh(config, args.assets, decode_json_bytes(args.previous, previous),
                         args.timing, args.output_dir, references, new_strict=args.new_strict,
                         new_drift=args.new_drift, new_evidence=args.new_drift_evidence)
    except (KeyError, OSError, TypeError, ValueError) as error:
        cli.exit(2, f"A800 seal refresh rejected an artifact: {error}\n")
    print(f"{report['accepted_cells']}/{len(report['cells'])} accepted; {args.output_dir / 'coverage.json'}")


if __name__ == "__main__":
    main()
