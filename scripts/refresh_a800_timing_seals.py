"""Reaudit a frozen A800 matrix with sealed timing updates and verified replays."""
import argparse
from hashlib import sha256
from itertools import chain
from pathlib import Path

from bench.common import decode_json_bytes, digest, project_path, read_json, write_json
from bench.recurrent.acceptance import SCHEMA_VERSION, require_passing_header
from bench.recurrent.matrix import CONFIG, planned_cells, sha256_file
from scripts.audit_shared_a800 import (
    CELL_FIELDS, OVERALL_FIELDS, PREFLIGHT, PROFILES, _execution_source, _overall_rows, _pipeline_seal,
    _verify_drift_pipeline, _write_performance_csv, audit,
)


def cell_key(row):
    return tuple(row[field] for field in CELL_FIELDS)


def checked_path(record):
    path = Path(record["path"]).resolve()
    if sha256_file(path) != record["sha256"]:
        raise ValueError(f"Previous artifact digest differs: {path}")
    return path


def verify_preflight_promotion(preflight, correctness):
    """Link the original AR-only pass to the new full-method correctness proof."""
    require_passing_header(correctness)
    left, right = preflight["setup"], correctness["setup"]
    if ((preflight["kind"], preflight["schema_version"], preflight["status"], left["mode"], left["methods"])
            != (PREFLIGHT, SCHEMA_VERSION, "ok", "ar_preflight", [])
            or left["planned_methods"] != right["methods"]):
        raise ValueError("Promotion requires a completed AR preflight for the same planned methods")
    # The AR-only run has no PackLoop controller and can use an equivalent
    # evaluation commit, but the AR execution sources must still match.
    excluded = {"mode", "methods", "git_commit", "code_sha256"}
    before = {k: v for k, v in left.items() if k not in excluded | {"planned_methods"}}
    after = {k: v for k, v in right.items() if k not in excluded | {"packloop_adaptive"}}
    if digest(before) != digest(after) or _execution_source(left) != _execution_source(right):
        raise ValueError("AR preflight setup differs from full correctness")
    old, new = preflight["cases"], correctness["cases"]
    if (not old or len(old) != len(new) or preflight["passed_cases_by_arm"] != {"ar": len(old)}
            or any(a["samples"] != b["samples"] or a["arms"]["ar"]["requests"] != b["arms"]["ar"]["requests"]
                   for a, b in zip(old, new, strict=True))):
        raise ValueError("AR preflight request evidence differs from full correctness")


def refresh(config, assets, previous, timings, output_dir, references, *,
            new_strict=(), new_drift=(), new_evidence=(), new_ar_passed=(), promote_ar_passed=(),
            finalize_strict=(), finalize_drift=(), new_strict_pipelines=()):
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

    preflights = {}
    for source in new_ar_passed:
        if source.suffix != ".json":
            raise ValueError("AR preflight evidence must use .json")
        raw = source.read_bytes()
        proof = decode_json_bytes(source, raw)
        key = cell_key(proof["setup"])
        if (key in seen or key not in cells or cells[key]["status"] != "missing"
                or proof["kind"] != PREFLIGHT or proof["status"] != "ok"):
            raise ValueError(f"New AR pass requires a completed preflight for an unregistered frozen cell: {key}")
        seen.add(key)
        target = output_dir / f"{key[1]}-{key[0]}-d{key[2]}-b{key[3]}.preflight.json"
        target.write_bytes(raw)
        preflights[key] = target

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

    promotions = {}
    registrations = chain(((p, t, "missing") for p, t in new_strict),
                          ((None, t, "missing") for t in new_drift),
                          ((p, t, "ar_passed") for p, t in promote_ar_passed))
    for proof, source, prior_status in registrations:
        raw = source.read_bytes()
        key = cell_key(decode_json_bytes(source, raw)["setup"])
        if key in seen or key not in cells or cells[key]["status"] != prior_status:
            requirement = "an unregistered" if prior_status == "missing" else "an AR-passed"
            raise ValueError(f"New timing requires {requirement} frozen matrix cell: {key}")
        seen.add(key)
        field = "drift_timing" if proof is None else "timing"
        target = snapshot(source, raw, key, field)
        sealed_proof = None
        if proof is not None:
            sealed_proof = target.with_name(target.name.removesuffix(".timing.json.gz") + ".correctness.json")
            sealed_proof.write_bytes(proof.read_bytes())
        if prior_status == "ar_passed":
            preflight = cells[key]["evidence"]
            verify_preflight_promotion(read_json(checked_path(preflight)), read_json(sealed_proof))
            promotions[key] = preflight
        admissions[key] = (sealed_proof, target)

    finalized = {}
    for directory, is_new in chain(((d, False) for d in finalize_strict),
                                   ((d, True) for d in new_strict_pipelines)):
        directory = directory.resolve()
        seal = _pipeline_seal(directory)
        proof, source = (seal["paths"][name] for name in ("correctness", "timing"))
        raw = source.read_bytes()
        timing = decode_json_bytes(source, raw)
        key = cell_key(timing["setup"])
        old = cells.get(key)
        if is_new:
            if key in seen or old is None or old["status"] != "missing":
                raise ValueError(f"New strict pipeline requires one unregistered frozen cell: {key}")
        elif (key in seen or old is None or old["status"] != "incomplete" or "pipeline" in old
              or "timing" not in old or "correctness" not in old):
            raise ValueError(f"Strict pipeline finalization requires one registered incomplete strict cell: {key}")
        seen.add(key)
        if timing["status"] != "ok" or sha256(raw).hexdigest() != seal["hashes"]["timing"]:
            raise ValueError(f"Strict pipeline finalization requires its sealed terminal timing: {key}")
        if not is_new:
            old_proof = checked_path(old["correctness"])
            if not (sha256_file(proof) == seal["hashes"]["correctness"] == old["correctness"]["sha256"]):
                raise ValueError(f"Terminal pipeline changed the registered correctness proof: {old_proof}")
        finalized[key] = (directory, seal)

    finalized_drift = {}
    for directory in finalize_drift:
        directory = directory.resolve()
        source = directory / "drift-timing.json.gz"
        raw = source.read_bytes()
        timing = decode_json_bytes(source, raw)
        key = cell_key(timing["setup"])
        old = cells.get(key)
        if (key in seen or old is None or old["status"] not in ("drift_pending", "kernel_attributed")
                or "pipeline" in old or "drift_timing" not in old):
            raise ValueError(f"Drift pipeline finalization requires one registered unbound drift cell: {key}")
        seen.add(key)
        timing_sha = sha256(raw).hexdigest()
        prior = old["drift_timing"]
        if source.resolve() == Path(prior["path"]).resolve() and timing_sha != prior["sha256"]:
            raise ValueError(f"The registered timing was overwritten; use its immutable snapshot: {key}")
        seal = _verify_drift_pipeline(directory, timing["setup"], timing["status"], timing_sha)
        finalized_drift[key] = (directory, seal, timing_sha)

    additions, evidence_digests = {}, {}
    for source, replay in new_evidence:
        source, replay = source.resolve(), replay.resolve()
        raw = source.read_bytes()
        key = cell_key(decode_json_bytes(source, raw)["setup"])
        old = cells.get(key)
        if old is None or old["status"] != "drift_pending":
            raise ValueError(f"Replay requires a registered pending drift cell: {key}")
        if key in finalized_drift:
            raise ValueError(f"Finalize the drift pipeline before appending replays for the same cell: {key}")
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
        if key in preflights:
            checks.append(preflights[key])
            continue
        if key in admissions:
            proof, source = admissions[key]
            if proof is None:
                drift.append((source, []))
            else:
                strict.append((proof, source))
            continue
        proof = checked_path(old["correctness"]) if "correctness" in old else None
        pipeline = checked_path(old["pipeline"]).parent if "pipeline" in old else None
        if key in finalized:
            pipeline, seal = finalized[key]
            proof, source = (seal["paths"][name] for name in ("correctness", "timing"))
            strict_pipes.append(pipeline)
            if "timing" in old:
                guards[source] = checked_path(old["timing"])
            if "correctness_prefix" in old:
                check_guards[proof] = checked_path(old["correctness_prefix"])
            continue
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
                if key in finalized_drift:
                    pipeline, _, _ = finalized_drift[key]
                    source = pipeline / "drift-timing.json.gz"
                    if prior != source.resolve():
                        prefix = prior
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
        if key in finalized:
            _, seal = finalized[key]
            proof_sha, timing_sha, summary_sha = (seal["hashes"][name] for name in ("correctness", "timing", "summary"))
            if (cell["status"] != "ok" or cell["correctness"]["sha256"] != proof_sha
                    or cell["timing"]["sha256"] != timing_sha or cell["pipeline"]["sha256"] != seal["sha256"]
                    or cell["pipeline"]["summary_sha256"] != summary_sha
                    or cell.get("sealed_prefix", {}).get("sha256") != old.get("timing", {}).get("sha256")):
                raise ValueError(f"Strict pipeline changed during finalization or failed acceptance: {key}")
        elif key in finalized_drift:
            directory, seal, timing_sha = finalized_drift[key]
            prior = old["drift_timing"]
            source = directory / "drift-timing.json.gz"
            expected_prefix = (prior["sha256"] if source.resolve() != Path(prior["path"]).resolve()
                               else old.get("sealed_prefix", {}).get("timing_sha256"))
            if (cell["status"] not in ("drift_pending", "kernel_attributed")
                    or old["status"] == "kernel_attributed" and cell["status"] != "kernel_attributed"
                    or cell["observed_pairs"] != cell["expected_pairs"]
                    or cell["drift_timing"]["sha256"] != timing_sha or cell["pipeline"] != seal
                    or cell.get("sealed_prefix", {}).get("timing_sha256") != expected_prefix
                    or cell["replay_sources"] != old["replay_sources"]
                    or cell["verified_witnesses"] != old["verified_witnesses"]):
                raise ValueError(f"Drift pipeline changed during finalization or lost previously sealed evidence: {key}")
        elif key in preflights:
            if cell["status"] != "ar_passed":
                raise ValueError(f"Audit did not verify the new AR preflight: {key}")
        elif key in admissions:
            if cell["status"] == "missing":
                raise ValueError(f"Audit did not register the new timing: {key}")
            if key in promotions:
                cell["ar_preflight"] = promotions[key]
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
        if (not any(key in changes for changes in (replacements, admissions, additions, finalized,
                                                  finalized_drift, preflights))
                and cell["status"] != old["status"]):
            raise ValueError(f"Refresh changed an unselected cell: {key}")
        if "ar_preflight" in old:
            checked_path(old["ar_preflight"])
            cell["ar_preflight"] = old["ar_preflight"]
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
    cli.add_argument("--finalize-strict-pipeline", type=Path, action="append", default=[], metavar="DIRECTORY",
                     help="Finalize a registered incomplete strict cell with its terminal pipeline receipt")
    cli.add_argument("--new-strict-pipeline", type=Path, action="append", default=[], metavar="DIRECTORY",
                     help="Admit an unregistered completed strict cell with its terminal pipeline receipt")
    cli.add_argument("--finalize-drift-pipeline", type=Path, action="append", default=[], metavar="DIRECTORY",
                     help="Bind a registered drift cell to its terminal pipeline receipt without waiving attribution")
    cli.add_argument("--new-strict", type=Path, nargs=2, action="append", default=[],
                     metavar=("CORRECTNESS", "TIMING"), help="Seal a first strict timing and its correctness proof")
    cli.add_argument("--new-drift", type=Path, action="append", default=[], metavar="TIMING",
                     help="Seal a first drift-collection timing without granting acceptance")
    cli.add_argument("--new-ar-passed", type=Path, action="append", default=[], metavar="PREFLIGHT",
                     help="Seal a completed AR preflight for a new cell without granting acceptance")
    cli.add_argument("--promote-ar-passed", type=Path, nargs=2, action="append", default=[],
                     metavar=("CORRECTNESS", "TIMING"), help="Seal strict timing following a verified AR preflight")
    cli.add_argument("--new-drift-evidence", type=Path, nargs=2, action="append", default=[],
                     metavar=("SEALED_TIMING", "REPLAY"), help="Add a verified replay for a pending drift cell")
    cli.add_argument("--reference", nargs=2, action="append", default=[], metavar=("MODEL", "HF_JSONL"))
    cli.add_argument("--output-dir", type=project_path, required=True)
    args = cli.parse_args()
    if not (args.timing or args.new_strict or args.new_drift or args.new_ar_passed or args.new_drift_evidence
            or args.promote_ar_passed or args.finalize_strict_pipeline or args.finalize_drift_pipeline
            or args.new_strict_pipeline):
        cli.error("Provide a timing, terminal pipeline, AR preflight, or new drift replay")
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
                         new_drift=args.new_drift, new_evidence=args.new_drift_evidence,
                         new_ar_passed=args.new_ar_passed,
                         promote_ar_passed=args.promote_ar_passed, finalize_strict=args.finalize_strict_pipeline,
                         finalize_drift=args.finalize_drift_pipeline, new_strict_pipelines=args.new_strict_pipeline)
    except (KeyError, OSError, TypeError, ValueError) as error:
        cli.exit(2, f"A800 seal refresh rejected an artifact: {error}\n")
    print(f"{report['accepted_cells']}/{len(report['cells'])} accepted; {args.output_dir / 'coverage.json'}")


if __name__ == "__main__":
    main()
