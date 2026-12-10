"""Add CPU-only diagnostic counters to the verified Huginn backend copies."""
import hashlib
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.common import ROOT, read_json, write_json
from scripts.prepare_speculation_audit import prepare


def main():
    target = ROOT / "local/speculation_huginn_humaneval"
    for method in ("loopspec", "copyloop"):
        source = ROOT / "local/huginn_backends" / method
        manifest = read_json(source / "benchmark_backend_manifest.json")
        for filename, checksum in manifest["files_sha256"].items():
            assert hashlib.sha256((source / filename).read_bytes()).hexdigest() == checksum
        prepare(method, source, method, target)
        path = target / method / "audit_manifest.json"
        instrumented = read_json(path)
        instrumented["source_benchmark_backend_manifest"] = manifest
        write_json(path, instrumented)


if __name__ == "__main__":
    main()
