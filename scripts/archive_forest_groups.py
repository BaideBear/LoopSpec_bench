"""CPU-only, per-group durable backup; never import or modify the GPU runner."""
import argparse
from datetime import datetime, timezone
import fcntl
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import tarfile
import time
import urllib.request


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False).encode()


def read_sealed(path):
    raw = path.read_bytes()
    packet = json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)
    expected = packet.pop("payload_sha256")
    actual = sha(json.dumps(packet, ensure_ascii=False, allow_nan=False,
                            separators=(",", ":")).encode())
    if expected != actual:
        raise ValueError(f"Invalid sealed checkpoint: {path}")
    return packet


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def group_files(root, job, slot):
    out = Path(job["output"])
    out.resolve().relative_to(root.resolve())
    binding = read_sealed(out / "binding.json")
    packet = read_sealed(slot / "complete.json.gz")
    if packet["binding_sha256"] != sha(canonical(binding)):
        raise ValueError("Group belongs to a different binding")
    paths = [root / "launch.json", root / "closure.json",
             root / "repo/results/candidate-plan.json.gz", out / "binding.json"]
    paths += sorted(slot.glob("*.json")) + sorted(slot.glob("*.json.gz"))
    # Completion seals all arms. Include their raw attempt/failure signals too.
    for path in paths:
        if path.is_symlink():
            raise ValueError(f"Refusing symlink: {path}")
    return [(str(path.relative_to(root)), path.read_bytes()) for path in paths]


def archive_bytes(files, identity):
    manifest = dict(kind="forest-group-archive-v1", identity=identity,
                    files=[dict(path=name, bytes=len(raw), sha256=sha(raw))
                           for name, raw in files])
    memory = io.BytesIO()
    with tarfile.open(fileobj=memory, mode="w") as archive:
        for name, raw in [("manifest.json", json.dumps(manifest, indent=2).encode()), *files]:
            info = tarfile.TarInfo(name)
            info.size = len(raw)
            archive.addfile(info, io.BytesIO(raw))
    return gzip.compress(memory.getvalue(), compresslevel=6, mtime=0)


def durable_upload(opener, url, raw):
    with opener.open(urllib.request.Request(url, data=raw, method="PUT"), timeout=45):
        pass
    with opener.open(url, timeout=45) as response:
        recovered = response.read()
    if sha(recovered) != sha(raw):
        raise ValueError("Persistent storage readback checksum differs")


def scan(root, opener=None):
    launch = json.loads((root / "launch.json").read_text())
    directory = root / "archive-per-group"
    directory.mkdir(exist_ok=True)
    opener = opener or urllib.request.build_opener(urllib.request.ProxyHandler({}))
    archived, errors = [], []
    for job in launch["jobs"]:
        for slot in sorted(Path(job["output"]).glob("slot-*/complete.json.gz")):
            identity = dict(run=root.name, key=job["key"], slot=slot.parent.name,
                            batch=job["batch"], execution_source=launch["code_commit"],
                            frozen_plan_sha256=launch["frozen_plan_sha256"])
            name = job["key"] + "-" + slot.parent.name
            receipt_path = directory / (name + ".json")
            try:
                if receipt_path.exists():
                    receipt = json.loads(receipt_path.read_text())
                    if receipt["identity"] != identity or not receipt["readback_verified"]:
                        raise ValueError("Existing receipt identity differs")
                    if sha((directory / receipt["archive"]).read_bytes()) != receipt["sha256"]:
                        raise ValueError("Existing archive changed")
                else:
                    raw = archive_bytes(group_files(root, job, slot.parent), identity)
                    checksum = sha(raw)
                    filename = name + "-" + checksum[:16] + ".tar.gz"
                    target = directory / filename
                    temporary = target.with_suffix(".tmp")
                    temporary.write_bytes(raw)
                    temporary.replace(target)
                    url = launch["backup_prefix"] + root.name + "-" + filename
                    transport = os.environ.get("LOOPSPEC_ARCHIVE_TRANSPORT_PREFIX")
                    transport_url = transport.rstrip("/") + "/" + root.name + "-" + filename if transport else url
                    durable_upload(opener, transport_url, raw)
                    receipt = dict(identity=identity, archive=filename, url=url,
                                   sha256=checksum, bytes=len(raw), readback_verified=True,
                                   verified_at=datetime.now(timezone.utc).isoformat())
                    atomic_json(receipt_path, receipt)
                archived.append(receipt)
            except Exception as error:
                errors.append(dict(identity=identity, error=repr(error)))
    state = json.loads((root / "status.json").read_text())
    catalog = dict(kind="forest-group-backup-catalog-v1", run=root.name,
                   observed_at=datetime.now(timezone.utc).isoformat(),
                   deadline="2026-12-06T14:35:04+08:00", gpu_work_unchanged=True,
                   controller_stage=state["stage"], groups=archived, errors=errors)
    atomic_json(directory / "catalog.json", catalog)
    return catalog


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--interval", type=float, default=15)
    args = parser.parse_args()
    directory = args.root / "archive-per-group"
    directory.mkdir(exist_ok=True)
    with (directory / "watcher.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            try:
                catalog = scan(args.root)
                print(json.dumps(dict(groups=len(catalog["groups"]),
                                      errors=catalog["errors"],
                                      stage=catalog["controller_stage"])), flush=True)
            except Exception as error:
                print(json.dumps(dict(error=repr(error))), flush=True)
            if not args.watch:
                break
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
