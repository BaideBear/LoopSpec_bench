"""Run ON the destination cluster to restore hash-pinned, trusted migration archives.

Uses the destination's HTTP storage directly, never the local workstation or
the FUSE write cache. Requires empty runtime/model destinations and enough RAM
for the largest archive in addition to the extracted environment and models.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, default=Path("/dev/shm"))
    args = parser.parse_args()
    records = {r["name"]: r for r in json.loads(args.manifest.read_text())["files"]}
    names = ("runtime-and-inputs.tar.gz", "Ouro-1.4B.tar.gz", "Ouro-2.6B.tar.gz", "Huginn-3.5B.tar.gz")
    if any(name not in records for name in (*names, "cohort.json")):
        raise ValueError("Incomplete trusted backup manifest")
    if args.runtime.resolve() == args.models.resolve():
        raise ValueError("Runtime and model destinations must differ")
    for root in (args.runtime, args.models):
        if root.exists() and any(root.iterdir()):
            raise ValueError(f"Refusing to overwrite nonempty destination: {root}")
        root.mkdir(parents=True, exist_ok=True)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    # Hash before extraction; only this process's temporary directory is removed.
    with tempfile.TemporaryDirectory(prefix="loopspec-restore-", dir=args.scratch) as scratch:
        for name in (*names, "cohort.json"):
            expected = records[name]
            archive = Path(scratch) / name
            checksum, size = hashlib.sha256(), 0
            with opener.open(args.base_url.rstrip("/") + "/" + name, timeout=120) as source, archive.open("xb") as target:
                while data := source.read(8 * 1024 * 1024):
                    checksum.update(data)
                    size += len(data)
                    target.write(data)
            if (size, checksum.hexdigest()) != (expected["bytes"], expected["sha256"]):
                raise ValueError(f"Persistent archive checksum differs: {name}")
            if name == "cohort.json":
                destination = args.runtime / "data/loopspec_bench/cohort.json"
                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.open("rb") as source, destination.open("xb") as target:
                    shutil.copyfileobj(source, target)
            else:
                destination = args.runtime if name == names[0] else args.models
                subprocess.run(["tar", "--keep-old-files", "-xzf", str(archive), "-C", str(destination)], check=True)
            archive.unlink()
            print(f"Restored and verified: {name}", flush=True)
    (args.runtime / "models").symlink_to(args.models.resolve(), target_is_directory=True)
    print("Assets restored. Check original-path symlink, pinned source checkouts and GPU compatibility before use.")


if __name__ == "__main__":
    main()
