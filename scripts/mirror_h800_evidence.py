"""Mirror immutable H800 group archives to n32 without using the A800 relay."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import time
import urllib.request


def scan(root):
    endpoint = (root / "archive-endpoint-independent").read_text().strip().rstrip("/")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    destination = root / "evidence" / "independent-n32-mirror.json"
    previous = json.loads(destination.read_text()) if destination.exists() else {}
    saved = {entry["name"]: entry for entry in previous.get("archives", [])}
    for path in sorted((root / "archive-per-group").glob("*.tar.gz")):
        raw = path.read_bytes()
        checksum = sha256(raw).hexdigest()
        if path.name in saved:
            if saved[path.name]["sha256"] != checksum:
                raise ValueError("Previously mirrored archive changed")
            continue
        url = endpoint + "/archives/" + path.name
        with opener.open(urllib.request.Request(url, data=raw, method="PUT"), timeout=30):
            pass
        with opener.open(url, timeout=30) as response:
            if response.read() != raw:
                raise ValueError("Independent spool readback mismatch")
        saved[path.name] = dict(name=path.name, bytes=len(raw), sha256=checksum,
                                readback_match=True)
    record = dict(kind="independent-h800-evidence-mirror",
                  time=datetime.now(timezone.utc).isoformat(), archives=list(saved.values()),
                  count=len(saved), bytes=sum(entry["bytes"] for entry in saved.values()),
                  backup_prefix="ssh://gx@n32/home/gx/gs/loopspec-h800-evidence-20261206/archives/",
                  gpu_executions=0, independent_of_a800=True,
                  original_receipts_preserved=True)
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2) + "\n")
    temporary.replace(destination)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    while True:
        try:
            record = scan(args.root)
            print(json.dumps(dict(count=record["count"], bytes=record["bytes"],
                                  independent_of_a800=True)), flush=True)
            if not args.watch or record["count"] >= 64:
                return
        except Exception as error:
            # Do not print transport exceptions: their text may contain a bearer URL.
            print(json.dumps(dict(stage="mirror_retry", error_type=type(error).__name__)),
                  flush=True)
            if not args.watch:
                raise RuntimeError("Independent mirror failed; private URL withheld") from None
        time.sleep(15)


if __name__ == "__main__":
    main()
