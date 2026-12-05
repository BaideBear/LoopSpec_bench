"""Publish verified small evidence archives to main from a dedicated checkout."""
import argparse
from datetime import datetime, timezone
import fcntl
import io
import json
from pathlib import Path, PurePosixPath
import shlex
import subprocess
import tarfile
import time

from scripts.archive_forest_groups import atomic_json, sha


def validate_archive(raw, receipt):
    if sha(raw) != receipt["sha256"] or len(raw) != receipt["bytes"]:
        raise ValueError("Copied archive checksum/size differs")
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as archive:
        members = archive.getmembers()
        names = [m.name for m in members]
        if len(names) != len(set(names)):
            raise ValueError("Duplicate archive member")
        for member in members:
            path = PurePosixPath(member.name)
            if not member.isfile() or path.is_absolute() or ".." in path.parts:
                raise ValueError("Unsafe archive member")
        manifest = json.load(archive.extractfile("manifest.json"))
        if manifest["identity"] != receipt["identity"]:
            raise ValueError("Archive identity differs")
        if set(names) != {"manifest.json", *(f["path"] for f in manifest["files"])}:
            raise ValueError("Archive member manifest differs")
        for item in manifest["files"]:
            data = archive.extractfile(item["path"]).read()
            if sha(data) != item["sha256"] or len(data) != item["bytes"]:
                raise ValueError("Archive member checksum differs")
    return manifest


def command(argv, cwd=None, **kwargs):
    return subprocess.run(argv, cwd=cwd, check=True, capture_output=True,
                          timeout=60, **kwargs).stdout


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--checkout", required=True, type=Path)
    parser.add_argument("--state", required=True, type=Path)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--interval", type=float, default=15)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    ssh = ["ssh", "-S", cfg["ssh_control"], "-o", "BatchMode=yes",
           "-o", "ConnectTimeout=10", "-p", str(cfg["port"]), cfg["host"]]
    args.state.mkdir(parents=True, exist_ok=True)
    journal_path = args.state / "published.json"
    with (args.state / "publisher.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            try:
                # Accept newly prepared experiment roots without losing the
                # already verified publication journal or repeating timings.
                refreshed = json.loads(args.config.read_text())
                if any(refreshed[k] != cfg[k] for k in
                       ("host", "port", "ssh_control", "repository", "branch")):
                    raise ValueError("Changing the publication endpoint requires a new reviewed session")
                cfg = refreshed
                journal = json.loads(journal_path.read_text()) if journal_path.exists() else {}
                for run in cfg["runs"]:
                    remote = run["remote_root"] + "/archive-per-group/"
                    catalog = json.loads(command(ssh + ["cat " + shlex.quote(remote + "catalog.json")]))
                    for receipt in catalog["groups"]:
                        identity = receipt["identity"]
                        key = identity["run"] + "/" + identity["key"] + "/" + identity["slot"]
                        if key in journal:
                            if journal[key]["sha256"] != receipt["sha256"]:
                                raise ValueError("Published identity changed")
                            continue
                        filename = receipt["archive"]
                        if Path(filename).name != filename:
                            raise ValueError("Invalid archive filename")
                        raw = command(ssh + ["cat " + shlex.quote(remote + filename)])
                        validate_archive(raw, receipt)
                        # Private checkout only. Retry nonforce pushes after replaying the
                        # same immutable files on the latest main, preserving other work.
                        for attempt in range(4):
                            command(["git", "fetch", "origin", "main"], args.checkout)
                            command(["git", "checkout", "--detach", "origin/main"], args.checkout)
                            target = args.checkout / run["repository_path"] / "group-archives"
                            target.mkdir(parents=True, exist_ok=True)
                            content = {target / filename: raw,
                                       target / (identity["key"] + "-" + identity["slot"] + ".json"):
                                           (json.dumps(receipt, indent=2) + "\n").encode()}
                            for path, data in content.items():
                                if path.exists() and path.read_bytes() != data:
                                    raise ValueError("Refusing to overwrite published evidence")
                                path.write_bytes(data)
                            command(["git", "add", "--", *map(str, content)], args.checkout)
                            changed = command(["git", "diff", "--cached", "--name-only"], args.checkout)
                            if changed:
                                command(["git", "commit", "-m", "results: archive " + key], args.checkout)
                            commit = command(["git", "rev-parse", "HEAD"], args.checkout).decode().strip()
                            try:
                                command(["git", "push", "origin", "HEAD:main"], args.checkout)
                                remote_sha = command(["git", "ls-remote", "origin", "refs/heads/main"],
                                                     args.checkout).decode().split()[0]
                                command(["git", "fetch", "origin", "main"], args.checkout)
                                command(["git", "merge-base", "--is-ancestor", commit, "origin/main"],
                                        args.checkout)
                                break
                            except subprocess.CalledProcessError:
                                if attempt == 3:
                                    raise
                        journal[key] = dict(sha256=receipt["sha256"], commit=commit,
                                            observed_main=remote_sha,
                                            verified_at=datetime.now(timezone.utc).isoformat())
                        atomic_json(journal_path, journal)
                        print(json.dumps(dict(published=key, commit=commit)), flush=True)
                    # Acknowledge only commits confirmed reachable on remote main.
                    ack = dict(run=run["remote_root"], publications=journal,
                               verified_at=datetime.now(timezone.utc).isoformat())
                    remote_code = ("import json,sys; from pathlib import Path; "
                                   "p=Path(" + repr(remote + "github-publication.json") + "); "
                                   "t=p.with_suffix('.tmp'); t.write_text(sys.stdin.read()); t.replace(p)")
                    command(ssh + ["python3 -c " + shlex.quote(remote_code)],
                            input=(json.dumps(ack, indent=2) + "\n").encode())
                atomic_json(args.state / "health.json",
                            dict(status="ok", published_groups=len(journal),
                                 updated=datetime.now(timezone.utc).isoformat()))
            except Exception as error:
                atomic_json(args.state / "health.json",
                            dict(status="error", error=repr(error),
                                 updated=datetime.now(timezone.utc).isoformat()))
                print(json.dumps(dict(error=repr(error))), flush=True)
                if not args.watch:
                    raise
            if not args.watch:
                break
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
