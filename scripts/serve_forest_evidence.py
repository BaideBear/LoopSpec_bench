"""CPU-only durable evidence spool on n32, independent of the expiring GPU host.

Only compact archive bytes are accepted. Keep the private token outside Git.
Use the same per-group uploader's transport override; publish a permanent n32
SSH location in new experiment receipts, never the bearer HTTP endpoint.
"""
import argparse
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import tempfile
import threading

MAX_ARCHIVE = 64 * 1024 * 1024


class Spool:
    def __init__(self, root, quota):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.quota = quota
        self.lock = threading.Lock()

    def path(self, name):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*\.tar\.gz", name):
            raise ValueError("Archive basename required")
        path = self.root / name
        if path.is_symlink():
            raise ValueError("Refuse a symlink in the evidence spool")
        return path

    def store(self, name, raw):
        target = self.path(name)
        if not 0 < len(raw) <= MAX_ARCHIVE:
            raise ValueError("Only compact nonempty archives are accepted")
        with self.lock:
            if target.exists():
                if target.read_bytes() != raw:
                    raise FileExistsError("An immutable archive already has different bytes")
                return False
            used = sum(p.stat().st_size for p in self.root.glob("*.tar.gz"))
            if used + len(raw) > self.quota:
                raise ValueError("Evidence spool quota reached")
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(dir=self.root, prefix=".upload-", delete=False) as stream:
                    temporary = Path(stream.name)
                    stream.write(raw)
                    stream.flush()
                    os.fsync(stream.fileno())
                temporary.replace(target)
                directory = os.open(str(self.root), os.O_DIRECTORY)
                try:
                    os.fsync(directory)
                finally:
                    os.close(directory)
            finally:
                if temporary is not None and temporary.exists():
                    temporary.unlink()
        return True


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", required=True, type=Path)
    cli.add_argument("--token-file", required=True, type=Path)
    cli.add_argument("--bind", default="210.28.134.32")
    cli.add_argument("--port", type=int, default=49217)
    cli.add_argument("--quota-mib", type=int, default=256)
    args = cli.parse_args()
    token = args.token_file.read_text().strip()
    if len(token) < 32 or args.token_file.stat().st_mode & 0o077:
        raise ValueError("Use a private unpredictable token")
    spool = Spool(args.root, args.quota_mib * 1024 * 1024)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def route(self):
            prefix = "/" + token + "/"
            return self.path[len(prefix):] if self.path.startswith(prefix) else None

        def do_GET(self):
            route = self.route()
            if route == "health":
                raw = json.dumps(dict(ready=True, independent_of_a800=True,
                                      quota_bytes=spool.quota)).encode()
            elif route and route.startswith("archives/"):
                try:
                    raw = spool.path(route[9:]).read_bytes()
                except (ValueError, OSError):
                    self.send_error(404)
                    return
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("ETag", sha256(raw).hexdigest())
            self.end_headers()
            self.wfile.write(raw)

        def do_PUT(self):
            route = self.route()
            try:
                length = int(self.headers.get("Content-Length", "-1"))
                if not route or not route.startswith("archives/") or not 0 < length <= MAX_ARCHIVE:
                    raise ValueError("Invalid compact archive request")
                raw = self.rfile.read(length)
                if len(raw) != length:
                    raise ValueError("Incomplete request body")
                spool.store(route[9:], raw)
            except FileExistsError:
                self.send_error(409)
                return
            except (ValueError, OSError):
                self.send_error(400)
                return
            self.send_response(204)
            self.end_headers()

    print(json.dumps(dict(stage="ready", bind=args.bind, port=args.port,
                          independent_of_a800=True, gpu_executions=0)), flush=True)
    ThreadingHTTPServer((args.bind, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
