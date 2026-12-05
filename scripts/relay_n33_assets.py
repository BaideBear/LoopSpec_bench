"""Bounded n32 relay for the existing trusted runtime and compact n33 results.

Run on n32. Model/environment bytes go directly between cluster hosts.
The request token is read from a mode-0600 file, never written into the repository.
"""
import argparse
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import shlex
import subprocess

STORAGE = "http://10.0.255.254:4918/Storage(default)/MyData/LoopSpec_bench_20261203/backups/"
RUNTIME_BYTES = 4549667381
RUNTIME_SHA = "9df6ac036afd6426b5a1534e5841fc294c60a78e033e8f05eebf1f84d551809d"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--control", required=True)
    cli.add_argument("--token-file", type=Path, required=True)
    cli.add_argument("--bind", required=True)
    cli.add_argument("--port", type=int, required=True)
    args = cli.parse_args()
    token = args.token_file.read_text().strip()
    if len(token) < 32 or args.token_file.stat().st_mode & 0o077:
        raise ValueError("Use a private, unpredictable relay token")
    ssh = ["ssh", "-S", args.control, "-o", "BatchMode=yes", "-o", "ConnectTimeout=8",
           "-p22384", "root@210.28.133.13"]

    def remote(command, **kwargs):
        return subprocess.run(ssh + [command], capture_output=True, check=True,
                              timeout=180, **kwargs).stdout

    code = """
import hashlib,json
from pathlib import Path
from importlib.metadata import distributions
r=Path('/root/gs/LoopSpec_runtime')
c=Path('/usr/local/cuda-13.0/compat')
print(json.dumps(dict(runtime_bytes=4549667381,
 runtime_sha256='9df6ac036afd6426b5a1534e5841fc294c60a78e033e8f05eebf1f84d551809d',
 model_manifest=json.loads((r/'models/Huginn-3.5B/benchmark_manifest.json').read_text()),
 packages={d.metadata['Name']:d.version for d in distributions()},
 compat={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
         for p in c.iterdir() if p.is_file()})))
"""
    metadata = remote("/root/gs/LoopSpec_runtime/.venvs/loopspec/bin/python -c " + shlex.quote(code))
    record = json.loads(metadata)
    if (record["runtime_bytes"], record["runtime_sha256"]) != (RUNTIME_BYTES, RUNTIME_SHA):
        raise ValueError("Unexpected runtime source")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass  # Do not leak the bearer path into a generic HTTP log.

        def route(self):
            prefix = "/" + token + "/"
            return self.path[len(prefix):] if self.path.startswith(prefix) else None

        def do_GET(self):
            route = self.route()
            if route == "metadata.json":
                self.send_response(200)
                self.send_header("Content-Length", str(len(metadata)))
                self.end_headers()
                self.wfile.write(metadata)
                return
            if route == "runtime.tar.gz":
                command = "curl --noproxy '*' --connect-timeout 10 --max-time 1800 --fail --silent --show-error " + shlex.quote(STORAGE + "runtime-and-inputs.tar.gz")
                size = RUNTIME_BYTES
            elif route == "compat.tar.gz":
                command = "tar -czf - -C /usr/local/cuda-13.0 compat"
                size = None
            elif route and re.fullmatch(r"archives/[a-zA-Z0-9._-]+", route):
                command = "curl --noproxy '*' --connect-timeout 10 --max-time 180 --fail --silent --show-error " + shlex.quote(STORAGE + "n33-h800/" + route[9:])
                size = None
            else:
                self.send_error(404)
                return
            worker = subprocess.Popen(ssh + [command], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            try:
                self.send_response(200)
                if size is not None:
                    self.send_header("Content-Length", str(size))
                self.end_headers()
                while True:
                    chunk = worker.stdout.read(4 * 1024 * 1024)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                if worker.wait() != 0:
                    print(json.dumps(dict(route=route, source_failed=True)), flush=True)
            finally:
                if worker.poll() is None:
                    worker.terminate()
                worker.wait()

        def do_PUT(self):
            route = self.route()
            length = int(self.headers.get("Content-Length", "-1"))
            if not route or not re.fullmatch(r"archives/[a-zA-Z0-9._-]+", route) or not 0 <= length <= 64*1024*1024:
                self.send_error(400)
                return
            payload = self.rfile.read(length)
            if len(payload) != length:
                self.send_error(400)
                return
            target = STORAGE + "n33-h800/" + route[9:]
            # The destination is a fixed account store and a restricted basename.
            command = "curl --noproxy '*' --connect-timeout 10 --max-time 180 --fail --silent --show-error -T - " + shlex.quote(target)
            try:
                remote(command, input=payload)
                recovered = remote("curl --noproxy '*' --connect-timeout 10 --max-time 180 --fail --silent --show-error " + shlex.quote(target))
                if sha256(recovered).digest() != sha256(payload).digest():
                    raise ValueError("Source storage readback differs")
            except Exception:
                self.send_error(502)
                return
            self.send_response(204)
            self.end_headers()

    print(json.dumps(dict(stage="ready", bind=args.bind, port=args.port,
                          runtime_sha256=RUNTIME_SHA, laptop_payload_transit=False)), flush=True)
    ThreadingHTTPServer((args.bind, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
