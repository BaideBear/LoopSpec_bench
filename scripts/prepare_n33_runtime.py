"""Restore the hash-pinned CPU runtime on n33 and reuse verified existing weights."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import urllib.request


def checksum(path):
    value = sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8*1024*1024):
            value.update(chunk)
    return value.hexdigest()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--endpoint-file", type=Path, required=True)
    cli.add_argument("--existing-model", type=Path, required=True)
    args = cli.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    runtime, compat = root / "runtime", root / "cuda-13.0"
    if runtime.exists() or compat.exists():
        raise ValueError("Preserve any existing runtime/attempt")
    endpoint = args.endpoint_file.read_text().strip().rstrip("/") + "/"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(endpoint + "metadata.json", timeout=60) as response:
        metadata = json.load(response)
    (root / "source-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    def download(name, expected=None):
        path = root / name
        value, size = sha256(), 0
        with opener.open(endpoint + name, timeout=180) as source, path.open("xb") as target:
            while chunk := source.read(8*1024*1024):
                value.update(chunk)
                size += len(chunk)
                target.write(chunk)
        if expected and (size, value.hexdigest()) != expected:
            raise ValueError("Transferred runtime differs from trusted archive")
        return path, dict(bytes=size, sha256=value.hexdigest())

    archive, receipt = download("runtime.tar.gz", (metadata["runtime_bytes"], metadata["runtime_sha256"]))
    runtime.mkdir()
    subprocess.run(["tar", "--keep-old-files", "-xzf", str(archive), "-C", str(runtime)], check=True)
    archive.unlink()
    print("Runtime archive verified and extracted", flush=True)
    archive, compat_receipt = download("compat.tar.gz")
    compat.mkdir()
    subprocess.run(["tar", "--keep-old-files", "-xzf", str(archive), "-C", str(compat)], check=True)
    for name, expected in metadata["compat"].items():
        if checksum(compat / "compat" / name) != expected:
            raise ValueError("CUDA compatibility library differs: " + name)
    archive.unlink()

    python_home = runtime / ".local/share/uv/python/cpython-3.11.14-linux-x86_64-gnu/bin"
    venv = runtime / ".venvs/loopspec"
    original = "/data0/bjh/LoopSpec_bench"
    (venv / "pyvenv.cfg").write_text((venv / "pyvenv.cfg").read_text().replace(
        original + "/.local/share/uv/python/cpython-3.11.14-linux-x86_64-gnu/bin", str(python_home)))
    relocated = []
    for path in (venv / "bin").iterdir():
        if path.is_symlink() and path.name in ("python", "python3", "python3.11"):
            path.unlink()
            path.symlink_to(python_home / "python3.11")
            relocated.append(str(path.relative_to(root)))
        elif path.is_file() and not path.is_symlink():
            raw = path.read_bytes()
            old = ("#!" + original + "/.venvs/loopspec/bin/python").encode()
            if raw.startswith(old):
                path.write_bytes(raw.replace(old, ("#!" + str(venv / "bin/python")).encode(), 1))
                relocated.append(str(path.relative_to(root)))
    for path in (venv / "lib/python3.11/site-packages").glob("*.pth"):
        text = path.read_text()
        if original in text:
            path.write_text(text.replace(original, str(runtime)))
            relocated.append(str(path.relative_to(root)))

    destination = runtime / "models/Huginn-3.5B"
    destination.mkdir(parents=True)
    manifest = metadata["model_manifest"]
    files = []
    for item in manifest["files"]:
        source = args.existing_model / item["path"]
        if not source.is_file() or source.stat().st_size != item["bytes"] or checksum(source) != item["sha256"]:
            raise ValueError("Existing n33 model differs from frozen model: " + item["path"])
        target = destination / item["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(source.resolve())
        files.append(dict(path=item["path"], bytes=item["bytes"], sha256=item["sha256"]))
    (destination / "benchmark_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Existing Huginn model files all verified; no model transfer", flush=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", LD_LIBRARY_PATH=str(compat / "compat"),
               PATH=str(venv / "bin") + ":" + os.environ["PATH"])
    check = "import json,sys;from importlib.metadata import distributions;print(json.dumps(dict(python=sys.version,packages={d.metadata['Name']:d.version for d in distributions()})))"
    observed = json.loads(subprocess.check_output([str(venv / "bin/python"), "-c", check], env=env, text=True))
    source_packages = {k.lower().replace("_", "-"): v for k, v in metadata["packages"].items()}
    actual_packages = {k.lower().replace("_", "-"): v for k, v in observed["packages"].items()}
    differences = {k: (v, actual_packages.get(k)) for k, v in source_packages.items()
                   if actual_packages.get(k) != v}
    if differences:
        raise ValueError("Package versions differ from source: " + json.dumps(differences))
    result = dict(kind="n33-h800-cpu-runtime-preparation", runtime_archive=receipt,
                  compat_archive=compat_receipt, model_files=files, model_transferred=False,
                  laptop_payload_transit=False, source_package_versions_matched=True,
                  observed_environment=observed, relocation_paths=relocated,
                  gpu_executions=0, gpu_holder_started=False, max_actual_inference_gpus=2)
    (root / "preparation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(dict(stage="cpu_ready", model_files=len(files), package_versions_matched=True,
                          gpu_executions=0)), flush=True)


if __name__ == "__main__":
    main()
