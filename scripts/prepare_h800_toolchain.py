"""Build and CPU-qualify a private CUDA 13.0 compiler without changing the venv."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import urllib.request
import zipfile


PACKAGES = {
    "nvidia-cuda-nvcc": ("13.0.88", "56fe502eb77625a12f25172caa3cdddb4e4c8ba2c8c17dba44b164761b380f03"),
    "nvidia-cuda-crt": ("13.0.88", "2c8043c7c9e02492716426e9919fc78d2c5b3b2a7a768a88e952676b08aa55a4"),
    "nvidia-nvvm": ("13.0.88", "c5f41ffeb6466944a026dfa5317d7d85355c119bbec279205d22f1869d1054e0"),
    "nvidia-cuda-cccl": ("13.0.85", "e0da7ad981f3a8aff08241b5bfc1af868742a63e2762f53a5171c492ef242649"),
}
SOURCE = """#include <cuda_runtime.h>
#include <cuda/std/utility>
__global__ void qualify(int *out) { *out = cuda::std::pair<int,int>(1,2).first; }
"""
LINK_SOURCE = """#include <cuda_runtime.h>
extern "C" int qualify_runtime_link() { return static_cast<int>(cudaFree(nullptr)); }
"""


def bind_library_layout(toolkit):
    alias = toolkit / "lib64"
    if alias.is_symlink():
        alias.unlink()
    elif alias.is_dir():
        # Only an empty directory created by this preparation is replaceable.
        alias.rmdir()
    alias.symlink_to("lib", target_is_directory=True)


def qualify(root, toolkit):
    """Compile SM90a code with CCCL; never creates a CUDA context."""
    work = root / "toolchains/cpu-qualification"
    work.mkdir(parents=True, exist_ok=True)
    source, cubin = work / "qualify.cu", work / "qualify.cubin"
    source.write_text(SOURCE)
    command = [str(toolkit / "bin/nvcc"), str(source), "--cubin", "-arch=sm_90a",
               "--std=c++17", "-I" + str(toolkit / "include/cccl"), "-o", str(cubin)]
    process = subprocess.run(command, capture_output=True, text=True, timeout=120,
                             env=dict(os.environ, CUDA_VISIBLE_DEVICES="", TMPDIR=str(root / "tmp")))
    (work / "compiler.log").write_text(process.stdout + process.stderr)
    if process.returncode or not cubin.is_file():
        raise ValueError("CPU CUDA/CCCL compile failed; inspect " + str(work / "compiler.log"))
    # TVM-FFI/SGL-kernel use CUDA_HOME/lib64. The NVIDIA wheels instead ship
    # lib/. Also qualify the host link, without loading or executing the .so.
    link_source, shared = work / "qualify.cpp", work / "qualify.so"
    link_source.write_text(LINK_SOURCE)
    link_command = ["c++", str(link_source), "-shared", "-fPIC", "-Wl,--no-undefined",
                    "-I" + str(toolkit / "include"), "-L" + str(toolkit / "lib64"),
                    "-lcudart", "-o", str(shared)]
    linked = subprocess.run(link_command, capture_output=True, text=True, timeout=120,
                            env=dict(os.environ, CUDA_VISIBLE_DEVICES="", TMPDIR=str(root / "tmp")))
    (work / "linker.log").write_text(linked.stdout + linked.stderr)
    if linked.returncode or not shared.is_file():
        raise ValueError("CPU CUDA runtime link failed; inspect " + str(work / "linker.log"))
    return dict(command=command, returncode=process.returncode,
                source_sha256=sha256(source.read_bytes()).hexdigest(),
                cubin_sha256=sha256(cubin.read_bytes()).hexdigest(),
                link_command=link_command, link_returncode=linked.returncode,
                shared_sha256=sha256(shared.read_bytes()).hexdigest(), gpu_executions=0)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    args = cli.parse_args()
    root = args.root.resolve()
    if not (root / "preparation.json").is_file():
        raise ValueError("Prepare the private runtime first")
    base = root / "runtime/.venvs/loopspec/lib/python3.11/site-packages/nvidia/cu13"
    toolkit = root / "toolchains/cuda-13.0.88"
    if toolkit.exists():
        raise ValueError("Preserve the existing toolchain attempt")
    toolkit.mkdir(parents=True)
    # File symlinks keep the copied runtime libraries intact. Overlay writes
    # unlink each symlink first, so no installed package contents are mutated.
    for source in base.rglob("*"):
        target = toolkit / source.relative_to(base)
        if source.is_symlink():
            target.symlink_to(source.resolve(), target_is_directory=source.is_dir())
        elif source.is_dir():
            target.mkdir(exist_ok=True)
        elif source.is_file():
            target.symlink_to(source)
    wheels = root / "toolchains/cuda13.0-wheels"
    wheels.mkdir(exist_ok=True)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    provenance = []
    for name, (version, expected) in PACKAGES.items():
        metadata_url = f"https://pypi.org/pypi/{name}/{version}/json"
        with opener.open(metadata_url, timeout=20) as stream:
            metadata = json.load(stream)
        candidates = [item for item in metadata["urls"]
                      if "manylinux" in item["filename"] and "x86_64" in item["filename"]]
        if len(candidates) != 1 or candidates[0]["digests"]["sha256"] != expected:
            raise ValueError("Pinned official wheel metadata changed: " + name)
        item = candidates[0]
        wheel = wheels / item["filename"]
        if not wheel.exists():
            with opener.open(item["url"], timeout=90) as stream, wheel.open("xb") as target:
                while chunk := stream.read(4 * 1024 * 1024):
                    target.write(chunk)
        if sha256(wheel.read_bytes()).hexdigest() != expected:
            raise ValueError("Compiler wheel checksum mismatch: " + name)
        with zipfile.ZipFile(wheel) as archive:
            for member in archive.infolist():
                if not member.filename.startswith("nvidia/cu13/") or member.is_dir():
                    continue
                relative = Path(member.filename).relative_to("nvidia/cu13")
                if ".." in relative.parts:
                    raise ValueError("Unsafe compiler wheel member")
                target = toolkit / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.is_symlink() or target.exists():
                    target.unlink()
                target.write_bytes(archive.read(member))
                target.chmod((member.external_attr >> 16) & 0o777 or 0o644)
        provenance.append(dict(name=name, version=version, metadata_url=metadata_url,
                               url=item["url"], bytes=wheel.stat().st_size, sha256=expected))
    bind_library_layout(toolkit)
    nvcc = subprocess.check_output([str(toolkit / "bin/nvcc"), "--version"], text=True)
    header = (toolkit / "include/cuda_runtime_api.h").read_text()
    if "release 13.0" not in nvcc or not re.search(r"#define\s+CUDART_VERSION\s+13000\b", header):
        raise ValueError("Compiler and runtime headers must both be CUDA 13.0")
    qualification = qualify(root, toolkit)
    environment_path = root / "execution-environment.json"
    environment = json.loads(environment_path.read_text())
    for name in ("home", "cache/deep_gemm", "cache/pip", "cache/numba"):
        (root / name).mkdir(parents=True, exist_ok=True)
    environment.update(CUDA_HOME=str(toolkit), CUDA_PATH=str(toolkit),
                       HOME=str(root / "home"), SGLANG_DG_CACHE_DIR=str(root / "cache/deep_gemm"),
                       DG_JIT_CACHE_DIR=str(root / "cache/deep_gemm"),
                       PIP_CACHE_DIR=str(root / "cache/pip"),
                       NUMBA_CACHE_DIR=str(root / "cache/numba"))
    # Remove inherited CUDA compiler locations from the actual worker path.
    environment["PATH"] = ":".join((str(toolkit / "bin"),
        str(root / "runtime/.venvs/loopspec/bin"), "/usr/bin", "/bin"))
    environment_path.write_text(json.dumps(environment, indent=2) + "\n")
    receipt = dict(kind="h800-private-cuda13-toolchain", toolkit=str(toolkit),
                   wheels=provenance, nvcc_version=nvcc, qualification=qualification,
                   venv_packages_modified=False, gpu_executions=0,
                   environment_sha256=sha256(environment_path.read_bytes()).hexdigest())
    (root / "toolchains/receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
