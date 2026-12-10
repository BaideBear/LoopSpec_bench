"""Expose the pip CUDA toolkit using the layout expected by native JIT builders."""
from pathlib import Path

root = Path(__file__).resolve().parents[1]
for method in ("loopspec", "copyloop"):
    matches = list((root / ".venvs" / method / "lib").glob("python*/site-packages/nvidia/cu13"))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one project-local CUDA toolkit for {method}")
    toolkit = matches[0].resolve()
    if not toolkit.is_relative_to(root):
        raise ValueError("CUDA toolkit must be inside the project")
    for link, target in ((toolkit / "lib64", "lib"),
                         (toolkit / "lib/libcudart.so", "libcudart.so.13")):
        if not (link.parent / target).exists():
            raise FileNotFoundError(link.parent / target)
        if link.is_symlink():
            if link.resolve() != (link.parent / target).resolve():
                raise ValueError(f"Unexpected existing link: {link}")
        elif not link.exists():
            link.symlink_to(target)
        else:
            raise ValueError(f"Unexpected existing path: {link}")
    print(f"Configured {method}: {toolkit}")
