"""Load-priced depth: two blocks only while the live lane count is at most four."""
from pathlib import Path

path = Path("loopmax/sglang/runtime/rounds.py")
source = path.read_text()
old = """        depths = [max(1, min(self.depth, r // BLOCK_WIDTH, (rt.context - p) // BLOCK_WIDTH))
                  for p, r in zip(prefixes, remaining)]
"""
new = """        depth_cap = 2 if n <= 4 else 1
        depths = [max(1, min(self.depth, depth_cap, r // BLOCK_WIDTH, (rt.context - p) // BLOCK_WIDTH))
                  for p, r in zip(prefixes, remaining)]
"""
assert source.count(old) == 1
source = source.replace(old, new, 1)
path.with_suffix(".before-cap").write_text(path.read_text())
path.write_text(source)
print("patched", path)
