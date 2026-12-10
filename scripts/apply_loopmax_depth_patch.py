"""Apply the budgeted block-depth cap to a LoopMax checkout."""
from pathlib import Path

path = Path("loopmax/sglang/runtime/rounds.py")
source = path.read_text()
old = """        depths = [max(1, min(self.depth, r // BLOCK_WIDTH, (rt.context - p) // BLOCK_WIDTH))
                  for p, r in zip(prefixes, remaining)]"""
new = """        # Budgeted block depth: long chains help a lone request, but rows are
        # expensive once several requests share the batch.
        depth_cap = 2 if n <= 4 else 1
        depths = [max(1, min(self.depth, depth_cap, r // BLOCK_WIDTH, (rt.context - p) // BLOCK_WIDTH))
                  for p, r in zip(prefixes, remaining)]"""
assert source.count(old) == 1
path.with_suffix(".orig").write_text(source)
path.write_text(source.replace(old, new))
print("patched", path)
