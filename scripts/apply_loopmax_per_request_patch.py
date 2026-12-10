"""Per-request block depth from the previous round's acceptance rate."""
from pathlib import Path

path = Path("loopmax/sglang/runtime/rounds.py")
source = path.read_text()
old = """        depths = [max(1, min(self.depth, r // BLOCK_WIDTH, (rt.context - p) // BLOCK_WIDTH))
                  for p, r in zip(prefixes, remaining)]"""
new = """        def depth_for(req):
            if n <= 4:
                return 2
            stats = getattr(req, "loopmax_stats", None)
            proposed = stats.get("proposed_tokens", 0) if stats else 0
            if proposed <= 0:
                return 2
            return 2 if stats["accepted_tokens"] / proposed >= 0.80 else 1

        depths = [max(1, min(self.depth, depth_for(req),
                             r // BLOCK_WIDTH, (rt.context - p) // BLOCK_WIDTH))
                  for p, r, req in zip(prefixes, remaining, batch.reqs)]"""
assert source.count(old) == 1
path.with_suffix(".orig").write_text(source)
path.write_text(source.replace(old, new))
print("patched", path)
