"""Refresh grouped A800 tables from the published audited summaries."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.a800_comparison import publish_comparison


if __name__ == "__main__":
    rows = publish_comparison()
    groups = {(r['model'], r['draft_depth'], r['batch_size']) for r in rows}
    print(f"Published {len(groups)} comparison tables / {len(rows)} method-dataset configurations")
