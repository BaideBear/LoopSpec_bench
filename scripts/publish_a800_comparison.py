"""Refresh the primary A800 table from the published audited summaries."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.a800_comparison import publish_comparison


if __name__ == "__main__":
    rows = publish_comparison()
    print(f"Published {len(rows) // 4} comparison rows / {len(rows)} method configurations")
