"""Prepare the first twelve GSM8K test prompts for the mechanism probe."""
import hashlib
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.common import ROOT, read_json, write_json


def main():
    import pyarrow.parquet as pq
    source = ROOT / "data/gsm8k/main/test-00000-of-00001.parquet"
    original = read_json(ROOT / "data/loopspec_bench/fixed_samples.json")
    checksum = hashlib.sha256(source.read_bytes()).hexdigest()
    assert checksum == original["sources"]["gsm8k"]["file_sha256"]
    rows = pq.read_table(source).slice(0, 12).to_pylist()
    records = [dict(id=f"gsm8k:{i}", dataset="gsm8k", index=i,
        prompt="Solve the following math problem step by step.\n\nQuestion: " + row["question"] + "\nAnswer:")
        for i,row in enumerate(rows)]
    assert len(records) == 12
    assert records[:5] == [{k:r[k] for k in ("id","dataset","index","prompt")}
                           for r in original["records"] if r["dataset"] == "gsm8k"]
    write_json(ROOT/"data/loopspec_bench/depth_probe_gsm8k12.json", dict(records=records,
        source_revision=read_json(ROOT/"configs/assets.json")["datasets"]["openai/gsm8k"],
        source_file_sha256=checksum))
    print("Prepared twelve fixed GSM8K prompts, preserving the original first five.")


if __name__ == "__main__":
    main()
