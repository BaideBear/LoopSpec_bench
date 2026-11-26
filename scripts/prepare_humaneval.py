"""Add pinned HumanEval prompts without changing the original math panel."""
import hashlib
import json
from pathlib import Path
import sys
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.common import ROOT, read_json, write_json


def main():
    revision = read_json(ROOT / "configs/assets.json")["datasets"]["evalplus/humanevalplus"]
    url = f"https://huggingface.co/datasets/evalplus/humanevalplus/resolve/{revision}/test.jsonl"
    expected = "908377f1daf28dcb36846db73a5662b2e05a9907407c2696c89ad9d3b0b04492"
    path = ROOT / "data/humaneval/test.jsonl"
    if not path.exists():
        with urlopen(url, timeout=180) as response:
            raw = response.read()
        assert hashlib.sha256(raw).hexdigest() == expected
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    assert len(rows) == 164
    panel = read_json(ROOT / "data/loopspec_bench/fixed_samples.json")
    assert not any(r["dataset"] == "humaneval" for r in panel["records"])
    panel["sources"]["humaneval"] = dict(repo="evalplus/humanevalplus", revision=revision,
        file_sha256=expected, records=164, selected_indices=list(range(5)),
        note="HumanEval function-completion prompts from the pinned EvalPlus release; timing only, no pass@1.")
    for index, row in enumerate(rows[:5]):
        prompt = row["prompt"]
        panel["records"].append(dict(id=f"humaneval:{index}", dataset="humaneval", index=index,
            task_id=row["task_id"], entry_point=row["entry_point"], question=prompt,
            prompt=prompt, answer=row.get("canonical_solution", ""),
            question_sha256=hashlib.sha256(prompt.encode()).hexdigest()))
    destination = ROOT / "data/loopspec_bench/fixed_samples_with_humaneval.json"
    write_json(destination, panel)
    print(json.dumps(dict(samples=len(panel["records"]), source_sha256=expected, output=str(destination))))


if __name__ == "__main__":
    main()
