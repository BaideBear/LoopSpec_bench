"""Collect immutable completed cells; never start, restart or re-time a job."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
REMOTE = "/root/gs/forest-huginn-attribution-c5cbf42"
CONTROL = "/tmp/loopspec-a800-new.KtY8UK/control"
HOST = "root@210.28.133.13"


def copy(pair):
    source, name = pair
    target = HERE / name
    with tempfile.NamedTemporaryFile(dir=HERE, prefix=".collect-", delete=False) as stream:
        scratch = Path(stream.name)
    try:
        result = subprocess.run(
            ["scp", "-q", "-o", "ControlPath=" + CONTROL, "-o", "BatchMode=yes",
             "-P22384", HOST + ":" + REMOTE + "/" + source, str(scratch)],
            capture_output=True, text=True, timeout=45)
        if result.returncode:
            return dict(file=name, copied=False, error=result.stderr.strip())
        if target.exists():
            if target.read_bytes() != scratch.read_bytes():
                raise ValueError("Immutable evidence changed: " + name)
        else:
            scratch.replace(target)
        return dict(file=name, copied=True, sha256=sha256(target.read_bytes()).hexdigest())
    finally:
        scratch.unlink(missing_ok=True)


def main():
    result = subprocess.run(
        ["ssh", "-S", CONTROL, "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
         "-p22384", HOST, "cat " + REMOTE + "/status.json"],
        capture_output=True, text=True, check=True, timeout=20)
    raw = result.stdout.encode()
    state = json.loads(raw)
    progress = HERE / "progress"
    progress.mkdir(exist_ok=True)
    snapshot = progress / ("snapshot-" + sha256(raw).hexdigest()[:16] + ".json")
    if not snapshot.exists():
        snapshot.write_bytes(raw)
    pairs = [
        ("launch.json", "launch.json"), ("preflight.json", "preflight.json"),
        ("cpu-validation.log", "cpu-validation.log"),
        ("candidate-selection.json", "candidate-selection.json"),
        ("launch-backup.json", "launch-backup.json"),
        ("repo/results/candidate-plan.json.gz", "candidate-plan.json.gz"),
    ]
    for item in state["terminal"]:
        key = item["key"]
        assert key in {f"{w}-b{b}" for w in ("historical", "independent") for b in (1, 8, 64)}
        pairs.extend([(f"repo/results/attribution/{key}.terminal.json", key + "-terminal.json"),
                      (f"cell-{key}-backup.json", key + "-backup.json")])
        if item["complete"]:
            pairs.extend([(f"repo/results/attribution/{key}/result.json.gz", key + ".json.gz"),
                          (f"repo/results/attribution/{key}/binding.json", key + "-binding.json")])
        else:
            pairs.append((f"repo/results/attribution/{key}.log", key + ".log"))
    if state["stage"] in ("complete", "complete_with_failures"):
        pairs.extend([("status.json", "terminal-matrix.json"),
                      ("terminal-backup.json", "terminal-backup.json")])
    if state["stage"] == "failed":
        pairs.extend([("failure.txt", "failure.txt"), ("worker.log", "failed-worker.log")])
    with ThreadPoolExecutor(max_workers=4) as pool:
        receipts = list(pool.map(copy, pairs))
    report = dict(stage=state["stage"], terminal_groups=len(state["terminal"]),
                  snapshot=str(snapshot.relative_to(HERE)), files=receipts)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
