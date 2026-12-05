"""Copy sealed terminal evidence without starting or repeating measurements."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
REMOTE = "/root/gs/forest-huginn-direct-load-337c7e6"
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
    pairs = [(name, name) for name in
             ("launch.json", "preflight.json", "cpu-validation.log", "launch-backup.json", "closure.json")]
    pairs.append(("repo/results/candidate-plan.json.gz", "candidate-plan.json.gz"))
    for item in state["terminal"]:
        key = item["key"]
        assert key in ("independent-b16", "independent-b32")
        pairs.extend([
            (f"repo/results/direct-load/{key}.input.json", key + "-input.json"),
            (f"repo/results/direct-load/{key}.terminal.json", key + "-terminal.json"),
            (f"repo/results/direct-load/{key}.log", key + ".log"),
            (f"cell-{key}-backup.json", key + "-backup.json")])
        if item["complete"]:
            pairs.extend([
                (f"repo/results/direct-load/{key}/result.json.gz", key + ".json.gz"),
                (f"repo/results/direct-load/{key}/binding.json", key + "-binding.json")])
    if state["stage"] in ("complete", "complete_with_failures", "failed"):
        pairs.extend([("status.json", "terminal-matrix.json"),
                      ("terminal-backup.json", "terminal-backup.json")])
    if state["stage"] == "failed":
        pairs.extend([("failure.txt", "failure.txt"), ("worker.log", "failed-worker.log")])
    with ThreadPoolExecutor(max_workers=4) as pool:
        receipts = list(pool.map(copy, pairs))
    report = dict(stage=state["stage"], terminal_groups=len(state["terminal"]),
                  snapshot=str(snapshot.relative_to(HERE)), files=receipts)
    print(json.dumps(report))
    if any(not r["copied"] for r in receipts):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
