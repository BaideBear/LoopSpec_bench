"""Copy sealed diagnostic evidence only; never run or repeat inference."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
REMOTE = "/root/gs/forest-huginn-opportunity-bc4e115"
CONTROL = "/tmp/loopspec-a800-new.KtY8UK/control"
HOST = "root@210.28.133.13"


def copy(pair):
    source, name = pair
    target = HERE / name
    with tempfile.NamedTemporaryFile(dir=HERE, prefix=".collect-", delete=False) as f:
        temporary = Path(f.name)
    try:
        subprocess.run(["scp", "-q", "-o", "ControlPath=" + CONTROL, "-o", "BatchMode=yes",
                        "-P22384", HOST + ":" + REMOTE + "/" + source, str(temporary)],
                       capture_output=True, text=True, check=True, timeout=60)
        if target.exists():
            assert target.read_bytes() == temporary.read_bytes(), "Immutable evidence changed: " + name
        else:
            temporary.replace(target)
        return dict(file=name, bytes=target.stat().st_size, sha256=sha256(target.read_bytes()).hexdigest())
    finally:
        temporary.unlink(missing_ok=True)


def main():
    process = subprocess.run(["ssh", "-S", CONTROL, "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
                              "-p22384", HOST, "cat " + REMOTE + "/status.json"],
                             capture_output=True, text=True, check=True, timeout=20)
    state = json.loads(process.stdout)
    if state["stage"] not in ("complete", "complete_with_failures", "failed"):
        print(json.dumps(dict(stage=state["stage"], terminal=state["terminal"], collected=False)))
        return
    pairs = [(n, n) for n in ("launch.json", "preflight.json", "cpu-validation.log",
                              "status.json", "terminal-backup.json")]
    for item in state["terminal"]:
        name = item["key"]
        assert name in ("independent-b64", "independent-b8")
        base = "repo/results/opportunity/" + name
        pairs.extend([(base + ".terminal.json", name + "-terminal.json"),
                      (base + ".input.json", name + "-input.json"),
                      (base + ".log", name + ".log")])
        if item["complete"]:
            pairs.extend([(base + "/result.json.gz", name + ".json.gz"),
                          (base + "/binding.json", name + "-binding.json")])
            for cache in ("separate", "shared"):
                pairs.append((base + "/" + cache + ".jsonl.gz", name + "-" + cache + ".jsonl.gz"))
    if state["stage"] == "failed":
        pairs.extend([("failure.txt", "failure.txt"), ("worker.log", "worker.log")])
    with ThreadPoolExecutor(max_workers=4) as pool:
        receipts = list(pool.map(copy, pairs))
    print(json.dumps(dict(stage=state["stage"], collected=True, files=len(receipts),
                          bytes=sum(r["bytes"] for r in receipts))))


if __name__ == "__main__":
    main()
