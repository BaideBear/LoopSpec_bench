"""Copy sealed terminal evidence without starting or repeating measurements."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
REMOTE = "/root/gs/huginn-protected64-independent-88d3015"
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
    backup_prefix = "verified-resume-" if state.get("resumed_controller") else ""
    if backup_prefix:
        pairs.extend([(name, name) for name in ("handoff.json", "driver_verified_resume.py",
            "resume_after.py", "first-driver-status.json", "first-driver-failure.txt",
            "first-driver-terminal-backup.json", "verified-resume-launch-backup.json")])
    for item in state["terminal"]:
        key = item["key"]
        assert key in {f"independent-b{b}" for b in (1, 2, 4, 8, 16, 32, 64)}
        pairs.extend([
            (f"repo/results/protected64/{key}.terminal.json", key + "-terminal.json"),
            (f"repo/results/protected64/{key}.log", key + ".log"),
            (f"{backup_prefix}cell-{key}-backup.json", backup_prefix + key + "-backup.json")])
        raw_terminal = item.get("raw_terminal")
        if raw_terminal is not None:
            raw_log = raw_terminal["log"]
            assert Path(raw_log).name == raw_log and raw_log.startswith(key + ".attempt-")
            pairs.extend([(f"repo/results/protected64/{raw_log}", raw_log),
                ("repo/results/protected64/" + str(Path(raw_log).with_suffix(".terminal.json")),
                 str(Path(raw_log).with_suffix(".terminal.json")))])
        if item["complete"]:
            pairs.extend([
                (f"repo/results/protected64/{key}/result.json.gz", key + ".json.gz"),
                (f"repo/results/protected64/{key}/binding.json", key + "-binding.json")])
    if state["stage"] in ("complete", "complete_with_failures", "failed"):
        status_target = ("resume-failed-status.json" if backup_prefix else
                         "first-driver-failed-status.json") if state["stage"] == "failed" else "terminal-matrix.json"
        pairs.extend([("status.json", status_target),
                      (backup_prefix + "terminal-backup.json", backup_prefix + "terminal-backup.json")])
    if state["stage"] == "failed":
        pairs.extend([("resume-failure.txt", "resume-failure.txt"),
                      ("resume-worker.log", "resume-failed-worker.log")] if backup_prefix else
                     [("failure.txt", "first-driver-failure.txt"),
                      ("worker.log", "first-driver-failed-worker.log")])
    with ThreadPoolExecutor(max_workers=4) as pool:
        receipts = list(pool.map(copy, pairs))
    report = dict(stage=state["stage"], terminal_groups=len(state["terminal"]),
                  snapshot=str(snapshot.relative_to(HERE)), files=receipts)
    print(json.dumps(report))
    if any(not r["copied"] for r in receipts):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
