"""Observe the existing process and copy immutable completed slots; never launch work."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import shlex
import subprocess

HERE = Path(__file__).resolve().parent


def main():
    spec = importlib.util.spec_from_file_location("protected64_collect", HERE / "collect.py")
    collector = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(collector)
    code = r'''
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
root = Path(ROOT_DIRECTORY)
def read(path):
    try:
        return json.loads(path.read_text()) if path.exists() else None
    except (OSError, ValueError) as error:
        return dict(observation_error=repr(error))
state = read(root / "status.json")
pid = state["pid"] if state and isinstance(state.get("pid"), int) else int((root / "worker.pid").read_text())
processes, pending = [], [pid]
for _ in range(3):
    children = []
    for current in pending:
        proc = Path("/proc") / str(current)
        if proc.exists():
            try:
                processes.append(dict(pid=current, cmdline=(proc / "cmdline").read_bytes().decode().replace("\0", " "),
                    stat=(proc / "stat").read_text().split(") ", 1)[1].split()[0]))
                children.extend(int(k) for k in (proc / "task" / str(current) / "children").read_text().split())
            except OSError:
                pass
    pending = children
bindings, slots = [], []
for job in read(root / "launch.json")["jobs"]:
    out = Path(job["output"])
    if (out / "binding.json").exists():
        bindings.append(dict(key=job["key"], source=str((out / "binding.json").relative_to(root))))
    for path in sorted(out.glob("slot-*/complete.json.gz")):
        slots.append(dict(key=job["key"], slot=path.parent.name,
                          source=str(path.relative_to(root))))
current = (root / "repo/results/protected64" / state["key"]) if state and "key" in state else None
outer = read(current.with_name(current.name + ".progress.json")) if current else None
inner = read(current / "progress.json") if current else None
print(json.dumps(dict(observed_at=datetime.now(timezone.utc).isoformat(), driver_pid=pid,
    driver_live=any(p["pid"] == pid and p["stat"] != "Z" for p in processes),
    processes=processes, state=state, worker_progress=outer, arm_progress=inner,
    gpu=subprocess.check_output(["nvidia-smi", "-i", "7", "--query-gpu=index,uuid,memory.used,utilization.gpu",
        "--format=csv,noheader"], text=True),
    policy=read(Path("/root/gs/cluster-policy.json")), bindings=bindings, completed_slots=slots)))
'''.replace("ROOT_DIRECTORY", repr(collector.REMOTE))
    remote = "/root/gs/LoopSpec_runtime/.venvs/loopspec/bin/python -c " + shlex.quote(code)
    result = subprocess.run(["ssh", "-S", collector.CONTROL, "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=10", "-p22384", collector.HOST, remote],
        capture_output=True, text=True, check=True, timeout=30)
    data = json.loads(result.stdout)
    raw = (json.dumps(data, indent=2) + "\n").encode()
    snapshot = HERE / "progress" / ("observed-" + sha256(raw).hexdigest()[:16] + ".json")
    snapshot.parent.mkdir(exist_ok=True)
    if not snapshot.exists():
        snapshot.write_bytes(raw)
    pairs = [(item["source"], item["key"] + "-binding.json") for item in data["bindings"]]
    pairs += [(item["source"], item["key"] + "-" + item["slot"] + ".json.gz")
              for item in data["completed_slots"]]
    with ThreadPoolExecutor(max_workers=4) as pool:
        receipts = list(pool.map(collector.copy, pairs))
    print(json.dumps(dict(driver_live=data["driver_live"], state=(data["state"] or {}).get("stage", "observation_error"),
        worker_progress=data["worker_progress"], arm_progress=data["arm_progress"],
        completed_slots=len(data["completed_slots"]), gpu=data["gpu"],
        snapshot=str(snapshot.relative_to(HERE)), receipts=receipts)))
    if any(not r["copied"] for r in receipts):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
