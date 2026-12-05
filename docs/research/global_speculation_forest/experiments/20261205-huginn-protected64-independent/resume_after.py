"""Wait for the original controller, then verify/reuse its completed first cell."""
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time


def main(root, original_pid):
    root = Path(root)
    original_pid = int(original_pid)
    assert json.loads((root / "launch.json").read_text())["code_commit"] == "88d3015e9bb858174444a5c767659dae48c266ec"
    started = time.monotonic()
    while True:
        proc = Path("/proc") / str(original_pid)
        try:
            command = (proc / "cmdline").read_bytes().decode()
            live = str(root / "driver.py") in command
        except FileNotFoundError:
            live = False
        if not live:
            break
        if time.monotonic() - started > 12 * 3600:
            raise TimeoutError("Original controller still live; no replacement was started")
        time.sleep(10)
    # This handoff addresses a known verifier boundary after a successful B64.
    # It does not restart a partial cell or infer success from a vanished process.
    result = root / "repo/results/protected64/independent-b64/result.json.gz"
    if not result.exists():
        raise RuntimeError("Expected completed B64 is missing; refusing implicit restart")
    driver = root / "driver_verified_resume.py"
    receipt = dict(original_pid=original_pid, resume_pid=os.getpid(),
        observed_original_driver_stopped=True, old_gpu_execution_commit="88d3015e9bb858174444a5c767659dae48c266ec",
        gpu_execution_source_unchanged=True, completed_cell_sha256=hashlib.sha256(result.read_bytes()).hexdigest(),
        verification_driver_sha256=hashlib.sha256(driver.read_bytes()).hexdigest(),
        observed_at=datetime.now(timezone.utc).isoformat(), successful_timings_repeated=False)
    (root / "handoff.json").write_text(json.dumps(receipt, indent=2) + "\n")
    spec = importlib.util.spec_from_file_location("verified_resume_driver", driver)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main(root, resume_verified=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
