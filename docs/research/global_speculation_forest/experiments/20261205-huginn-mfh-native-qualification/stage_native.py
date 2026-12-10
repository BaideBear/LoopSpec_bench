"""Seal CPU preparation and start a guarded, finite native qualification queue."""
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request

ROOT = Path("/root/gs/huginn-mfh-native-qualifier-061b91d")
FORMAL = Path("/root/gs/huginn-protected64-independent-88d3015")
SOURCE = "061b91dde835416da085ddc0276d058e33dd818f"
PYTHON = "/root/gs/LoopSpec_runtime/.venvs/loopspec/bin/python"


def main():
    sys.path.insert(0, str(ROOT / "repo"))
    from scripts.archive_forest_groups import archive_bytes, atomic_json, durable_upload, scan
    if (ROOT / "launch.json").exists():
        raise ValueError("Keep the existing queue; do not stage it again")
    preparation = json.loads((ROOT / "preparation.json").read_text())
    if preparation["status"] != "cpu_ready" or preparation["execution_source"] != SOURCE:
        raise ValueError("Require the recorded completed CPU preparation")
    out = ROOT / "repo/results/mfh-native"
    command = [PYTHON, "-u", "-m", "scripts.run_mfh_native_qualifier", "--assets",
        "/root/gs/LoopSpec_runtime", "--cohort",
        "/root/gs/LoopSpec_runtime/data/loopspec_bench/cohort.json",
        "--formal-root", str(FORMAL), "--gpu-uuid",
        "GPU-58be08bf-a633-ff91-026d-3b66305e451e",
        "--output", str(out / "slot-00")]
    formal_launch = json.loads((FORMAL / "launch.json").read_text())
    shutil.copyfile(FORMAL / "repo/results/candidate-plan.json.gz",
                    ROOT / "repo/results/candidate-plan.json.gz")
    atomic_json(ROOT / "closure.json", dict(kind="mfh-native-qualification-closure",
        cpu_preparation_sha256=sha256((ROOT / "preparation.json").read_bytes()).hexdigest(),
        input_preflight_sha256=sha256((out / "input-only.json.gz").read_bytes()).hexdigest(),
        original_frozen_sha256=formal_launch["frozen_plan_sha256"],
        formal_reference_root=str(FORMAL), new_calibration=False,
        external_qualification=True, shared_batch_port=False))
    launch = dict(kind="native-mfh-external-qualification", code_commit=SOURCE,
        planned_groups=1, model="huginn-3.5b", target_depth=32, batch=1,
        existing_same_card_ar_reused=True, shared_batch_port=False,
        author_tree_warmup_tokens=32, excluded_benchmark_warmup_tokens=4,
        output_tokens=128, ignore_eos=True, timed_executions_per_arm=1,
        frozen_plan_sha256=formal_launch["frozen_plan_sha256"],
        backup_prefix=formal_launch["backup_prefix"], command=command,
        jobs=[dict(key="native-b1", batch=1, groups=1, output=str(out))],
        driver_sha256=sha256((ROOT / "driver_native.py").read_bytes()).hexdigest(),
        archive_worker_sha256=sha256((ROOT / "archive_forest_groups.py").read_bytes()).hexdigest(),
        after_formal_root=str(FORMAL), no_main_queue_modification=True,
        created_at=datetime.now(timezone.utc).isoformat())
    atomic_json(ROOT / "launch.json", launch)
    atomic_json(ROOT / "status.json", dict(stage="prepared", gpu_executions=0))
    extension = Path(preparation["extension"])
    files = [ROOT / name for name in
             ("preparation.json", "preparation-inputs.json", "prepare.log", "prepare_remote.py",
              "driver_native.py", "stage_native.py", "archive_forest_groups.py",
              "_automaton.cpp", "upstream.tar.gz", "launch.json", "closure.json")]
    files.extend([extension, out / "input-only.json.gz"])
    raw = archive_bytes([(str(p.relative_to(ROOT)), p.read_bytes()) for p in files],
                        dict(run=ROOT.name, phase="cpu-preparation", execution_source=SOURCE))
    checksum = sha256(raw).hexdigest()
    url = launch["backup_prefix"] + ROOT.name + "-cpu-preparation-" + checksum[:16] + ".tar.gz"
    durable_upload(urllib.request.build_opener(urllib.request.ProxyHandler({})), url, raw)
    atomic_json(ROOT / "cpu-preparation-backup.json",
                dict(url=url, sha256=checksum, bytes=len(raw), readback_verified=True,
                     gpu_executions=0, verified_at=datetime.now(timezone.utc).isoformat()))
    # The empty catalog lets the existing Git publisher observe this queued run
    # immediately; terminal result/failure evidence will be sealed as one group.
    scan(ROOT)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    pids = {}
    for key, script, arguments in (
        ("archiver", "archive_forest_groups.py", [str(ROOT), "--watch"]),
        ("driver", "driver_native.py", []),
    ):
        with (ROOT / (key + ".log")).open("xb") as log:
            process = subprocess.Popen([PYTHON, "-u", str(ROOT / script), *arguments],
                cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log,
                stderr=subprocess.STDOUT, start_new_session=True)
        pids[key] = process.pid
    atomic_json(ROOT / "queue.json", dict(pids=pids, launch=launch,
                queued_at=datetime.now(timezone.utc).isoformat(), gpu_executions_at_queue=0))
    print(json.dumps(dict(pids=pids, stage="queued_after_formal64",
                         cpu_preparation_readback_verified=True)))


if __name__ == "__main__":
    main()
