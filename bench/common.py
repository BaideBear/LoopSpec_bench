import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = {
    "wfd": ROOT / "third_party/wavefront-decoding",
    "loopspec": ROOT / "third_party/loopspec",
    "copyloop": ROOT / "third_party/copyloop",
    "loopcache": ROOT / "third_party/loopcache",
}
MODELS = {"ouro-1.4b": "Ouro-1.4B", "ouro-2.6b": "Ouro-2.6B", "huginn-3.5b": "Huginn-3.5B"}
MODEL_REPOS = {"ouro-1.4b": "ByteDance/Ouro-1.4B", "ouro-2.6b": "ByteDance/Ouro-2.6B",
               "huginn-3.5b": "tomg-group-umd/huginn-0125"}


def project_path(value):
    path = Path(value).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError(f"Path must be inside project root {ROOT}: {path}")
    return path


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = project_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def job_digest(job):
    ignored = {"methods", "models", "draft_depths", "batch_sizes", "modes", "config_hash", "port"}
    return digest({key: value for key, value in job.items() if key not in ignored})


def git_revision(path):
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def unsupported_reason(method, batch_size, mode, depth):
    if method in ("loopspec", "copyloop") and batch_size != 1:
        return "Native speculative server explicitly restricts max_running_requests to 1."
    if method == "loopcache" and mode != "greedy":
        return "Native LoopCache public decoder implements greedy argmax only."
    if method == "wfd" and batch_size > 1 and mode != "greedy":
        return "Native fixed-batch scheduler uses argmax and has no sampling policy interface."
    if method == "copyloop" and mode != "greedy":
        return "Published CopyLoop evaluation path is greedy; stochastic chain verification not established."
    return None
