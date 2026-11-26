"""Backport Huginn model layers and align state RNG in local backend copies."""
import hashlib
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.common import ROOT, UPSTREAM, git_revision, write_json


def main():
    target = ROOT / "local/huginn_backends"
    copy_source = UPSTREAM["copyloop"] / "src/copyloop/_backends/huginn"
    for method in ("loopspec", "copyloop"):
        source = UPSTREAM["loopspec"] if method == "loopspec" else copy_source
        destination = target / method
        if destination.exists():
            raise FileExistsError(f"Do not overwrite prepared backend: {destination}")
        shutil.copytree(source / "sglang_recurrent", destination / "sglang_recurrent",
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        package = destination / "sglang_recurrent"
        if method == "loopspec":
            # Only model definition/mapping is backported; LoopSpec scheduling is unchanged.
            for name in ("raven.py", "contracts.py"):
                shutil.copyfile(copy_source / "sglang_recurrent/modeling" / name,
                                package / "modeling" / name)
            components = package / "modeling/components.py"
            text = components.read_text()
            old = "        hidden_states = state.hidden\n"
            assert text.count(old) == 1
            components.write_text(text.replace(old, old +
                '        if getattr(self, "huginn_pre_norm", False):\n'
                '            hidden_states = self.final_norm(hidden_states)\n'))
        components = package / "modeling/components.py"
        text = components.read_text()
        start = text.index("        recurrent_hidden = self.make_initial_hidden(")
        stop = text.index("        return RecurrentState(", start)
        replacement = '''        from bench.huginn_state import state_bank
        import os
        if not hasattr(self, "_bench_state_bank"):
            self._bench_state_bank = state_bank(
                int(os.environ["BENCH_HUGINN_CAPACITY"]), hidden.shape[-1],
                self.init_std, self.embed_scale, int(os.environ["BENCH_HUGINN_SEED"]),
                hidden.device, hidden.dtype)
        recurrent_hidden = self._bench_state_bank[0].index_select(0, positions)
'''
        components.write_text(text[:start] + replacement + text[stop:])
        checksums = {str(p.relative_to(destination)): hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in destination.rglob("*.py")}
        write_json(destination / "benchmark_backend_manifest.json", dict(method=method,
            upstream_commit=git_revision(UPSTREAM[method]),
            huginn_layers_from_copyloop_commit=git_revision(UPSTREAM["copyloop"]),
            initial_state="position_bank_fp32_truncated_then_cast", files_sha256=checksums,
            note="Native scheduling retained; Huginn model layers backported for LoopSpec; shared deterministic state initialization."))
        print(method, len(checksums), "files prepared", flush=True)


if __name__ == "__main__":
    main()
