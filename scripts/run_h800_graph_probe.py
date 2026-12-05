"""Run an explicit finite graph probe using the root-contained H800 environment."""
import argparse
import json
import os
from pathlib import Path

from bench.common import ROOT, git_revision, write_json


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("arguments", nargs=argparse.REMAINDER)
    args = cli.parse_args()
    root = args.root.resolve()
    if ROOT != root / "research/repo":
        raise ValueError("Use the independent research checkout under the H800 root")
    environment = json.loads((root / "execution-environment.json").read_text())
    environment["PYTHONPATH"] = os.pathsep.join((str(ROOT), str(ROOT / "tests"),
        str(root / "runtime/local/huginn_backends/loopspec")))
    arguments = args.arguments[1:] if args.arguments[:1] == ["--"] else args.arguments
    if "--output" not in arguments or "--gpu" not in arguments:
        raise ValueError("Choose a finite output directory and one explicit idle GPU")
    output = Path(arguments[arguments.index("--output") + 1]).resolve()
    if not output.is_relative_to(root / "research/results") or output.exists():
        raise ValueError("Preserve previous results and keep new evidence inside the research root")
    write_json(output.with_name(output.name + ".launch.json"), dict(
        research_source=git_revision(ROOT),
        module="scripts.probe_huginn_core_graph", arguments=arguments,
        root=str(root), source_run=str(root), gpu_holders_started=0,
        runtime=str(root / "runtime/.venvs/loopspec/bin/python"),
        environment_file=str(root / "execution-environment.json"),
        frozen_baseline_checkout_untouched=True))
    executable = str(root / "runtime/.venvs/loopspec/bin/python")
    os.execve(executable, [executable, "-u", "-m", "scripts.probe_huginn_core_graph",
                          "--source-run", str(root), *arguments],
              dict(os.environ, **environment))


if __name__ == "__main__":
    main()
