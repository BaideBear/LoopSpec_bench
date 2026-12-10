"""Freeze exactly 64 A800 batch executions across the seven batch tiers."""

import argparse
from pathlib import Path

from bench.common import digest, project_path, read_json, write_json
from bench.recurrent import paired64
from bench.recurrent.matrix import CONFIG, sha256_file


def freeze(config, assets, cohort):
    batches = config["batch_sizes"]
    models = {}
    for model in config["models"]:
        workloads = {}
        for workload in ("historical", "independent"):
            groups = {b: paired64.load_cases(config, assets, cohort if workload == "independent" else None,
                                            model, workload, b) for b in batches}
            quota = paired64.batch_budget(batches, {b: len(cases) for b, (_, cases) in groups.items()})
            workloads[workload] = {
                str(b): [dict(samples=list(case), input_sha256=[digest(records[key][0]) for key in case])
                         for case in paired64.execution_slots(cases, config["datasets"])[:quota[b]]]
                for b, (records, cases) in groups.items()
            }
        models[model] = workloads
    return dict(protocol=paired64.MIXED_PLAN, max_executions=paired64.MAX_CASES, seed=paired64.SEED,
                matrix_sha256=sha256_file(CONFIG), source=dict(historical=config["canonical"]["sha256"],
                independent=config["independent_cohort_sha256"]), models=models)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--cohort", required=True, type=Path)
    parser.add_argument("--output", required=True, type=project_path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new plan path")
    plan = freeze(read_json(CONFIG), args.assets, args.cohort)
    write_json(args.output, plan)
    print(sha256_file(args.output))


if __name__ == "__main__":
    main()
