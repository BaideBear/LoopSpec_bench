"""Finite, untimed actual-GPU target-state audit before the coda-only panel."""
from copy import deepcopy
from importlib.metadata import version
import os

from bench.common import ROOT, digest, git_revision, write_json
from bench.recurrent.benchmark import run_arm
from bench.recurrent.coda_audit import CodaTargetAudit
from bench.recurrent.forest_evaluation import seal
from bench.recurrent.runtime import Request
from scripts.probe_forest import canonical_free_slot_placement
from scripts.run_forest_mixed64 import configure_execution, load_executor
from scripts.run_huginn_coda_controls import MODEL, ORDER, parser, qualify
from scripts.run_shared_a800_cell import lease_directory, lease_idle_gpu


def run(args):
    if args.batch != 8 or args.output.exists():
        raise ValueError("Audit uses untouched original B8 slot0 and a fresh output")
    plan, cell, records, slots, profiles, preflight = qualify(args)
    header = dict(preflight, kind="huginn-coda-target-audit-v1",
                  diagnostic_only=True, no_speed_point=True, new_calibration=False,
                  output_tokens=16, witness_output_indices=[1, 7, 15],
                  witnessed_requests="first_two_in_original_B8_slot0",
                  runtime_path="ordinary_bridge_audit_hooks_no_quiet_execution",
                  numerical_difference_policy="unclassified_not_automatically_kernel_drift")
    if args.input_only:
        write_json(args.output.with_name(args.output.name + ".input.json"), header)
        return 0
    with lease_directory(args.output.with_name(args.output.name + ".lease")), lease_idle_gpu(args.gpu, wait_seconds=60) as (gpu, _):
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu
        import torch
        if torch.cuda.device_count() != 1 or str(torch.cuda.get_device_properties(0).uuid) != gpu.removeprefix("GPU-"):
            raise ValueError("Require the leased physical GPU")
        executor, backend = load_executor(args, plan, cell)
        header.update(code_commit=git_revision(ROOT), gpu_uuid=gpu, backend_hash=backend,
                      seed=plan["seed"], context=plan["context"],
                      runtime={p: version(p) for p in ("torch", "triton", "sglang", "transformers")})
        seal(args.output / "binding.json", header)
        requests = [Request(f"coda-audit/{i}/{k}", records[k][0], 16) for i, k in enumerate(slots[0])]
        positions = {(r.request_id, len(r.prompt) + i) for r in requests[:2] for i in (1, 7, 15)}
        reference = None
        outputs, reports = {}, {}
        for name in ORDER:
            print("Coda target audit: " + name, flush=True)
            canonical_free_slot_placement(executor)
            spec = deepcopy(profiles[name])
            spec.update(bulk_execution=None, quiet_window=1)
            runtime = configure_execution(executor, cell, spec)
            audit = CodaTargetAudit(executor, positions if reference is None else reference.witnesses,
                                    reference=reference)
            with audit.attach():
                result, _ = run_arm(runtime, requests, spec["implementation"], 8,
                    target_depth=32, loopfill=spec.get("loopfill"),
                    forest=spec.get("config"), trace_admissions=False)
            outputs[name] = {rid: value.tokens for rid, value in result.requests.items()}
            reports[name] = audit.receipt()
            seal(args.output / f"{name}.json.gz", dict(audit=reports[name], outputs=outputs[name]))
            if name == "ar":
                reference = audit
        tokens_match = all(outputs[name] == outputs["ar"] for name in ORDER[1:])
        structural = all(report["structural_pass"] for report in reports.values())
        numeric = all(reports[name]["numerical_exact"] for name in ORDER[1:])
        comparable_finite = all(row.get("comparable") is True and row.get("finite") is True
            for name in ORDER[1:] for row in reports[name]["tensors"] + reports[name]["repeated_captures"])
        receipt = dict(kind="huginn-coda-target-audit-result-v1",
            status=("structural_or_output_failure" if not structural or not tokens_match else
                    "exact_captured_boundaries" if numeric else "numerical_difference_unclassified"),
            structural_pass=structural, output_tokens_match=tokens_match,
            captured_tensor_exact=numeric, comparable_finite_tensors=comparable_finite,
            kernel_attributed=False,
            universal_equivalence_established=False, speed_point=False,
            audit_sha256={name: digest(report) for name, report in reports.items()},
            # The user permits bounded numerical error in speed exploration.
            # Keep that permission separate from a claim of kernel attribution.
            performance_gate=bool(structural and tokens_match and comparable_finite),
            equivalence_claim_gate=bool(structural and tokens_match and numeric))
        seal(args.output / "result.json.gz", receipt)
        print(receipt, flush=True)
        return 0 if receipt["performance_gate"] else 2


def main():
    args = parser().parse_args()
    args.model, args.draft, args.workload = MODEL, 8, "independent"
    args.mem_fraction_static = .94
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
