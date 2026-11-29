"""Validate the complete correctness artifact for a formal shared A800 cell."""
from bench.common import digest


KIND = "shared_a800_correctness"
SCHEMA_VERSION = 2


def correctness_setup(setup):
    return dict(setup, repeats=1, mode="correctness_only", hf_reference_role="independent_token_reference",
                shared_ar_runs_per_case=1)


def require_passing_header(report):
    if not isinstance(report, dict) or (
        report.get("kind"), report.get("schema_version"), report.get("status")
    ) != (KIND, SCHEMA_VERSION, "ok"):
        raise ValueError("Formal timing requires a completed, passing A800 correctness artifact")


def verify_correctness(report, setup, cases, records):
    require_passing_header(report)
    expected = correctness_setup(setup)
    observed = report.get("setup", {})
    differing = sorted(key for key in expected.keys() | observed.keys()
                       if key not in observed or key not in expected or digest(observed[key]) != digest(expected[key]))
    if differing:
        raise ValueError(f"Correctness and timing settings differ: {', '.join(differing)}")
    checked = report.get("cases", [])
    if not cases or len(checked) != len(cases):
        raise ValueError("Correctness artifact does not cover the full frozen case list")
    arm_names = {"ar", *setup["methods"]}
    if report.get("passed_cases_by_arm") != dict.fromkeys(arm_names, len(cases)):
        raise ValueError("Not every requested method passed every correctness case")
    batch = setup["batch"]
    for case, proof in zip(cases, checked, strict=True):
        if tuple(proof.get("samples", ())) != case or len(case) != batch or "active_arm" in proof:
            raise ValueError("Correctness artifact does not preserve frozen case order and membership")
        arms = proof.get("arms", {})
        if arms.keys() != arm_names:
            raise ValueError(f"Incomplete arm coverage for {case}")
        targets = [(f"{key}/{i}", digest(records[key][0]), digest(records[key][1]))
                   for i, key in enumerate(case)]
        for arm, result in arms.items():
            rows = result.get("requests", ())
            if (any(result.get(field) is not True for field in ("full_batch", "hf_ar_match", "shared_ar_match",
                                                                 "strict_match"))
                    or result.get("max_forward_requests") != batch or result.get("recurrent_forwards", 0) < 1
                    or (batch > 1 and result.get("mixed_forwards", 0) < 1) or len(rows) != batch):
                raise ValueError(f"{arm} lacks full-batch/token proof for {case}")
            for row, (request_id, prompt_sha, target_sha) in zip(rows, targets, strict=True):
                if (row.get("request_id"), row.get("input_sha256"), row.get("output_sha256"),
                        row.get("output_tokens"), row.get("first_hf_ar_difference", True),
                        row.get("first_shared_ar_difference", True)) != (
                            request_id, prompt_sha, target_sha, setup["tokens"], None, None,
                        ):
                    raise ValueError(f"{arm} lacks exact token evidence for {request_id}")
