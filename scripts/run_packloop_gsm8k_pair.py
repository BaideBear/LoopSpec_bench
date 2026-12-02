"""Pair the shared AR and PackLoop on one frozen continuous BF16 GSM8K queue."""
import argparse
from collections import Counter
from hashlib import sha256
from math import isfinite
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.common import MODELS, ROOT, decode_json_bytes, digest, git_revision, project_path, read_json, write_json
from bench.recurrent.benchmark import token_difference
from bench.recurrent.matrix import CONFIG, OURO_DEPTH, sha256_file
from bench.recurrent.packloop import PackLoopEOQ
from bench.recurrent.packloop_controls import PAPER_CONTROLS, PAPER_WAVEFRONT_TAIL, paper_control_policy
from bench.recurrent.policies import GreedyPipeline
from bench.recurrent.runtime import Runtime
from scripts.freeze_packloop_gsm8k import CONCURRENCIES, CONTEXTS, MODEL_KEYS, OUTPUT_TOKENS, SET_SIZE
from scripts.diagnose_packloop_bf16_ar import read_bound
from scripts.preflight_packloop_gsm8k import audited_queue_run, load_shared_executor, verify_preflight
from scripts.run_packloop_gsm8k_hf import load_workload, reference_setup, verify_reference


REPEATS = 5
QUEUE_TOKEN_EVIDENCE = "packloop-shared-ar-token-evidence-v1"
TIMING_SCOPES = {
    "end-to-end": "end_to_end_closed_queue_prefill_decode_and_drain",
    "backlogged": "backlogged_after_initial_prefill_before_final_refill",
}


class BackloggedWindow:
    """Count emitted tokens between the two synchronized prefill boundaries."""

    def __init__(self, executor, requests, concurrency, synchronize, clock):
        self.executor = executor
        self.close = executor.close
        self.queue = tuple(r.request_id for r in requests)
        self.concurrency = concurrency
        self.synchronize, self.clock = synchronize, clock
        self.admitted = self.emitted = 0
        self.begin = self.end = None
        self.full_forward_observed = False

    def _mark(self):
        self.synchronize()
        return self.clock(), self.emitted, self.admitted

    def prefill(self, batch):
        first = not self.admitted
        after = self.admitted + len(batch)
        ids = tuple(p.request.request_id for p in batch)
        if (not batch or ids != self.queue[self.admitted:after]
                or first and len(batch) != self.concurrency):
            raise ValueError("Backlogged timing needs the original resident FIFO admission order")
        if after == len(self.queue):
            self.end = self._mark()
        readouts = self.executor.prefill(batch)
        self.admitted = after
        # Each complete greedy prefill yields exactly one first output token.
        self.emitted += len(batch)
        if first:
            self.begin = self._mark()
        return readouts

    def advance(self, batch):
        result = self.executor.advance(batch)
        if self.end is None and self.begin is not None and len({lane.key[0] for lane in batch}) == self.concurrency:
            self.full_forward_observed = True
            self.advance = self.executor.advance
        return result

    def retain(self, retention):
        self.executor.retain(retention)
        # AR and PackLoop commit one target output per verified input node,
        # including multiple consecutive commits from one speculative pass.
        self.emitted += len(retention.verified)

    def finish(self, expected_tokens):
        if self.admitted != len(self.queue) or self.emitted != expected_tokens or self.begin is None or self.end is None:
            raise ValueError("Backlogged timing did not account for the complete queue and token budgets")
        if not self.full_forward_observed:
            raise ValueError("Backlogged timing never advanced all resident requests in one forward")
        (t0, n0, a0), (t1, n1, a1) = self.begin, self.end
        seconds, tokens, refills = t1 - t0, n1 - n0, a1 - a0
        if not isfinite(seconds) or seconds <= 0 or not 0 < refills < tokens:
            raise ValueError("Backlogged timing needs decode and a refill before the last admission")
        return dict(seconds=seconds, output_tokens=tokens, refill_first_tokens=refills,
                    tokens_per_second=tokens / seconds, admitted_at_start=a0, admitted_at_end=a1,
                    full_forward_observed=True)


def queue_outputs(run, requests, concurrency):
    if run.max_forward_requests != concurrency or run.requests.keys() != {r.request_id for r in requests}:
        raise ValueError("Pair did not execute the entire queue at its claimed concurrency")
    outputs = {}
    for r in requests:
        row = run.requests[r.request_id]
        if row.stop != "length" or len(row.tokens) != r.max_new_tokens:
            raise ValueError(f"Output length or stop reason changed for {r.request_id}")
        outputs[r.request_id] = row.tokens
    return outputs


def differences(outputs, hf, ar=None):
    rows = []
    for rid, ids in outputs.items():
        hf_diff = token_difference(ids, hf[rid]) if hf is not None else None
        ar_diff = token_difference(ids, ar[rid]) if ar is not None else None
        if hf_diff is not None or ar_diff is not None:
            rows.append(dict(request_id=rid, first_hf_ar_difference=hf_diff, first_shared_ar_difference=ar_diff))
    return rows


def paired_queue(executor, requests, hf, concurrency, rows, *, make_packloop, synchronize,
                 peak_bytes, reset_peak, clock=perf_counter, timing_scope="end-to-end", diagnose_drift=False,
                 archived_ar=None, paired64=False, paper_baselines=False):
    ids = {r.request_id for r in requests}
    if (not 1 <= concurrency < len(requests) or rows < concurrency
            or len(ids) != len(requests) or (hf is None) != paired64 or (hf is not None and hf.keys() != ids)
            or paired64 and (diagnose_drift or archived_ar is not None)
            or any(r.arrival_tick or r.sampling is not None or r.eos_ids or r.max_new_tokens < 2
                   or hf is not None and len(hf[r.request_id]) != r.max_new_tokens for r in requests)
            or getattr(executor, "pass_timer", None) is not None):
        raise ValueError("Expected a resident FIFO greedy queue, a complete HF reference, and an idle executor")
    if diagnose_drift and timing_scope != "end-to-end":
        raise ValueError("A drift diagnostic does not take a timing scope")
    if archived_ar is not None and not diagnose_drift:
        raise ValueError("An archived AR preflight is only for an untimed drift diagnostic")
    if timing_scope not in TIMING_SCOPES or (timing_scope == "backlogged" and len(requests) <= 2 * concurrency):
        raise ValueError("Backlogged timing needs more than two full waves in the frozen queue")
    if paper_baselines and (not paired64 or timing_scope != "backlogged"):
        raise ValueError("PackLoop paper controls need single-pass backlogged timing")
    report = dict(status="mismatch", timing_scope=None if diagnose_drift else TIMING_SCOPES[timing_scope],
                  correctness={}, pairs=[],
                  paired_end_to_end_speedup=None, paired_backlogged_throughput_ratio=None)

    def run(arm, audit, queue=requests, scope=timing_scope):
        if arm == "ar":
            policy, controller, timer = lambda r: GreedyPipeline(r, OURO_DEPTH), None, None
        elif arm == "packloop":
            controller, timer = make_packloop(audit)
            policy = controller.make_policy
        else:
            policy, controller, timer = paper_control_policy(arm, OURO_DEPTH), None, None
        synchronize()
        reset_peak()
        executor.pass_timer = timer
        window = (BackloggedWindow(executor, queue, concurrency, synchronize, clock)
                  if not audit and scope == "backlogged" else None)
        try:
            start = clock() if not audit else None
            if audit:
                result, occupancy = audited_queue_run(
                    executor, queue, concurrency, rows, policy, batch_policy=controller,
                )
            else:
                result = Runtime(executor if window is None else window, concurrency, rows).run(
                    queue, policy, continuous=True, batch_policy=controller,
                )
                occupancy = None
            synchronize()
            seconds = clock() - start if start is not None else None
        finally:
            executor.pass_timer = None
        if seconds is not None and (not isfinite(seconds) or seconds <= 0):
            raise ValueError("Paired wall time must be finite and positive")
        if controller is not None and controller.mean_pass_seconds is None:
            raise ValueError("PackLoop did not observe any completed pass samples")
        outputs = queue_outputs(result, queue, concurrency)
        produced = sum(map(len, outputs.values()))
        packet = dict(output_sha256=digest(outputs), output_tokens=produced,
                      max_forward_requests=result.max_forward_requests, recurrent_forwards=result.forwards,
                      mixed_forwards=result.mixed_forwards,
                      loop_rows=sum(r.loop_rows for r in result.requests.values()),
                      peak_allocated_bytes=peak_bytes())
        if audit:
            packet["queue"] = occupancy
        elif window is not None:
            packet["backlogged"] = window.finish(produced)
        else:
            packet.update(seconds=seconds, tokens_per_second=produced / seconds)
        if timer is not None:
            packet.update(dropped_pass_samples=timer.dropped, mean_pass_seconds=controller.mean_pass_seconds)
        if audit and controller is not None:
            packet["admission_release_counts"] = dict(controller.release_counts)
        return outputs, packet

    if paired64:
        controls = PAPER_CONTROLS if paper_baselines else ()
        execution_order = ("ar", *controls, "packloop")
        for arm in execution_order:
            run(arm, False, requests[:concurrency], "end-to-end")
        report.update(timed_pairs_requested=1, reference_role="same_gpu_sglang_ar")
        order = ("ar", "packloop")
        outputs, raw = {}, {}
        for arm in execution_order:
            outputs[arm], raw[arm] = run(arm, False)
        ar_outputs = outputs["ar"]
        report["queue_token_evidence"] = dict(
            schema=QUEUE_TOKEN_EVIDENCE, ar=ar_outputs,
            overrides={arm: {rid: tokens for rid, tokens in outputs[arm].items() if tokens != ar_outputs[rid]}
                       for arm in execution_order[1:]},
        )
        drift = differences(outputs["packloop"], None, outputs["ar"])
        report["pairs"].append(dict(repeat=0, order=order, strict_match=not drift,
                                    arms={arm: raw[arm] for arm in order}, differences=drift))
        if not drift:
            if timing_scope == "backlogged":
                report["paired_backlogged_throughput_ratio"] = (
                    raw["packloop"]["backlogged"]["tokens_per_second"] / raw["ar"]["backlogged"]["tokens_per_second"]
                )
            else:
                report["paired_end_to_end_speedup"] = raw["ar"]["seconds"] / raw["packloop"]["seconds"]
            report["status"] = "ok"
        if controls:
            control_drifts = {arm: differences(outputs[arm], None, outputs["ar"]) for arm in controls}
            group = dict(execution_order=execution_order,
                         arms={arm: raw[arm] for arm in controls}, differences=control_drifts,
                         status="mismatch", fastest_baseline=None, throughput_ratio=None)
            if not drift and not any(control_drifts.values()):
                eligible = ("ar", *controls)
                fastest = max(eligible, key=lambda arm: raw[arm]["backlogged"]["tokens_per_second"])
                group.update(status="ok", fastest_baseline=fastest, throughput_ratio=(
                    raw["packloop"]["backlogged"]["tokens_per_second"] /
                    raw[fastest]["backlogged"]["tokens_per_second"]
                ))
            report["paper_schedule_controls"] = group
        return report

    shared, ar = run("ar", True)
    if archived_ar is not None and (
        digest(ar["queue"]) != digest(archived_ar["queue"])
        or {rid: digest(output) for rid, output in shared.items()}
        != {row["request_id"]: row["output_sha256"] for row in archived_ar["requests"]}
    ):
        raise ValueError("Shared AR no longer reproduces the archived queue and outputs")
    ar["differences"] = differences(shared, hf)
    report["correctness"]["ar"] = ar
    if ar["differences"] and not diagnose_drift:
        return report
    packed, spec = run("packloop", True)
    spec["differences"] = differences(packed, hf, shared)
    report["correctness"]["packloop"] = spec
    if diagnose_drift:
        # Keep enough evidence to reproduce the first divergence on the
        # complete original queue, including requests that agree with HF.
        report.update(
            status="diagnostic", diagnostic_only=True, kernel_attributed=False,
            output_token_ids={"ar": shared, "packloop": packed},
            drift_counts=dict(
                strict=sum(packed[rid] == ref and shared[rid] == ref for rid, ref in hf.items()),
                common_hf_drift=sum(packed[rid] == shared[rid] and shared[rid] != ref for rid, ref in hf.items()),
                method_vs_shared_ar=sum(packed[rid] != shared[rid] for rid in hf),
            ),
        )
        return report
    if spec["differences"]:
        return report
    for repeat in range(REPEATS):
        order = ("ar", "packloop") if repeat % 2 == 0 else ("packloop", "ar")
        raw = {}
        for arm in order:
            outputs, packet = run(arm, False)
            packet["differences"] = differences(outputs, hf, shared)
            raw[arm] = packet
        strict = all(not arm["differences"] for arm in raw.values())
        report["pairs"].append(dict(repeat=repeat, order=order, strict_match=strict, arms=raw))
        if not strict:
            return report
    if timing_scope == "backlogged":
        ratios = [pair["arms"]["packloop"]["backlogged"]["tokens_per_second"] /
                  pair["arms"]["ar"]["backlogged"]["tokens_per_second"] for pair in report["pairs"]]
        report["paired_backlogged_throughput_ratio"] = median(ratios)
    else:
        ratios = [pair["arms"]["ar"]["seconds"] / pair["arms"]["packloop"]["seconds"] for pair in report["pairs"]]
        report["paired_end_to_end_speedup"] = median(ratios)
    report["status"] = "ok"
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--cohort-sha256", required=True)
    parser.add_argument("--reference", type=Path, action="append", default=[])
    parser.add_argument("--reference-sha256", action="append", default=[])
    parser.add_argument("--model", choices=MODEL_KEYS, required=True)
    parser.add_argument("--context", type=int, choices=CONTEXTS, required=True)
    parser.add_argument("--sample-set", type=int, action="append", required=True)
    parser.add_argument("--concurrency", type=int, choices=CONCURRENCIES, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--width-sweep", type=Path, required=True)
    parser.add_argument("--sglang-memory-fraction", type=float)
    parser.add_argument("--timing-scope", choices=TIMING_SCOPES, default="end-to-end")
    parser.add_argument("--paper-baselines", action="store_true",
                        help="Also time wavefront, screened wavefront and Q=2/4 block controls in this job")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--diagnose-drift", action="store_true",
                      help="Check both arms even on HF mismatch; archive token IDs without timing pairs")
    mode.add_argument("--single-pass", "--paired64", dest="paired64", action="store_true",
                      help="One timed GSM8K queue pair, SGLang AR only (normal default)")
    mode.add_argument("--legacy-repeats", action="store_true",
                      help="Explicitly opt into the archived reference and repetition protocol")
    parser.add_argument("--ar-preflight", type=Path)
    parser.add_argument("--ar-preflight-sha256")
    parser.add_argument("--output", type=project_path, required=True)
    args = parser.parse_args()
    args.paired64 = not (args.legacy_repeats or args.diagnose_drift)
    if args.paper_baselines and (not args.paired64 or args.timing_scope != "backlogged"):
        parser.error("--paper-baselines requires single-pass backlogged timing")
    if args.sglang_memory_fraction is not None and (not args.paired64 or not 0 < args.sglang_memory_fraction < 1):
        parser.error("--sglang-memory-fraction requires single-pass mode and a fraction in (0, 1)")
    count = len(args.sample_set)
    reference_count = 0 if args.paired64 else count
    if (args.output.exists() or args.diagnose_drift and args.timing_scope != "end-to-end"
            or count != len(set(args.sample_set))
            or reference_count != len(args.reference) or reference_count != len(args.reference_sha256)
            or count * SET_SIZE <= args.concurrency * (2 if args.timing_scope == "backlogged" else 1)):
        parser.error("Choose a new output and disjoint sets with room for refill; "
                     "omit HF references for single-pass; legacy and diagnostic modes require one per set")
    if ((args.ar_preflight is None) != (args.ar_preflight_sha256 is None)
            or args.ar_preflight is not None and (not args.diagnose_drift or count != 1)):
        parser.error("An archived AR preflight requires a digest and a single diagnostic sample set")
    requests, references, hf = [], [], {}
    for i, sample_set in enumerate(args.sample_set):
        manifest, group = load_workload(args.assets, args.cohort, args.cohort_sha256, args.model,
                                        args.context, sample_set)
        setup = reference_setup(args.model, manifest, args.context, sample_set, args.cohort_sha256, group)
        if not args.paired64:
            path, checksum = args.reference[i], args.reference_sha256[i]
            outputs = verify_reference(read_bound(path, checksum), setup, group)
            if hf.keys() & outputs.keys():
                raise ValueError("Independent reference queues overlap")
            hf.update(outputs)
            references.append(dict(setup=setup, reference_sha256=checksum))
        requests.extend(group)
    archive = None
    if args.ar_preflight is not None:
        archive = read_bound(args.ar_preflight, args.ar_preflight_sha256)
        verify_preflight(archive, setup, requests, hf, args.concurrency, args.reference_sha256[0])
    setup = {key: value for key, value in setup.items() if key not in ("sample_set", "input_sha256", "request_count")}
    setup.update(sample_sets=args.sample_set, request_count=len(requests),
                 input_sha256=digest([(r.request_id, r.prompt) for r in requests]))

    import torch

    from bench.recurrent.packloop_calibrate import engine_identity
    from bench.recurrent.packloop_calibration import layout_costs
    from bench.recurrent.packloop_timing import CudaPassTimer
    from bench.recurrent.packloop_width import WIDTHS, verify_gsm8k_width

    if torch.cuda.device_count() != 1:
        raise ValueError("Pin exactly one physical GPU")
    executor, arena = load_shared_executor(args.assets / "models" / MODELS[args.model],
                                           args.context, args.concurrency, memory_fraction=args.sglang_memory_fraction,
                                           wavefront_tail=PAPER_WAVEFRONT_TAIL if args.paper_baselines else 0)
    identity = engine_identity(executor, args.model, manifest["manifest_sha256"], None)
    if archive is not None and (identity != archive["identity"] or arena != archive["arena"]):
        raise ValueError("Live engine or KV arena differs from the archived shared AR")
    calibration = args.calibration.read_bytes()
    width_sweep = args.width_sweep.read_bytes()
    cost = layout_costs(decode_json_bytes(args.calibration, calibration), identity=identity, depth=OURO_DEPTH,
                        draft_depth=1, block=8, require_measured_layouts=True)["packed"]
    cost.require_coverage(args.concurrency, args.context, args.context + OUTPUT_TOKENS - 1, WIDTHS)
    calibration_sha = sha256(calibration).hexdigest()
    narrow_at = verify_gsm8k_width(decode_json_bytes(args.width_sweep, width_sweep), identity, args.concurrency, args.context,
                                  read_json(CONFIG), calibration_sha=calibration_sha)

    def make_packloop(audit):
        timer = CudaPassTimer.for_device(executor.device)
        releases = Counter()

        def count(admission):
            releases[admission.release] += 1

        controller = PackLoopEOQ(OURO_DEPTH, 1, cost, narrow_at=narrow_at, device_pass_times=timer.completed,
                                 on_admission=count if audit else None)
        controller.release_counts = releases
        return controller, timer

    kind = "packloop-gsm8k-closed-queue-drift-v1" if args.diagnose_drift else "packloop-gsm8k-closed-queue-pair-v2"
    if args.paired64:
        kind = "packloop-gsm8k-closed-queue-single-pass-v2"
    provenance = dict(schema_version=1 if args.diagnose_drift or args.paired64 else 2,
                      kind=kind, setup=setup, fixed_a800_matrix=False, identity=identity,
                      git_commit=git_revision(ROOT), driver_sha256=sha256_file(Path(__file__)),
                      arena=arena, concurrency=args.concurrency, references=references,
                      calibration_sha256=calibration_sha, width_sweep_sha256=sha256(width_sweep).hexdigest(),
                      narrow_at=narrow_at,
                      **({"ar_preflight_sha256": args.ar_preflight_sha256} if archive is not None else {}))

    def save(current):
        write_json(args.output, dict(provenance, **current))

    with torch.inference_mode():
        report = paired_queue(executor, requests, None if args.paired64 else hf, args.concurrency, arena["mapping_rows"],
                              make_packloop=make_packloop, synchronize=torch.cuda.synchronize,
                              peak_bytes=torch.cuda.max_memory_allocated, reset_peak=torch.cuda.reset_peak_memory_stats,
                              timing_scope=args.timing_scope, diagnose_drift=args.diagnose_drift, archived_ar=archive,
                              paired64=args.paired64, paper_baselines=args.paper_baselines)
    save(report)
    print(f"{report['status']} with {len(report['pairs'])}/{1 if args.paired64 else REPEATS} timed pairs",
          flush=True)
    return 0 if report["status"] in ("ok", "diagnostic") else 1


if __name__ == "__main__":
    raise SystemExit(main())
