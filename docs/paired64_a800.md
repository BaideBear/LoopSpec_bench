# A800 single-pass timing with shared SGLang AR

The default fixed-batch profile is `shared-a800-sglang-single-pass-v2`. Run
`python -m scripts.run_shared_a800_cell` with the usual model,
draft depth, batch, GPU and PackLoop calibration options. For `independent`,
pass `--paired64-cohort /absolute/path/to/cohort.json`. For `historical`, the
runner reads the canonical input manifest under `--assets`. Neither panel
uses Hugging Face generation or its archived output files.

- Each model, draft depth, workload and batch size uses at most 64 **distinct**
  frozen batch groups. A group is timed once per method, with one full-depth
  SGLang AR execution shared by all methods. All arms use the same physical
  GPU, inputs, and output budgets. The arm order reverses on alternating cases.
- Selection uses a seeded shuffle per dataset and round-robin sampling over
  GSM8K, MATH-500 and HumanEval. If fewer than 64 groups exist, each runs
  once, without padding the execution count. For example, the independent
  panel at `B=64` has two groups per dataset and measures six groups in total.
- Every recorded method must agree request by request with the AR output,
  and all arms must execute a real full-batch forward. A method that diverges
  has no speedup entry. Correctness covers the timed groups, not every prompt
  in a larger corpus.
- `single-pass.json.gz` stores one complete record per timed group, plus
  throughput, decode throughput, mean TTFT and mean TPOT. The short
  four-token warm-up per arm is excluded. A resumed process skips already
  committed groups.
- New runs record full AR and method token IDs only for divergent requests,
  after the arm timings finish. The auditor verifies both output hashes and
  the first difference against the frozen batch and lane order. Add
  `--mismatch-worklist FILE.json.gz` to export these replay inputs. Older
  receipts may have only a first difference and hashes and show `witnesses:
  null` in the worklist; neither kind of record attributes a kernel error
  or makes a mismatching method eligible for a speedup.

This profile does not amend any existing artifacts. Fixed
batch results are also separate from continuous LoopFill and PackLoop paper
workloads; a fixed-batch ratio does not establish a reproduction of either
paper's reported speedup.

Before GPU admission, `python -m scripts.plan_shared_a800_capacity --assets ASSETS
--cohort COHORT --gpu GPU --output PLAN` budgets the fixed-batch matrix from
the same frozen inputs, without loading HF outputs. It reports the timed
case count separately from the full-panel KV reservation. For compact Huginn,
it also shows historical prompt KV sharing as an alternative and reports
homogeneous PackLoop calibration separately. These are KV size estimates,
not measured peak memory or correctness results.

For the Huginn `B=64` alternative, use `python -m
scripts.plan_huginn_ragged_calibration --assets ASSETS --single-pass-cohort
COHORT --include-progress-shapes --output PLAN`. This binds the original
64-request groups, their order and per-lane contexts to the same frozen
inputs as timing. It preserves four independent recurrent KV banks; only
identical immutable prompts may share KV in the historical panel. The
result is a CPU allocation plan, not a CUDA calibration or an OOM verdict.

Full paper workloads in `scripts.run_specbench_shared` and
`scripts.run_packloop_gsm8k_pair` also default to single-pass. `--single-pass`
remains an explicit spelling of the default in all three runners. The
archived repeated-timing protocol requires `--legacy-repeats`. AR and the
method each replay the full frozen conversation corpus or selected GSM8K
queue once. Concurrency, refill, coupled draws (SpecBench), and timing
boundaries are unchanged. A mismatch withholds the speedup.
For PackLoop, `python -m scripts.run_packloop_gsm8k_band` reuses one BF16
calibration and held-out width sweep across the eligible batch sizes for one
model and initial context. Use `--dry-run` to verify the frozen cohort and
report each requested tier's KV-only budget before CUDA allocation. The
backlogged pair uses the smallest number of disjoint 64-request sets that
keeps the queue longer than twice the batch size. `band.json` distinguishes
a planned capacity rejection, a tuning failure, and a measured pair outcome.
Use `python -m scripts.audit_packloop_gsm8k_bands --assets ASSETS --cohort
COHORT --cohort-sha256 SHA --band DIRECTORY --output AUDIT --csv CSV`
(repeat `--band`) to export the full 42-tier status table and recompute
backlogged throughput versus shared SGLang AR from sealed pairs. Missing,
mismatched and memory-failed tiers have no ratio. By default this is not a
comparison against the paper's alternative schedulers. Add
`--paper-baselines` to a new band (or backlogged single-pass pair) to time
WaveFront, screened WaveFront and round-based blocks with Q=2/4 on the
same executor and frozen queue. Each arm is measured once. A separate
ratio divides PackLoop throughput by the maximum among the four controls
and AR only if every arm matches the shared AR output fingerprint. A failed
control does not erase an independently valid AR ratio. These are §5.1
schedule controls, not a claim to reproduce the authors' engine, hardware,
or significance estimates.
For a SpecBench mismatch, `scripts.audit_specbench_drift --method-only` takes
the frozen cohort and pinned pair report, without HF reference arguments.
It reconstructs each arm's causal inputs, separates changed follow-up inputs
from same-prefix token differences, and ranks witnesses by completion order
for GPU replay. It does not certify any difference as kernel drift.
To replay those witnesses, run `scripts.replay_specbench_shared_sampling`
with `--method-only --comparison loopfill_vs_shared_ar
--through-selected-turns`; the matching `scripts.audit_specbench_method_replay
--method-only` audit also needs no HF outputs. `--plan-only` verifies the
frozen inputs and archived disagreements offline. Executing the replay
still requires the original GPU, host, runtime and execution snapshot.
The replay audit reports `same_logits_different_sampler_cdf` when the
emitting readouts share a logits fingerprint and single-row sampler result,
while the serving sampler records different total masses at the same draw.
Two archived Ouro-1.4B B=2 witnesses showed this pattern. PyTorch 2.11
[dispatches different CUDA scans](https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/cuda/ScanUtils.cuh#L415-L435)
for single- and multi-row CDFs.
`scripts.run_specbench_shared --fixed-cdf` is a separate sampled,
SGLang-only protocol. It preserves the per-position uint24 draws, rounds
normalized FP32 exponential weights to multiples of 2⁻⁴⁴, and accumulates
them as exact 64-bit integers. The same draw and weights are invariant to
integer addition order. Reports identify this sampler separately. Qualify
the CUDA row-layout test and the sampled pair before using it for throughput.

Use `python -m scripts.audit_single_pass_a800 --assets ASSETS --pipeline CELL
--output COVERAGE --performance-csv CSV` to verify terminal fixed-batch
receipts and export results. Repeat `--pipeline` for each cell and provide
`--cohort` for independent cells. The auditor reconstructs the frozen
schedule and throughput from the recorded arms, and excludes mismatched
methods from the CSV. It never combines single-pass and legacy timing.
Use `--failed-pipeline DIRECTORY` and `--status-csv CSV` to include failure
signals. `cuda_oom` requires an explicit CUDA allocation error from the
failed attempt. `kv_capacity_rejected` is a runtime pool-size check, and
`KV_CAPACITY_PRECHECK` identifies an oversized planned calibration before
admission. Add `--compact-huginn-calibration-gpu GPU --cohort COHORT` when
the pending Huginn cells use the homogeneous compact calibration with a
saved width sweep and no existing calibration. The auditor reconstructs
the frozen context bound and KV requirement and labels infeasible missing
cells `kv_capacity_precheck`; actual terminal receipts take precedence.
An exit signal such as `SIGKILL` alone does not prove OOM. None
of these outcomes is entered as a performance point.
The PackLoop band preserves the failed stage and its receipt digest. A
standalone LoopFill SpecBench run writes `status: failed` and a `failure`
object with the stage, classification and original memory error, even when
model loading fails before any timings are available. It still exits
nonzero and does not publish a throughput ratio.

For the Ouro-1.4B historical panel, pass `--single-pass-coverage COVERAGE
--single-pass-coverage-sha256 SHA256 --output CHART` to
`python -m scripts.plot_shared_a800_batch_speedup`. The chart, PDF and CSV
use only accepted points. A gap breaks that method's line, and a different
GPU or execution environment also starts a new segment.
