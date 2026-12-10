# A800 single-pass timing with shared SGLang AR

The default fixed-batch profile is `shared-a800-sglang-single-pass-v2`. Run
`python -m scripts.run_shared_a800_cell` with the usual model,
draft depth, batch, GPU and PackLoop calibration options. For `independent`,
pass `--paired64-cohort /absolute/path/to/cohort.json`. For `historical`, the
runner reads the canonical input manifest under `--assets`. Neither panel
uses Hugging Face generation or its archived output files.

For the mixed-batch budget, first run `python -m scripts.freeze_shared_a800_mixed64
--assets ASSETS --cohort COHORT --output PLAN`. Pass `--mixed64-plan PLAN SHA256`
to each cell and to `scripts.audit_single_pass_a800`. Each model, draft depth,
and workload shares 64 batch executions across the seven tiers. Each planned
execution records the ordered request IDs and model-specific input hashes.
The allocation cycles through ascending batch sizes and skips exhausted
tiers. Timing retains each tier's full batch and one shared AR per execution.
Use the plan-specific audit and plot for these runs.

After the main test suite finishes, `scripts.plan_loopfill_node_ablation`
freezes the existing cases at B=1/16/32/64 for the separate N=8/16/32/64 sweep.
`scripts.run_loopfill_node_ablation --plan-only` checks each cell without
leasing a card. The execution uses one same-card AR and the largest admitted
common KV arena. It measures each admitted N once per frozen group, reports
throughput, gamma and recurrent rows per decode token, and retains precheck,
CUDA OOM and child-signal evidence. The main run uses N=16 throughout.
`scripts.audit_loopfill_node_ablation` checks the frozen plan and the arm
receipts again and exports a CSV of metrics and failure signals. Pending arms,
failed arms and arms with token disagreements have no speedup entry.

- Each model, draft depth and workload uses 64 **distinct** frozen batch
  executions across all batch sizes. A group is timed once per method, with one full-depth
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

For a failed calibration followed by a terminal retry, pass
`--calibration-retry ORIGINAL RETRY` to `scripts.audit_single_pass_a800`.
The audit checks that the original never started timing and that both attempts
bind the same physical GPU, inputs, upstream pins and benchmark arguments.
The KV budget and generated calibration paths may differ. Coverage retains
the original failure in the cell's `original_calibration_failure` field and
counts the retry as the cell's single outcome.
For older calibration receipts marked as generic failures, pass
`--archived-calibration-signals FILE.json` with the captured stage, receipt
digest, and explicit failure evidence. The auditor verifies the exact
stage log, offset and digest before exporting a memory classification.
It preserves the evidence with the failed cell or its recovered outcome.
For the older Huginn depth-4 CLI rejection, use
`--draft-cli-retry ORIGINAL RETRY`. The audit requires the parser's
specific error, the same worker arguments, the same GPU, and the original
sealed tuning artifacts. It retains the failed receipt alongside the
corrected run.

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

`scripts.huginn_packloop_cost_surface --single-pass-cohort COHORT --mixed64-plan
PLAN SHA256` prepares the remaining knots for that same B=64 workload.
`scripts.measure_huginn_packloop_grid --supplemental` measures the uncovered
indices, optionally in disjoint ranges. `scripts.audit_huginn_b64_surface`
reopens the CUDA receipts and joins them with the holdout anchors pinned to
their producer revisions. It reports unresolved indices and holdout errors.
For compact native Huginn B=64, pass the complete surface audit as
`scripts.run_shared_a800_cell --calibration AUDIT --width-sweep SWEEP` with the
same mixed64 plan and a same-card width sweep. Historical cells use
`--huginn-share-prompt-kv` across all arms. The runner rechecks the checkpoint,
GPU, layout and exact timed groups, and binds the shared prompt when costing
the active decode batch. The same-card AR check still gates published speedups.

For the shortened Huginn B=64 run, `--approximate-packloop-costs` permits a partial
historical surface and reuse across identical A800-SXM4-80GB cards with the same
engine identity. Missing historical points use the nearest measured shape in
normalized prefix length, active request count, total progress and peak progress.
The original surface stays partial. The timing receipt and performance export
record measured and estimated point counts and both GPU UUIDs for PackLoop.
Measured throughput still comes from the full frozen batch on the same physical
GPU as its AR baseline. The estimated cost surface has no validated error bound.

Full paper workloads in `scripts.run_specbench_shared` and
`scripts.run_packloop_gsm8k_pair` also default to single-pass. `--single-pass`
remains an explicit spelling of the default in all three runners. The
archived repeated-timing protocol requires `--legacy-repeats`. AR and the
method each replay the full frozen conversation corpus or selected GSM8K
queue once. Concurrency, refill, coupled draws (SpecBench), and timing
boundaries are unchanged. A mismatch withholds the speedup.
For SpecBench, `scripts.audit_specbench_single_pass` reopens the paired receipt
with the frozen inputs and expected GPU. It recomputes throughput and checks
concurrency and completion order. Current receipts archive one set of shared
token IDs on exact agreement, which also lets the audit reconstruct follow-up
prompts. Archived exact pairs with fingerprints alone retain that evidence level.
`scripts.run_specbench_shared --kv-logical-slots SLOTS` can cap the live KV pool
for both arms on one card. It keeps every frozen input, the requested
concurrency, the context length and the generation budget. If requests exceed
this shared pool, the receipt records a KV capacity rejection with its phase
and no throughput ratio. The auditor records the chosen arena in each report.
For PackLoop, `python -m scripts.run_packloop_gsm8k_band` reuses one BF16
calibration and held-out width sweep across the eligible batch sizes for one
model and initial context. Use `--dry-run` to verify the frozen cohort and
report each requested tier's KV-only budget before CUDA allocation. The
backlogged pair uses the smallest number of disjoint 64-request sets that
keeps the queue longer than twice the batch size. `band.json` distinguishes
a planned capacity rejection, a tuning failure, and a measured pair outcome.
For a fresh run after a KV-pool rejection, `--sglang-memory-fraction`
sets one explicit budget for calibration, width selection and the timed
arms. The plan keeps the original batch tiers, input sets and capacity
prechecks. The band auditor checks and exports the budget with the result.
Use `python -m scripts.audit_packloop_gsm8k_bands --assets ASSETS --cohort
COHORT --cohort-sha256 SHA --band DIRECTORY --output AUDIT --csv CSV`
(repeat `--band`) to export the full 42-tier status table and recompute
backlogged throughput versus shared SGLang AR from sealed pairs. Missing,
mismatched and memory-failed tiers have no ratio. By default this is not a
comparison against the paper's alternative schedulers. Add
`--paper-baselines` to a new band (or backlogged single-pass pair) to time
WaveFront, screened WaveFront and round-based blocks with Q=2/4 on the
same executor and frozen queue. The shared KV arena reserves three extra
slots per request for WaveFront draft positions beyond the output budget.
The generation limit and frozen inputs stay fixed. Each arm is measured once. A separate
ratio divides PackLoop throughput by the maximum among the four controls
and AR only if every arm matches the shared AR output fingerprint. A failed
control does not erase an independently valid AR ratio. These are §5.1
schedule controls, not a claim to reproduce the authors' engine, hardware,
or significance estimates.
The audit's A800 grid summary reports the number of eligible load points
for each denominator. It computes a median only once every load point has
a terminal result in the supplied receipts. Rerun the audit with any
completed recoveries before publishing the grid median. One timed pair
per load point does not provide a paired significance interval.
For a sealed WaveFront KV failure during warmup, the band auditor accepts
`--warmup-retry ORIGINAL RETRY` with the original `--band`. It binds the retry
to the same tuning, input queue and physical GPU, and keeps the original
failure in the report.
Use `--timed-retry ORIGINAL RETRY` if the KV arena ran out during formal
timing and the original receipt contains no completed pair. The audit
checks the traceback phase and retains the failed attempt with its
original receipt and log digests. A retry uses one new shared AR and one
execution of each paper control on the same frozen queue and GPU, with
the same tuning and the shared WaveFront tail reserve.
New single-pass GSM8K receipts keep the shared AR outputs once and record a
method's tokens only for divergent requests. The band audit rebuilds the
output fingerprints and first differing token and marks these receipts
`verified`. Earlier receipts include the runner's comparison and whole-queue
output fingerprints, which the audit labels `fingerprint_only`. The grid
summary counts both evidence levels among accepted load points. Add `--mismatch-worklist
FILE.json.gz` to export frozen input digests, prefixes and token evidence for
replay.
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
Method-only replay uses the sampler recorded in the pinned pair. For fixed
CDF, it uses the integer sampler for the single-row check and verifies the
exact integer cut for each archived uint24 draw. Huginn supports readout
replay. Committed-node and causal KV tracing in this tool require Ouro.

### LoopFill single-request decode workload

[LoopFill Tables 2 and 8](https://arxiv.org/html/2611.19649v1#S5) use BF16,
concurrency 1, temperatures 0 and 1, and up to 512 generated tokens. The
A800 reduced runner takes 64 distinct input cases in total, with 10 from
GSM8K and 9 from each other dataset. It uses the three existing matrix data
files under `--assets`, the pinned SpecBench source (first turns), the
[`bbh/` directory](https://github.com/suzgunmirac/BIG-Bench-Hard/tree/9ee07bd481feebf959a6b59d61ea57bdcf30964d/bbh),
the decompressed [EvalPlus MBPP+ v0.2.0](https://github.com/evalplus/mbppplus_release/releases/tag/v0.2.0),
and [`dev.json` and `tables.json`](https://github.com/taoyds/spider/tree/b7b5b8c890cd30e35427348bb9eb8c6d1350ca7c/evaluation_examples/examples)
from Spider 1.0. The freezer checks source hashes and published split sizes
before selecting prompts. Spider inputs include table and key definitions.
All three checkpoints use their native chat templates. Prompt formatting,
first-turn selection and the empty per-dataset history at run start are
local evaluation choices.

```bash
python -m scripts.freeze_loopfill_decode --assets "$assets" --bbh "$bbh_dir" \
  --mbppplus "$mbpp_jsonl" --specbench "$specbench_jsonl" \
  --spider-dev "$spider_dev" --spider-tables "$spider_tables" --output "$cohort"
python -m scripts.run_loopfill_decode --assets "$assets" --cohort "$cohort" \
  --cohort-sha256 "$cohort_sha256" --model ouro-1.4b --temperature 0 \
  --gpu 7 --output results/loopfill_decode/ouro14-t0.json.gz
```

The runner measures full-depth AR and LoopFill once per case, in alternating
order, on the leased GPU. It synchronizes at the prefill and completion
boundaries, excludes warm-up and prefill, and includes decode-time scheduling
and retrieval. The sampled arm pair uses `--temperature 1` and the shared
fixed-point CDF. Huginn requires `--huginn-backend-root`. `--plan-only`
checks frozen inputs, `--resume` preserves complete case pairs, and
`--audit-only` recomputes a sealed run, including token mismatch evidence.
A dataset with any unexplained token discrepancy has an empty ratio. The
mean is the arithmetic mean over all seven eligible dataset ratios.
The reduced A800 results, full SpecBench throughput, and the authors'
full-corpus L20X decode benchmarks use separate reports.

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
admission. Use `--runtime-admission-retry ORIGINAL RETRY` for compact Huginn
when runtime initialization rejected the KV allocation before a timing
checkpoint. A retry keeps the same physical GPU, execution code, sealed
tuning and frozen inputs, and raises the SGLang static memory fraction. For
a depth-4 attempt that first needed the CLI fix, pass `--draft-cli-retry OLD
ORIGINAL` as well. The coverage JSON records each prior failure and uses
the last receipt for the cell's timing verdict.
Add `--compact-huginn-calibration-gpu GPU --cohort COHORT` when
the pending Huginn cells use the homogeneous compact calibration with a
saved width sweep and no existing calibration. The auditor reconstructs
the frozen context bound and KV requirement and labels infeasible missing
cells `kv_capacity_precheck`; actual terminal receipts take precedence.
An exit signal such as `SIGKILL` alone does not prove OOM. None
of these outcomes is entered as a performance point.
The PackLoop band preserves the failed stage and its receipt digest. Its
status CSV includes `KV_CAPACITY_PRECHECK` with the planned runtime and
calibration KV sizes and the device capacity for pre-admission rejections.
A standalone LoopFill SpecBench run writes `status: failed` and a `failure`
object with the stage, classification and original memory error, even when
model loading fails before any timings are available. It still exits
nonzero and does not publish a throughput ratio.

For the Ouro-1.4B batch curves, pass `--single-pass-coverage COVERAGE
--single-pass-coverage-sha256 SHA256 --output CHART` to
`python -m scripts.plot_shared_a800_batch_speedup`. The default is the
historical panel. Use `--workload independent` to read the independent panel's
disjoint requests and its own frozen count at each tier. The chart, PDF and CSV
use only accepted points. A gap breaks that method's line, and a different
GPU or execution environment also starts a new segment.
