# Shared baseline fidelity review

Review date: 2026-11-30. The three cross-reviewers were GLM-5.3 Flash
(WaveFront and LoopCache), DeepSeek Flash (LoopSpec and CopyLoop), and GPT-6.2
Astra (LoopFill and PackLoop). The original matrix checked real full-batch
forwards against both shared AR and independent HF AR. The table and targeted
checks below record that review and its follow-up evidence.

The current [A800 timing protocol](paired64_a800.md) freezes 64 batch
executions across the seven batch sizes for each model, draft depth, and
workload panel. Each execution uses one full-depth SGLang AR result on the
same GPU for all nine method configurations. Current timing requires real
full-batch forwards and compares outputs with the shared AR. The historical
HF comparisons below remain useful for diagnosing backend differences.
Attribution of a token discrepancy to a kernel requires a replay that
isolates the numerical change.

The 2026-12-03 fixed-batch audit accepted 80 of 84 cells. It covered all
56 Ouro cells and 24 Huginn cells through B=32. Across the accepted cells,
738 timed full-depth AR batch executions served as the shared denominator
for 6,642 matched method-by-batch comparisons. The nine methods matched
96,660 request outputs, counting concurrent copies in the historical panel
as separate executions. The audit verifies the actual forward request count,
the frozen input order and output fingerprints, and the AR denominator
within each physical GPU. The four remaining Huginn B=64 cells were initially
marked as calibration capacity prechecks. The accepted cells and failure
categories are recorded in
`/gx/LoopSpec_bench_huginn_recovery_audit_9d97c29.jaEiDObk/repo/results/fixed-matrix-with-depth-four-recovery/20261203_081714_967393/coverage.json`
with SHA-256
`36781b4e4aa8aa30a5a333ad25f4e01c139ddbdc437799e1c3456e354478ff12`.

The common runner loads the LoopSpec recurrent-state adapter into SGLang
`ModelRunner` and uses its Triton attention and KV slot pools. Timed fixed
batches run in deterministic eager mode with CUDA Graph replay, overlap
scheduling, and RadixCache disabled. SpecBench runs 128-token prefill chunks
through the shared runtime. [Runner settings](../bench/recurrent/sglang_ouro.py)
· [SpecBench settings](../scripts/run_specbench_shared.py)

A CPU rerun on matrix revision `d42bb17` used the four recorded upstream
commits. It passed 54 tests across the six methods and their shared runtime.
Three CUDA-specific tests were skipped in that rerun.

A follow-up on clean `main` revision `c4ef070` used the same four upstream
pins in both the local and original A800 Python environments. Each run
passed 51 tests across the six methods, the shared runtime, the LoopFill
decode evaluator, and the N-ablation auditor. Each skipped two CUDA-only
tests.

The [Ouro-1.4B depth-1 curves](benchmarks/shared_a800_mixed64_20261202/README.md)
include execution manifests, timing receipt digests, and separate results
for repeated and disjoint requests. LoopFill's sampled SpecBench and
decode-only experiments and PackLoop's steady-state refill experiment
measure the shared AR within each workload. PackLoop additionally reports
throughput against the fastest validated schedule at each load point.

| Baseline | Current evidence | Remaining fidelity checks |
| --- | --- | --- |
| WaveFront | The [pinned fixed-batch differential](../tests/test_recurrent_wavefront.py) matches lane traces, tokens, acceptances and rollbacks at depths/strides `(4,1)`, `(4,2)`, `(8,2)`. WaveFront now uses one Huginn coda timeline with target-only prefill, matching the [pinned backend](../third_party/wavefront-decoding/src/decoding/huginn_blocks_batch.py). The [three-request CPU coda differential](../tests/test_recurrent_sglang_huginn.py) checks causal reads through rollback. The real-weight A800 comparison below confirms the intended layout and separates the longer-run AR mismatch. | Full 128-token Huginn agreement with independent HF AR remains unverified. |
| LoopSpec single/dual | [Pinned cycle comparisons](../tests/test_recurrent_loopspec.py) cover q1 acceptance, q2 acceptance, duplicate q2 suppression and misses. A new [Huginn coda oracle](../tests/test_recurrent_sglang_huginn.py) also checks physical slots at each executed depth against shared AR in a heterogeneous batch. | The old allocation of 49 rows per request rejected a legal depth-8, stride-1, q2-at-2 schedule. The arena now takes the pinned schedule's live-row bound into account; the 54-row counterexample matches upstream output. The allocation sizes of the frozen A800 matrix are unchanged. |
| CopyLoop | [Pinned comparisons](../tests/test_recurrent_copyloop.py) cover continuation candidates, selected and discarded groups, and truncation/overflow counts. The Huginn coda oracle covers CopyLoop with and without q2. The A800 overflow regression below compares real Ouro readouts and committed KV after serializing the same chain groups as the pinned implementation. | The frozen matrix does not trigger the overflow; the regression is not a throughput comparison. |
| LoopCache M1/M2/M3 | The [M1](../tests/test_recurrent_loopcache.py) and [cyclic](../tests/test_recurrent_loopcache_cyclic.py) oracles compare greedy transitions with the public batch code. The cyclic Huginn CPU test uses three requests, depth 32, and both draft depths 8 and 16. It checks every coda prefix/tail/write mask and each phase's committed output, covering overlapping transient rows, rollback after transient coda readout, final trusted writes, and the M3 own-depth route. | This differential uses synthetic logits and a stubbed attention kernel. It does not test real Huginn weights, CUDA arithmetic, or CUDA Graph cost; those checks remain separate. |
| LoopFill | The greedy and sampled paths implement the disclosed dual-source tree. On A800, all four scheduled SpecBench runs verified 560 turns each against shared SGLang AR. Ouro-1.4B B=2 and Ouro-2.6B B=16 delivered 1.92× and 1.13× AR throughput. Huginn-3.5B B=8 and B=16 delivered 0.64× and 0.43×. Each used BF16, temperature 1, 128-token prefill chunks, and a 1,024-token output cap. The reduced single-request runs report decode time. [Audited workloads](closed_source_fidelity_audit.md) | The original L20X comparison covers additional settings. The shared path uses fixed `c=0.7`. The paper specifies an online update for `c` and leaves the update rule undisclosed. |
| PackLoop | Targeted checks compare the two adaptive layouts. The fixed-batch matrix times actual packed execution and verifies it against shared AR. Cost calibration and width selection run before timing. The continuous BF16 GSM8K run also checks the queue output of each timed paper control. [Audited workloads](closed_source_fidelity_audit.md) | Physical KV reads and L2/DRAM traffic require device measurements under matched packed and split admission traces. The paper's Appendix D predicts Huginn throughput with trace replay. |

## Targeted A800 checks

- **Huginn WaveFront coda:** GPU 5, two distinct requests, draft depths 8 and 16. The corrected paths write only one coda timeline, including target-only prefill; the legacy paths exercise distinct timelines. All paths match both AR references at 12 tokens. At 24 tokens, all four WaveFront variants match the shared AR, but `gsm8k:0` first deviates from independent HF at zero-based index 20 (6500 vs 9262) in the shared AR and all four variants. This check does not establish losslessness against HF at 128 tokens. Artifacts: `/gx/LoopSpec_bench_main_06dd2c6.M8txiQOK/repo/results/huginn_wavefront_coda.TQlJd4TE/`.
- **CopyLoop chain overflow:** GPU 5, Ouro-1.4B, two concurrent requests. At strides 1 and 2, serialized and unsplit frontiers peak at 156 and 162 rows, respectively. Real model readouts, all 12 committed KV rounds, and retentions match between layouts; the synthetic acceptance trace also matches the pinned scheduler. Artifact: `/gx/LoopSpec_bench_copyloop_overflow.fopnqK41/repo/results/copyloop_cuda_overflow.Yccd8iqq/worker.log` (SHA-256 `24d579fc256e8957376f0735c7aa3dc3574f22e410cd66b299135854d23429ce`).

These checks do not authorize changing or relabeling already-running timing artifacts. Fixes that change executed method behavior require new correctness proofs and measurements for the affected runtime profile.
