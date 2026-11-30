# Shared baseline fidelity review

Review date: 2026-11-30. The three cross-reviewers were GLM-5.3 Flash
(WaveFront and LoopCache), DeepSeek Flash (LoopSpec and CopyLoop), and GPT-6.2
Astra (LoopFill and PackLoop). The checked-in A800 matrix requires a real
full-batch forward and exact tokens against both shared AR and independent HF
AR. Those gates do not prove matching cache topology, kernel cost, or original
paper speedups.

| Baseline | Current evidence | Remaining fidelity checks |
| --- | --- | --- |
| WaveFront | The [pinned fixed-batch differential](../tests/test_recurrent_wavefront.py) matches lane traces, tokens, acceptances and rollbacks at depths/strides `(4,1)`, `(4,2)`, `(8,2)`. WaveFront now uses one Huginn coda timeline with target-only prefill, matching the [pinned backend](../third_party/wavefront-decoding/src/decoding/huginn_blocks_batch.py). The [three-request CPU coda differential](../tests/test_recurrent_sglang_huginn.py) compares every causal read against the native scheduler, including shallow writes replaced by verification and paths discarded by rollback. | Compare the corrected and legacy physical coda layouts on the same A800 with real Huginn weights and both AR references. Older separate-timeline Huginn results do not validate the corrected route. |
| LoopSpec single/dual | [Pinned cycle comparisons](../tests/test_recurrent_loopspec.py) cover q1 acceptance, q2 acceptance, duplicate q2 suppression and misses. A new [Huginn coda oracle](../tests/test_recurrent_sglang_huginn.py) also checks physical slots at each executed depth against shared AR in a heterogeneous batch. | The old allocation of 49 rows per request rejected a legal depth-8, stride-1, q2-at-2 schedule. The arena now takes the pinned schedule's live-row bound into account; the 54-row counterexample matches upstream output. The allocation sizes of the frozen A800 matrix are unchanged. |
| CopyLoop | [Pinned comparisons](../tests/test_recurrent_copyloop.py) cover continuation candidates, selected and discarded groups, and truncation/overflow counts. The Huginn coda oracle covers CopyLoop with and without q2. | The old port sent all 81 rows of an over-cap frontier in one call. It now executes full chains in pinned order, batching corresponding calls across requests and committing after the entire frontier. The counterexample matches the native physical trace and tokens in CPU replay at strides 1 and 2; the CUDA overflow path is not yet validated. The frozen matrix does not trigger this overflow. |
| LoopCache M1/M2/M3 | Existing [M1](../tests/test_recurrent_loopcache.py) and [cyclic](../tests/test_recurrent_loopcache_cyclic.py) oracles cover the greedy state transitions against public batch code. No token-level transition mismatch was found by the review. | Compare Huginn M2/M3 with the public **batch** scheduler, including a rejected branch with transient coda rows and final committed writes. The handcrafted coda test and Ouro cyclic comparison do not cover that end to end. |
| LoopFill | The greedy and sampled shared paths implement the disclosed dual-source tree. The separate [paper workload](loopfill_reproduction.md) calls for BF16, temperature 1, 128-token prefill chunks and a 1,024-token output cap on SpecBench. This is not the fixed A800 greedy matrix. | Sampled full-corpus GPU results and the original L20X performance comparison are absent. Online retrieval history is distinct from an online update of suffix weight `c`; the shared path still uses fixed `c=0.7`. Any reconstruction of the undisclosed updater must be labeled as such. |
| PackLoop | The matrix validates both adaptive layouts and times actual packed execution. Cost calibration and width sweep run separately from the frozen workload. | Token-loop cells are not KV reads. Replay the same admission trace in both layouts, count physical reads/calls and measure L2/DRAM traffic. The paper's closed-loop BF16 context grid and Appendix D Huginn trace replay are separate from the A800 matrix. |

The two non-matrix width counterexamples were independently reproduced on CPU.
They do not authorize changing or relabeling already-running A800 timing
artifacts. Fixes that change executed method behavior require new correctness
proofs and measurements for the affected runtime profile.
