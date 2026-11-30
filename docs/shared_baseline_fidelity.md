# Shared baseline fidelity review

Review date: 2026-11-30. The three cross-reviewers were GLM-5.3 Flash
(WaveFront and LoopCache), DeepSeek Flash (LoopSpec and CopyLoop), and GPT-6.2
Astra (LoopFill and PackLoop). The checked-in A800 matrix requires a real
full-batch forward and exact tokens against both shared AR and independent HF
AR. Those gates do not prove matching cache topology, kernel cost, or original
paper speedups.

| Baseline | Current evidence | Remaining fidelity checks |
| --- | --- | --- |
| WaveFront | The [pinned fixed-batch differential](../tests/test_recurrent_wavefront.py) calls the native union scheduler once with three requests. It matches the shared lane trace, union statistics, tokens, draft decisions and rollbacks at depths/strides `(4,1)`, `(4,2)`, `(8,2)`. Requests finish at different ticks. | For Huginn, the [pinned backend](../third_party/wavefront-decoding/src/decoding/huginn_blocks_batch.py) pre-fills only the final-depth coda and uses one coda KV timeline per request. The shared Huginn executor currently keeps separate timelines. This is a cache/work difference, even if greedy tokens happen to match. Compare the two layouts on the same GPU before timing the original topology. |
| LoopSpec single/dual | [Pinned cycle comparisons](../tests/test_recurrent_loopspec.py) cover q1 acceptance, q2 acceptance, duplicate q2 suppression and misses. A new [Huginn coda oracle](../tests/test_recurrent_sglang_huginn.py) also checks physical slots at each executed depth against shared AR in a heterogeneous batch. | A legal depth-8, stride-1, q2-at-2 trace reaches 54 live rows, while `arena_geometry` reserves 49 rows per request when only LoopSpec dual is selected. The shipped draft settings do not exercise this failure. Generalizing the runtime requires deriving the lease from the schedule. |
| CopyLoop | [Pinned comparisons](../tests/test_recurrent_copyloop.py) cover continuation candidates, selected and discarded groups, and truncation/overflow counts for traces that fit one forward. The new Huginn coda oracle also covers CopyLoop with and without q2. | The port does not implement upstream's frontier serialization above `LOOPSPEC_CHAIN_W_CAP`. A depth-8, stride-1, q2-at-2, budget-23 trace emits 81 live rows with cap 80; matching tokens does not make its execution equivalent. The frozen matrix does not use that geometry. |
| LoopCache M1/M2/M3 | Existing [M1](../tests/test_recurrent_loopcache.py) and [cyclic](../tests/test_recurrent_loopcache_cyclic.py) oracles cover the greedy state transitions against public batch code. No token-level transition mismatch was found by the review. | Compare Huginn M2/M3 with the public **batch** scheduler, including a rejected branch with transient coda rows and final committed writes. The handcrafted coda test and Ouro cyclic comparison do not cover that end to end. |
| LoopFill | The greedy and sampled shared paths implement the disclosed dual-source tree. The separate [paper workload](loopfill_reproduction.md) calls for BF16, temperature 1, 128-token prefill chunks and a 1,024-token output cap on SpecBench. This is not the fixed A800 greedy matrix. | Sampled full-corpus GPU results and the original L20X performance comparison are absent. Online retrieval history is distinct from an online update of suffix weight `c`; the shared path still uses fixed `c=0.7`. Any reconstruction of the undisclosed updater must be labeled as such. |
| PackLoop | The matrix validates both adaptive layouts and times actual packed execution. Cost calibration and width sweep run separately from the frozen workload. | Token-loop cells are not KV reads. Replay the same admission trace in both layouts, count physical reads/calls and measure L2/DRAM traffic. The paper's closed-loop BF16 context grid and Appendix D Huginn trace replay are separate from the A800 matrix. |

The two non-matrix width counterexamples were independently reproduced on CPU.
They do not authorize changing or relabeling already-running A800 timing
artifacts. Fixes that change executed method behavior require new correctness
proofs and measurements for the affected runtime profile.
