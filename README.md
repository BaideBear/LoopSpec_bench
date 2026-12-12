# LoopSpec_bench

Compare four native loop-transformer speculative decoding implementations.

The historical native matrix is [configs/native_matrix.json](configs/native_matrix.json):
WFD uses its author's default fused `torch` backend, LoopCache uses `flash`,
and LoopSpec/CopyLoop use their native `triton` server backend.
[configs/matrix.json](configs/matrix.json) retains the slower WFD SDPA reference control.

- [T4 benchmark summary](docs/t4_benchmark_summary.md)
- [A800 unified comparison: TTFT, TPOT, throughput (WFD CUDA Graph), and speculation counters](docs/a800_benchmark_summary.md)
- [Technical design](docs/technical_design.md)
- [LoopSpec/SGLang shared batching runtime and experiment plan](docs/unified_recurrent_runtime.md)
- [Shared baseline fidelity review](docs/shared_baseline_fidelity.md)
- [LoopFill v1 reproduction specification](docs/loopfill_reproduction.md)
- [Setup, server migration, and benchmark commands](docs/running.md)
- Local results, datasets, models, environments, and caches are kept inside this project and ignored by Git.

The 2026-11-25 A800 matrix is complete: 32 executed configurations and 16 native
unsupported configurations across two models, two datasets, batch 1/2/4, and
draft depth 1/2. Of 64 measured configuration/dataset results, 44 pass strict token
checks and 20 retain sequence differences. See the published
[comparison report](docs/a800_benchmark_summary.md),
[CSV](docs/benchmarks/a800_20261125/comparison.csv), and
[audit](docs/benchmarks/a800_20261125/audit.json).

The A800 comparison also includes Huginn-3.5B and HumanEval, with TTFT, TPOT,
and throughput measured together. Ouro uses FP16 / 4 recurrences; Huginn uses
BF16 / 32 recurrences and a shared position-indexed initialization bank.
Huginn sequence differences are retained and excluded from strict rankings.
HumanEval is a fixed-token performance panel, without pass@1 evaluation.

- [循环投机解码的在线计算分配研究](docs/research/loop_reclaim/README.md)
