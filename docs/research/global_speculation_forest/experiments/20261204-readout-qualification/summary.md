# CUDA Kernel Optimization Summary (v2 — Roofline-Driven)

- **Run dir**: `/root/gs/forest-readout-qual-741c36d/repo/bench/readout_probe/run_20261204_093519`
- **Baseline**: `/root/gs/forest-readout-qual-741c36d/repo/bench/readout_probe/baseline.py`
- **Reference**: `/root/gs/forest-readout-qual-741c36d/repo/bench/readout_probe/reference.py`
- **Dims**: `{"R": 192, "V": 49152, "D": 128, "dtype_code": 0}`
- **Schema**: v5
- **Run status**: stopped
- **Verified iterations**: 0 / 1
- **Branches per iter**: 1
- **Archetype**: generic
- **Numerics mode**: reference
- **Workload target/hard**: 384 / 512 MiB

## Stop Status

- **Status**: stopped
- **Iteration status**: stopped
- **Stage**: `baseline_benchmark`
- **Reason**: `baseline_qualification_failed`
- **Not started iterations**: 1

## Environment

- GPU: **NVIDIA A800-SXM4-80GB** (sm_80, cc 8.0)
- nvcc: `None`
- ncu: `NVIDIA (R) Nsight Compute Command Line Profiler` (can_read_counters=True)
- cutlass include: `None`

## Headline

- **Baseline time**: —
- **Best time**: —
- **Overall speedup vs baseline**: —
- **Best kernel**: `/root/gs/forest-readout-qual-741c36d/repo/bench/readout_probe/run_20261204_093519/baseline/baseline.py`

## Roofline History

| Iter | Bound | Δ_compute | Δ_memory | Δ_latency | Budget (c,m,l) |
|------|-------|-----------|----------|-----------|----------------|

## Iteration Timeline

| Iter | Verification status |
|------|---------------------|
| 1 | not_started |

| Iter | Status | Methods | ms | Speedup vs prev best | Speedup vs ref |
|------|--------|---------|----|----------------------|----------------|

## Effective Methods (attribution-verified)

_(none)_

## Ineffective Methods

_(none)_

## Implementation-Failed Methods (SASS verification failed)

_(none)_

## Unverified Methods

_(none)_

## All Methods Tried

_(none)_

## Retrospective

_Claude will fill this section in:_

- Which optimizations moved the needle and why (tie to ncu + attribution evidence).
- Which ones were no-ops or regressions, and plausible reasons.
- How roofline gaps shifted across iterations (did the bound type change?).
- Next steps if the user wants more iterations.
