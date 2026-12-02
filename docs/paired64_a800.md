# A800 shared SGLang AR: 64 timed pairs

The new fixed-batch profile is `shared-a800-sglang-paired64-v1`. Run
`python -m scripts.run_shared_a800_cell --paired64` with the usual model,
draft depth, batch, GPU and PackLoop calibration options. For `independent`,
pass `--paired64-cohort /absolute/path/to/cohort.json`. For `historical`, the
runner reads the canonical input manifest under `--assets`. Neither panel
uses Hugging Face generation or its archived output files.

- Each model, draft depth, workload and batch size has exactly 64 timed pairs
  per method. Each pair runs the full-depth shared SGLang AR and the method
  once on the same physical GPU with identical inputs and token budgets. The
  first arm alternates globally, 32 times each. Warm-up is excluded.
- Slot allocation rotates between GSM8K, MATH-500 and HumanEval in that order
  (22/21/21 slots). Within a dataset it uses a seeded permutation of the
  frozen batch groups, cycling only after all groups have been used. Every
  method sees the same slots. A batch of 16 thus measures 1,024 request
  executions per arm, not 64; repeated inputs have different slot IDs.
- Every timed pair compares request-level output lengths and token hashes
  against its own AR execution and requires a real full-batch forward. A
  mismatched method has no speedup entry. A `mismatch` cell can still contain
  results for methods with all 64 pairs validated. Correctness covers the
  timed slots, not every prompt in a larger corpus.
- `paired64.json.gz` contains the raw pairs and a summary with token
  throughput, decode throughput, mean TTFT and mean TPOT. Throughput uses
  total output tokens divided by total elapsed time, not a mean of ratios.
  The checkpoint saves complete slots in a new result directory. A resumed
  process warms up again without adding a timed slot.

This profile does not amend or replace existing five-repeat artifacts. Fixed
batch results are also separate from continuous LoopFill and PackLoop paper
workloads; a fixed-batch ratio does not establish a reproduction of either
paper's reported speedup.

Use `--paired64` on `scripts.run_specbench_shared` or
`scripts.run_packloop_gsm8k_pair` for the continuous workloads. Here a timing
execution is a whole replay of the frozen conversation corpus or selected
GSM8K queue, including refill. Concurrency, coupled draws (SpecBench),
and timing boundaries are unchanged. The first mismatched pair terminates
the paper-workload run without a speedup; a successful run has all 64 pairs.
