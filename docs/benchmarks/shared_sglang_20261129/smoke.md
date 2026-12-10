# A800 上的 SGLang 原生组批冒烟

2026-11-29，A800 GPU 4（`GPU-deacbfb9-4b41-7164-082e-5cf5961071d8`），Ouro-1.4B FP16，LoopSpec 锁定版本 `41aa710`，SGLang `0.5.14`。后端为 `shared_eager_sglang_model_runner`。每个配置先预热，再测一次。独立 HF AR 校验复用历史输入哈希与目标序列。

| 外部并发 | 输入长度 | 输出 token / 请求 | 策略 | 策略跨请求 R 调用 | 共享 AR 跨请求 R 调用 | 最大策略执行行数 | 严格一致 |
| ---: | --- | ---: | --- | ---: | ---: | ---: | --- |
| 2 | 82/43 | 12 | LoopSpec single | 14 | 44 | 8 | 是 |
| 4 | 82/43/74/52 | 24 | WaveFront | 32 | 92 | 16 | 是 |
| 4 | 82/43/74/52 | 24 | LoopSpec single | 32 | 92 | 16 | 是 |
| 4 | 82/43/74/52 | 24 | LoopSpec dual | 31 | 92 | 19 | 是 |
| 4 | 82/43/74/52 | 24 | CopyLoop | 28 | 92 | 34 | 是 |
| 4 | 82/43/74/52 | 24 | LoopCache Method 1 | 31 | 92 | 16 | 是 |
| 4 | 82/43/74/52 | 24 | LoopFill exact index, local-only | 26 | 92 | 68 | 是 |

原始记录从验证工作副本生成（记录中 `git_commit` 是加载代码前的基础提交，`code_sha256` 记录实际执行文件）。原始 JSON 的 SHA-256：

- `ouro_b2_0.json`: `8516ea042c85aefe28dec47cdfce59b458a714f7194708040855dbb6a656735f`
- `ouro_b4_0.json`: `d9b1923a62e9b9057c182d70c003bb332ccfcbd4b9d360d64f7e2a1133e64772`

异长 `B=4` 复验命令（`free_gpu_uuid` 选择授权范围内且空闲的卡）：

```bash
assets=/data0/bjh/LoopSpec_bench
CUDA_VISIBLE_DEVICES="$free_gpu_uuid" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 "$assets/.venvs/loopspec/bin/python" \
  -m bench.recurrent.benchmark --executor sglang_model_runner \
  --model ouro-1.4b --model-root "$assets/models" \
  --reference "$assets/results/a800_20261125/full/reference/reference_ouro-1.4b_d1_b1_greedy.jsonl" \
  --output results/compat_smoke/ouro_b4_recheck.json --workload heterogeneous \
  --batch 4 --draft 1 --tokens 24 --repeats 1 --cases 1 --loopfill-index indexed \
  --methods wavefront loopspec loopspec_dual copyloop loopcache1 loopfill
```

这组结果只验收组批和正确性。未启用 CUDA Graph、分块 prefill、Radix prefix cache 或 overlap；不替代 A800 历史矩阵，也不作为 LoopFill 论文加速比。

完整通过双 AR 验收的独立配置见 [Ouro-1.4B 历史 B=4 unified-decode 对照](unified_decode_control.md)。该配置与本页的原生组批冒烟分开报告。
