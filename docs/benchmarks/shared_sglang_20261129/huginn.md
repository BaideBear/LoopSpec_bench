# A800 Huginn 共享运行时：组批与首次分歧

2026-11-29，A800 GPU 7（`GPU-f7fcacba-741b-a1ea-b370-4780cd948f6d`），Huginn-3.5B BF16，32 循环，SGLang 0.5.14 eager。固定位置初始化库与历史独立 HF AR 一致（种子 `20261125`，容量 2048）。组批执行 P/R/C，每个请求的每个读出深度使用独立的 coda KV 地址。

| 负载 | 请求形状与长度 | 配置数 | 对共享 AR 且历史 HF 全部一致的配对 |
| --- | --- | ---: | ---: |
| 异长 `B=2` | 78/41 输入，每请求 12 输出 | 6 | 6/6 |
| 异长 `B=4` | 78/41/69/46 和 120/63/117/69，每请求 32 输出 | 12 | 0/12 |
| 异长 `B=4`、SGLang 确定性模式 | 78/41/69/46，每请求 32 输出 | 6 | 0/6 |

配置为 WaveFront、LoopSpec 单/双草稿、CopyLoop、LoopCache Method 1 与 LoopFill。常规一次草稿深度 8，LoopSpec 双草稿 8/16，LoopFill 4/8（local-only 精确索引）。`B=4` 的共享 AR 自身有 4/8 个样本偏离历史 HF。未发布严格加速比。

确定性对照启用 SGLang 0.5.14 的 batch-invariant 线性、归一化和固定切分 attention 路径。六个策略的 24/24 条输出与该模式的共享 AR 完全一致；共享 AR 与 HF 在 3/4 条上完全一致，`gsm8k:0` 仍在第 21 个 token 分歧。该结果只验证一个异长批与 32-token 窗口，不外推到 128-token 矩阵，也不与普通 eager 路径混用耗时。

## 首次分歧诊断

在第一组 `B=4` 上对 CopyLoop 和 LoopFill 重跑。记录从实际可见 KV 路径重建的 token 前缀哈希；6 个首次分歧点都找到同前缀、同位置的目标读出，双方均输出自己的 argmax。下表每行两个 logits 按同一列候选 token ID 排列。

| 方法 | 样本 | 首个差异（1 起算） | 候选 ID | AR logits | 投机 logits |
| --- | --- | ---: | --- | --- | --- |
| CopyLoop | gsm8k:0 | 21 | 6500 / 9262 | 18.0 / 18.0 | 17.875 / 18.0 |
| CopyLoop | gsm8k:1 | 7 | 301 / 10 | 13.4375 / 13.25 | 13.375 / 13.4375 |
| CopyLoop | gsm8k:3 | 27 | 2626 / 428 | 14.4375 / 14.375 | 14.3125 / 14.375 |
| LoopFill | gsm8k:0 | 21 | 6500 / 9262 | 18.0 / 18.0 | 17.875 / 18.0 |
| LoopFill | gsm8k:1 | 25 | 46 / 44 | 17.125 / 17.0 | 17.125 / 17.125 |
| LoopFill | gsm8k:3 | 27 | 2626 / 428 | 14.4375 / 14.375 | 14.4375 / 14.4375 |

证据表明这些分歧发生在同前缀的模型 logits，不是 greedy 规则不同或选错 token 路径。尚未定位差异最先出现在哪个算子，也未证明所有方法或样本同源。前缀哈希不代表 KV 张量存储的比特完全一致。

## 复验

从隔离工作副本、选定空闲授权卡执行：

```bash
assets=/data0/bjh/LoopSpec_bench
CUDA_VISIBLE_DEVICES="$free_gpu_uuid" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 "$assets/.venvs/loopspec/bin/python" \
  -m bench.recurrent.benchmark --executor sglang_model_runner \
  --model huginn-3.5b --model-root "$assets/models" \
  --huginn-backend-root "$assets/local/huginn_backends/loopspec" \
  --reference "$assets/results/huginn_humaneval_20261126/huginn_bank_v2/full/reference/reference_huginn-3.5b_d8_b1_greedy.jsonl" \
  --output results/shared_huginn_smoke/recheck.json --workload heterogeneous \
  --batch 4 --tokens 32 --repeats 1 --cases 2 --loopfill-index indexed \
  --methods wavefront loopspec loopspec_dual copyloop loopcache1 loopfill
```

首次分歧诊断使用同样的命令，改为 `--cases 1 --methods copyloop loopfill --audit-target-logits`，并采用另一输出文件。原始记录 SHA-256：

- `huginn_b2_run0.json`: `dc6e79ea5b33b13c5ad06d105a560ec40bf04991fcdd8b4d977167d3bcab5f9d`
- `huginn_b4_run0.json`: `c0f57572ec01572f9b92fbf7b1de921c340914cb4d8bbe4812f7056037f81435`
- `huginn_b4_audit1.json`: `a20aca18234c126ddec6e800511e3c2377b5afac3e721d2e2c6645aef8be28bf`
- `huginn_b4_deterministic1.json`（`--cases 1 --deterministic`）: `1228a9affeecfaa710e8b893932623427497f3c40bac2de048d05060b1ac2ca1`

### 共享 AR 与独立 HF AR

使用相同物理 GPU 和冻结输入，先在历史 HF 环境重跑，再在共享引擎对照。`--tokens 21` 仅覆盖 `gsm8k:0` 已知的首次分歧窗口；改用 `--batch 1` 和另一输出文件可检查该差异是否需要组批才出现。

```bash
assets=/data0/bjh/LoopSpec_bench
export CUDA_VISIBLE_DEVICES="$free_gpu_uuid" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
hf=results/huginn_ar_probe/gsm8k_0_hf_b1.json
"$assets/.venvs/wfd/bin/python" -m bench.recurrent.huginn_ar_probe \
  --assets "$assets" --sample gsm8k:0 --backend hf --tokens 21 --output "$hf"
"$assets/.venvs/loopspec/bin/python" -m bench.recurrent.huginn_ar_probe \
  --assets "$assets" --sample gsm8k:0 --backend sglang --batch 4 --deterministic --tokens 21 \
  --compare-hf "$hf" --output results/huginn_ar_probe/gsm8k_0_shared_b4.json
```

探针先校验 HF 重跑与历史参考一致，再按实际前缀逐个比较 argmax。在首次分歧处保留双方的前四候选和 logits。分歧后两边的输入已不同，不再直接比较；本工具不给出性能数字，也不以相近 logits 替代严格 token 一致。
