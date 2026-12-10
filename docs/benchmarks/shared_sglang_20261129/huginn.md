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

证据表明这些分歧发生在同前缀的模型 logits，不是 greedy 规则不同或选错 token 路径。下文的算子对照只定位了共享 AR 与独立 HF 的一个分歧，未证明所有方法或样本同源。前缀哈希不代表 KV 张量存储的比特完全一致。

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

两条命令都可加 `--stage-index 20`（零起算）并改用新的输出路径。探针只捕获副本 0 在该位置的张量指纹，涵盖 prelude/coda 与 32 次循环中的 adapter、归一化、线性投影和 attention 输出；只有实际前缀相同才报告首个观测到的差异。另取 `--stage-index 0` 可检查 prefill。指纹没有覆盖 attention 内部的每个中间值或历史 KV，不能仅凭它断定差异起源。历史 HF 与共享执行器的 PyTorch/CUDA 环境不同，保留该变量并在独立对照中排查，不改变历史参考。

2026-11-30 在 GPU 7 对 `gsm8k:0` 的第 21 个输出做了两组同输入对照：

- **RMSNorm**：固定真实的 BF16 输入和权重，乘权重前转回 BF16 后，输出与历史 HF 和共享环境中的 HF 逐元素一致。同一行用 `B=1` 和复制行组成的 `B=4` 重放，结果相同。仅在探针中启用此转换已使 21 个输出 token 全部匹配，但第一个仍不同的算子变成了 prelude 0 的 QKV，不能据此判定 128-token 正确性。
- **QKV**：在相同 checkpoint 权重及 RMSNorm 输出上，用同一 PyTorch 2.11.0 环境比较两种投影。SGLang batch-invariant 线性在 `B=1/4/32` 与实际共享前向逐元素一致，但在 `B=1` 与 HF 相差 5,214/15,840 个值，最大绝对误差 `0.0078125`。取消全局覆写后的原生 `linear` 在 `B=1/4` 匹配 HF，在 `B=32` 又不匹配；不能直接取代共享线性算子。

复测 QKV 时，在共享环境中先独立执行 `--backend hf --stage-index 20`，确认 21 个输出仍与历史 HF 匹配。然后以相同 GPU 运行 `--backend sglang --batch 1 --deterministic --stage-index 20 --qkv-replay --compare-hf "$hf"`，使用另一输出路径。该开关不改变正式运行时。RMSNorm 和 QKV 原始诊断记录的 SHA-256 分别为 `6f4ec410b14d835c6d527d0cc0dbe153b6272adbf10307094f37c49e7069ac16`、`3e2a81b320451f86cd79bed358b5fb39e6ee6314729d1e1b547d6f6b3dbcb2d6`。

GPU 5 的同输入复验显示，关闭 PyTorch BF16 低精度归约，或改用最高精度 FP32 矩阵乘再转回 BF16，都不能复现这一处 HF QKV。用零步长权重视图一次执行 strided batched GEMV，行向量与列向量两种布局均仅在 `B=1` 匹配，在 `B=4/8/32/64` 无匹配行。这两个候选均未接入运行时。原始诊断记录 SHA-256 分别为 `c19f0d663e5a5487d439fad81ce90b8c5ff880baee07a5ca721fd8bf010c9e7c`、`5b685fd99b86e38d7534ce3017cf764ab57b6b28f84d011076f9dcfe10a5d276`。

### 完整 AR 预检与 attention 消融

2026-11-30，GPU 5 上的历史 `B=4` 紧凑 KV 预检完整执行了 15 组、每请求 128 token，所有组均达到完整批；只有 6/15 组逐 token 匹配独立 HF。`gsm8k:0` 第 21 个输出仍为共享 AR `6500`、HF `9262`。预检产物在 `/gx/LoopSpec_bench_ar_preflight.vJiKO4AP/repo/results/ar-huginn-hist-b4.0Jq8drhO/result.json`，SHA-256 `5f65e01b4d46b55b3d622b32cd930a1ee608a02bc91ed60f0fce31e80459ac32`。

同卡 `B=1` 历史 AR 预检也完整执行了 15 组，只通过 6/15。按原始样本 ID 和输入哈希对齐后，`B=1` 与 `B=4` 的 15/15 组完整输出哈希都相同，均匀组中的四个副本也互相一致；9 个失败组的首个分歧索引和 token 全同。两次运行的完整执行指纹不同，但 PackLoop attention 开关不作用于共享 AR。这是同题副本的对照，不能推广到异质 batch。`B=1` 原始报告在 `/gx/LoopSpec_bench_main_06dd2c6.M8txiQOK/repo/results/huginn_native_b1_ar.9EBXNk48/result.json`，SHA-256 `65fd9f78a17a9d2dffed43fb0e91ff45c42ef8431b967ed9f2c2c7b0c981820b`。

GPU 5 的 40-token 重放已完成。固定原 GPU、紧凑 KV 池几何和输入，原生路径复现 `gsm8k:4`（索引 18）、`gsm8k:0`（20）和 `math500:3`（39）的原始分歧。RMSNorm 转换、MLP 和 RoPE 一起替换后，仅 `gsm8k:0` 仍在索引 36 分歧；再换成 SDPA 或 eager attention 时，两组 GSM8K 均通过，但 `math500:3` 重新在索引 39 分歧（共享 `291`、HF `305`）。结果在 `/gx/LoopSpec_bench_main_06dd2c6.M8txiQOK/repo/results/huginn_attention_replay.CwQzysQe/result.json`，SHA-256 `5e14dff520c8e2b8b07e14f5d2c1ecdacd57e876ada5017ad26b7a1fe68d7e07`，不计入正式覆盖。

独立 HF 参考使用的是 checkpoint 自定义 attention：即使加载器传入 `attn_implementation="eager"`，无 mask 路径也直接调用 PyTorch SDPA。单 token decode 显式使用 `is_causal=False`，完整无 mask prefill 使用 `True`；动态缓存把逐位置存储的 BF16 K/V 叠成 `[B, heads, positions, dim]`。上面单列的 eager 是手写算术消融，并非该 HF 路径。

随后在同卡、同样 `B=4` 和 128-token 预算下，对四组旧题运行共享调度和物理 KV，分别使用原生 Triton attention 和按精确上下文长度组批的 checkpoint 风格 PyTorch SDPA。两边均启用 RMSNorm 乘权重前转回 BF16、原生 PyTorch 门控激活和 checkpoint RoPE 表。结果是每组四个副本相同的首次分歧位置（从 1 计数）：

| 样本 | 原生 Triton | checkpoint 风格 SDPA |
| --- | ---: | ---: |
| `gsm8k:0` | 37 | 无 |
| `gsm8k:1` | 无 | 无 |
| `math500:0` | 42 | 85 |
| `humaneval:0` | 无 | 无 |

SDPA 对每组实际派发 16,896 次，每次都只用一个四请求桶。此消融缩小了差异，但未证明 Huginn KV、投影和 attention 端到端等价。它不进入正式计时。结果在 `/gx/LoopSpec_bench_main_dd151b5.lOcmgCi2/repo/results/huginn_sdpa_ablation.M9zvpdIO/result.json`，SHA-256 `0e30e1fe341ebf2b3a967c1a5df8e907a880c52c0e8f0ca0d9dba7eb1c8aea9d`。

### GPU 7 独立重放

2026-11-30，GPU 7 的 `B=1`、草稿深度 8、紧凑 KV 历史预检完成了 15 组，每请求 128 token，仍为 **6/15** 组逐 token 匹配独立 HF。按样本 ID 和输入哈希对齐，15/15 组的共享 AR 输出哈希及首次分歧均复现了 GPU 5 的 `B=1` 和同题 `B=4` 结果。分歧无需组批即可复现；这不代表独立异题面板通过。

同卡、同一紧凑 KV 池，对三个反例做了 40-token 重放。表中数字为从 1 开始计数的首个不同输出，`无`仅表示 40 个输出均匹配：

| 配置 | `gsm8k:4` | `gsm8k:0` | `math500:3` |
| --- | ---: | ---: | ---: |
| 原生 | 19 | 21 | 40 |
| RMSNorm 转换 + MLP + RoPE | 无 | 37 | 无 |
| 上一行再替换为 SDPA 或 eager attention | 无 | 无 | 40 |
| 显式 checkpoint RMSNorm + MLP + RoPE + SDPA | 无 | 无 | 40 |

目前没有候选通过这三个反例，不能进入正式计时。远端原始产物在 `/gx/LoopSpec_bench_main_1ede596.HyAXw8UW/repo/results/huginn_b1_gpu7.PgdFO1R2/`：`preflight.json` SHA-256 `a9bf875ab135ea81e343c32a2f33496d3ad7297acc3dd1f9bef2b7e02166eb04`，`replay.json` SHA-256 `64f1c68705e17d15bfb1f9fa01c1ce683c8fadc207aabe80067f293cc52eb501`。

同卡重跑的独立 HF 与冻结参考的前 40 token 一致。保持同一紧凑 KV 池，比较 `math500:3` 的第 40 个输出，四个变体与 HF 的实际输入前缀一致，各捕获 1,518 个算子边界。原生路径最早在首个 prelude 块的 `norm1` 处分歧；三条使用 checkpoint 风格 RMSNorm 的路径最早在同一块的 QKV 投影处分歧。其中 Triton 变体的第 40 个 token 正确，两个 SDPA 变体仍为 `291`、HF 为 `305`。这是首个**观测到的**张量差异，尚不能把输出分歧归因于单个算子。原始产物在 `/gx/LoopSpec_bench_main_1ede596.HyAXw8UW/repo/results/huginn_math500_stage_gpu7.YUeVF72T/`，`hf.json` SHA-256 `9c70637ac07a1cf1e7decd2e8eca7cc4cd0d7a7cd6de365f4128a059657a14de`，`compare.json` SHA-256 `35008af93397c493efd293fca74cab5f24811bd46074b2796ae32fdd248624e2`。

对该归档中的两条共享变体直接做 A/B：两边均启用 RMSNorm 转换、MLP 与 checkpoint RoPE，只有 attention 路径不同。两边在 68-token 前缀下的第一处差异是 `pre/0/attention@1`，早于它的三处观测边界（输入、norm 与 QKV 投影）相同；之后共有 1,515/1,518 处不同。`logit[305] - logit[291]` 在 Triton 是 `+0.25`，在 SDPA 是 `0`（并列，选了 `291`）；独立 HF 参考是 `+0.125`。两条共享变体使用同一 PyTorch 2.11.0 进程；独立 HF 参考来自 PyTorch 2.9.1。此处没有保存真实 attention 输入，不能区分 RoPE 后的输入与物理 KV 路径，也不能只凭并列就更改 tie-break。后续同版本捕获把 Q、历史 K/V、当前 K/V 分开交换用原 HF stride 重放，并按位置单列 prompt 缓存、已生成缓存和当前 K/V 的差异。

同卡 QKV 重放保留 `math500:3` 第 40 个输出处的同一前缀，核对 norm 输出哈希和 checkpoint 权重后才执行原生线性对照。共享的 batch-invariant 线性在 1/4/32 行均复现共享前向；原生 PyTorch `linear` 在 1 和 4 条复制行时匹配 HF，在 32 行时不匹配。匹配 HF 的重放与共享投影相差 4,207/15,840 个值，最大绝对误差 `0.015625`。复制行不是异质请求；该结果没有证明可用原生线性替换支持大批的共享实现。原始文件 `/gx/LoopSpec_bench_main_1ede596.HyAXw8UW/repo/results/huginn_math500_qkv_gpu7.ItY6gtyt/qkv.json`，SHA-256 `556069085cacb09b9279492b31f6829653419ec05c84ad85bc687511ace9e69d`。

随后保持同一 GPU 和紧凑池，先复现三个原生反例，再在 `RMSNorm 转换 + MLP + RoPE` 上关闭 SGLang 的全局 batch-invariant Torch 运算覆写。保留 Triton attention 时，两个 GSM8K 样本 40 token 均匹配，`math500:3` 第 40 个 token 仍错；再切换 SDPA 或 eager 也没有修复 MATH-500，且三条反例都重新出现。这个消融不只更换了 QKV，不应把端到端结果归因于单层投影。没有候选通过三个反例，未推广到 128-token 正式配置。原始文件 `/gx/LoopSpec_bench_main_1ede596.HyAXw8UW/repo/results/huginn_stock_ab_gpu7.FMXyr2Ix/result.json`，SHA-256 `66026f5a0717c2adf227b303221774f9b6f587952990962cdf044a64cdf50217`。

### 同版本 HF 与共享 AR 的对照

2026-11-30 在 A800 GPU 6 用失败预检的执行源码、紧凑 KV 池和 coda 深度重放，三题都复现了冻结参考的首错。HF 与 SGLang 各自用 Torch 2.11.0、Transformers 5.8.1，自然生成到该位置，不喂入参考答案。表中输出位置从 1 开始计数。

| 样本 | 输出位置 | 冻结 HF | 同版本独立 HF | SGLang AR |
| --- | ---: | ---: | ---: | ---: |
| `gsm8k:0` | 21 | 9262 | 9262 | 6500 |
| `gsm8k:4` | 19 | 57 | 48 | 48 |
| `math500:3` | 40 | 305 | 291 | 291 |

后两题说明，冻结 HF 与现行 HF 本身就可能在同一前缀选择不同 token；这只覆盖表中的窗口，不能归因给某一个软件包，也不能解释 `gsm8k:0`。三题均在首个 prelude 块的 `norm1` 首次观测到 HF 和共享路径的张量差异，之后的 Q、K 和 V 也不同。保存的 HF 张量以原 stride 重放 SDPA，均逐元素复现其捕获输出，因此不能仅凭输出分歧判定是原生 attention kernel 的问题。

原始捕获位于 `/gx/LoopSpec_bench_huginn_native_d8_1ede596.meFDh3dd/repo/native_d8_capture.IH86poyL/`。`gsm8k_0.shared.json`、`gsm8k_4.shared.json`、`math500_3.shared.json` 的 SHA-256 分别为 `963b578e0d49fb66fa86eaed70b40bd7eef3843467bdde846826b06f16a44a33`、`0834f2ce09274866397f0e34131fbafc46d04162fd5e755715d2c4f920886ae2`、`758bf4be6c132cf0494c1aee85bc0b1584a610121739d4598fd6a2b78689ca2c`。诊断不替换冻结 HF 参照，不计入正式覆盖。

随后在同一张 GPU 6、相同 checkpoint、相同冻结输入和种子上，用两套 HF 环境分别重放全部 15 题、每题 128 token。Torch 2.9.1 / Transformers 4.57.6 / CUDA 12.8 匹配冻结参考 **15/15**；Torch 2.11.0 / Transformers 5.8.1 / CUDA 13.0 匹配 **6/15**。GPU 7 上已归档紧凑池预检的 128-token 共享 AR 输出哈希，与新环境 HF 匹配 **7/15**，与冻结参考匹配 **6/15**。因此软件环境会改变独立 HF 的序列，但即使环境版本对齐，仍有共享执行路径的分歧，不能靠换参考解除门槛。对照在同一 A800 主机，HF 两臂同卡；归档共享证据来自另一张同型号卡。

GPU 6 也重放了相同三条 40-token 反例，候选统一作用于每个请求，不按题选择算子。仅改变 RMSNorm 的 BF16 转回时机可修正 `gsm8k:0` 和 `math500:3`，但 `gsm8k:4` 仍失败；RMSNorm 加 coda 的 checkpoint RoPE、再加 recurrent 的 PyTorch MLP 激活，可修正两道 GSM8K，但 `math500:3` 仍失败。分阶段 RoPE 与 MLP 的其他已测组合没有三题全过，因此没有晋级到完整方法正确性或计时。

补充原始产物均在 `/gx/LoopSpec_bench_huginn_native_d8_1ede596.meFDh3dd/repo/`：`hf_env_d8_full.Ef98h1qa/comparison.json`（`ebdac35bc324b3485f08ae61509bb636f13e11112f1ce00fc09683502dca9582`），`isolated_norm_gpu6.aCJ0ok9j/ab.json`（`2895c1f7f7a0ae2b230758833a497d5a07cab518fc866c1721b8485b0dfd7d8d`），`norm_rope_qualification.eaY5t2iX/ab.json`（`71b440a32762dae14939e326a4e706526518dc48348296b6568b92e709aa6060`），`mlp_role_qualification.LIi3p39O/ab.json`（`f843997a8a30762ecfaec0d105041d6b1920340fcb06aeea8a6b01054b368998`）。以上哈希均为文件的 SHA-256。

### 旧版 CUDA 归约对照

同一张 A800 GPU 6 上，`gsm8k:1` 的 41-token prompt 不仅比较最后一行，也比较每个算子边界的所有位置。最早观测到的差异是 `recurrent/2/output@4`。这一处的 RMSNorm 输入、权重和 stride 在两套环境中完全相同；跨环境重放已有 15 行的 FP32 `mean` 不同，BF16 转换后只有第 11 个 prompt 位置不同，最终相差 26/216,480 个元素。在后续的 SDPA 边界，捕获的 Q/K/V 已经不同；相同 Q/K/V 与 stride 的跨环境重放则逐元素相同。

CUDA 对照 kernel 复现旧版 PyTorch 的 4 路 FP32 累加和递增 warp shuffle 顺序。在实际截获的输入上，1、2、3、4、8、15、16、17、41 行的均值与归一化输出都逐元素一致。只在新版独立 HF 中换该归约，`gsm8k:1` 前两个 token 恢复为 `428, 1873`，首步 1,518 个观测边界均一致；随后冻结的 15 题各 128 token 全部匹配。这个对照不改写独立参考，也不计时。

共享 SGLang 在相同历史 `B=1` 紧凑池，用旧归约、checkpoint RoPE 和按精确长度分桶的 SDPA，三条 40-token 反例全部通过，但完整 128-token 面板只通过 **9/15**。只加旧归约可修复两个 GSM8K 短反例，不能修复 `math500:3`。SDPA 探针只覆盖 AR，既不支持投机分支，也不是正式计时路径。这些配置均未晋级到正式矩阵。

原始产物位于同一个集群快照：`hf_prefill_norm_cross.rrGhMjO1/wfd-replay.json`（`2d8311f1820c478424f2ffff537c82e7f1a1a1a34e3bb28a05f073f2e24c6c85`）、`hf_legacy_full_panel.7Bz1kEaH/result.json`（`5374bfaaa38b27303ebd6a4647fbf67ed7494954bc57006b5036f751fdb29b4a`）、`shared_legacy_ab.MMcYwgpm/ab.json`（`392224b6a070a04ba9e231fd8235dc557de593207817db7079315e4db016a522`）。

普通 Torch 线性算子加 checkpoint MLP 将历史 `B=1` 提高到 14/15。唯一差异 `gsm8k:1` 首步的 1,518 个内部观测边界全部与 HF 一致。SGLang 先选末行、再投影词表；HF 先对 41 行 prompt 投影、再选末行。用共享执行器中同一 hidden 和权重做形状消融，单行得到并列的 `logit[345]=logit[428]=13.4375`；整段得到 `logit[428]=13.5`，首 token 恢复。填充至 64 行在该见证中逐元素复现整段投影；32 行仍有 16 个词表值不同。整段头恢复了共享历史 `B=1` 的 15/15 完整 AR，但 `B=4` 的 5 个短案例只有 2 个完全匹配。`gsm8k:4` 第 19 个 token，在同一前缀上首个观测差异位于 `pre/0/attention@1`；固定 decode RMSNorm 的归约形状未消除它。尚未区分这一处的不同缓存数值与 attention 算术，不能直接归因于 kernel。

2026-12-01 在 A800 GPU 7 对该 `gsm8k:4`、第 19 个输出做真实 BF16 张量交叉重放。两组的 Q 逐元素相同，K/V 分别有 185,641 和 223,312 个元素不同；所有变化均在 prompt KV，已经生成的历史和当前 token 的 K/V 均相同。固定 `B=1` 的 Q/K/V，仅换到批形状 `B=4`，同一请求的 attention 输出有 775/5,280 个值不同；固定 `B=1` 的形状，仅换成 `B=4` 的输入，则有 2,323/5,280 个值不同。两种原始形状都逐元素重现了实际捕获。该证据分离了 SDPA 诊断路径在当前算子的形状效应与上游 prompt 缓存的数值效应，未证明哪一条效应单独足以改变最终 token，也不认证原生 Triton 计时。原始报告 `/gx/LoopSpec_bench_huginn_native_d8_1ede596.meFDh3dd/repo/huginn_decode_shape_replay.1YVKLyCo/replay.json`，SHA-256 `aaefec6d57b947958ea6c1422b296185cca4ea2a192c2b783c211b470a1b56e3`。

数值漂移和算法保真分开判定。`run_shared_a800_cell.py --drift-collection` 保留冻结负载、实际满批、同卡共享 AR 计时及首次共同前缀漂移证据，可以在归因之前采集原始数据；`numeric_drift_collection` 不计入严格覆盖，也不会自证算法等价。若共享 AR 和方法一致、两者与冻结 HF 不同，首先排查共同模型路径。若方法与同一共享 AR 分歧，必须在同前缀、同权重、同可见 KV 上用真实张量重放并复现数值差异，同时用固定 logits 核验候选、接受、提交和回滚。因果路径或算法状态不一致归为算法错误；证据不全则保持未归因。已确认的数值漂移可以分开报告，不伪造逐 token 严格一致。

可在 CPU 上对运行中的原子检查点或完整采集执行 `python scripts/audit_a800_drift_collection.py --assets "$assets" --timing "$timing" --output "$audit"`；独立异题面板加 `--reference "$reference"`。报告校验冻结输入、完整样本组、真实 batch 和交替配对，分类为 `strict`、`common_hf_drift`、`method_vs_shared_drift`。同一首错见证按 batch 中的请求位置及前缀去重，优先列出方法对共享 AR 的分歧；报告绑定原始文件哈希及执行指纹，不发放归因资格或加速比。正式计时分母仍是同卡共享 SGLang AR，独立 HF 只提供 token 对照。

`attribution_worklist` 是归因待办，不是已验收名单。它按执行配置、冻结 batch、请求位置、首错前缀及**整批**输出哈希建立见证：相同共享 AR 结果跨方法和重复合并；方法对共享 AR 的差异单独排在最前，并保留具体方法和配对编号。即使首错 token 相同，整批输出不同也不合并；`multiple_ar_outcomes` 把同一组的多个共享 AR 结果单列，不能用一次重放给所有结果背书。封存的严格配对不需要归因。采集不因 HF 首错停掉，但只有完成整档、且每个所需见证有因果证据后，才能按“已归因数值漂移”单列倍率。

`python -m scripts.replay_huginn_drift --assets "$assets" --timing "$timing" --case-index 0 --plan-only "$plan"` 可从已经保存的检查点提取指定请求行的共享 AR 首错，并绑定计时文件、批次设置、完整输出哈希和前缀。同组有多个共享 AR 结果时，须用 `--witness-id` 替代 `--case-index`，选定该结果对应的配对。重放时用原执行快照、软件版本和物理卡，将 `--plan-only` 换成 `--output`，保留全部外部请求和 128-token 预算，核对实际 coda 路径并保存未修改的目标 logits。它只重放共享 AR，不证明算法有错或哪个 kernel 引起分歧，也不输出加速比。

在原主机与原运行快照中，`--plan-only` 可加 `--verify-runtime`，不启用 CUDA 即核对执行源码、Git 提交、依赖版本、上游 pin、权重清单和 Huginn 后端清单。计划格式不变；实际 CUDA 重放仍会重新校验，并额外核对物理 GPU。

对同一计时快照，可以重复传入 `--witness-id` 并使用 `--plan-dir`，只审计一次快照，再为每条请求行生成原格式的独立计划。`--verify-runtime` 在该模式只运行一次；同题副本依然按请求行区分见证，不能相互替代。

同一份计时快照、同一种算子干预，可以用重复的 `--witness-id` 加 `--output-dir` 一次重放多个见证，只加载一次模型。每个见证还原空 KV 池和槽分配顺序，仍单独校验完整输出哈希、保存报告与张量，不复用前一见证的 KV。

仅对首个输出 token 的见证，可以加 `--prefill-head-counterfactual`。在同一次前向中先跑原生 SGLang 末行投影，再将该请求的完整 prompt hidden 送入同一个词表头并读取末行。不重跑 coda、不修改 KV，也不改变原生生成。新格式记录两次末行 hidden、两个争议 token 的权重行和实际 coda 路径；验证器还要求原卡复现整批原生输出，并从保存的 logits 重算出冻结参考 token 翻转。缺少这些操作数的旧报告仍仅供诊断。

解码见证也可以用 `--norm-counterfactual recurrent --norm-loop L --norm-block K` 定位一次递归块的输出 RMSNorm（`norm_4`）。轮次和块均从零开始。审计会核对位置、调用次数，以及两臂历史 KV 是否完整覆盖 2 层 prelude、32 轮各 4 层 recurrent 和 2 层 coda；任一项不符都不能用来验收。

用于共同 AR 漂移的单独汇总入口是 `python -m scripts.summarize_a800_attributed_drift --assets "$assets" --timing "$final_timing" --evidence "$sealed_source" "$replay_report" --output "$summary"`。每个见证提供一组 `--evidence`，早期封存检查点必须与最终计时的设置、逐次配对和原始耗时完全一致。解码见证只接收在原物理卡上复现整批原生输出、且同一前缀只替换一次 prelude、recurrent 或 coda RMSNorm 就恢复冻结 token 的重放；首 token 则可使用上面的同次 prefill 词表投影证据。RMSNorm 反事实臂使用原请求预算与整批 AR 调度，在见证 token 正常提交后停止；两臂分别按实际缓存槽对可见历史 K/V 验哈希，仅地址一致不算证据。所有证据都必须复现原生完整序列并匹配封存哈希，且由验证器读取张量重算 argmax。非原卡、缺见证、未跑完整档、同组 AR 有多个结果，或方法偏离共享 AR，都不生成倍率。该入口不写入严格矩阵，倍率仍只来自原始的未干预计时。

统一覆盖率审计 `scripts/audit_shared_a800.py` 可用 `--drift-cell TIMING` 登记原始计时；对已结束的运行，优先用 `--drift-pipeline DIRECTORY`，它额外核对流水线完成状态、各阶段文件哈希、设备和执行快照。两种入口都可用重复的 `--drift-evidence TIMING SEALED_SOURCE REPLAY` 绑定该档位的重放；其中 `TIMING` 始终指原始计时文件。审计重读原始文件及 replay 的张量文件，不信任预先生成的汇总。`accepted_cells` 是严格通过与 `kernel_attributed` 两栏之和，`counts.ok` 仍只统计严格档；`drift_pending` 不计入通过。每档只能登记一次。

2026-12-01 的 [共享 KV 池回归](../../../tests/test_recurrent_sglang_huginn.py)用可控 logits 对四条异长请求执行 AR、WaveFront、LoopSpec 单/双草稿、CopyLoop、LoopCache M1、LoopFill 和 PackLoop packed/split。各路径达到真实的四请求同轮调度，输出与独立标量 oracle 一致，EOS 后结束并完全归还槽位。LoopFill、LoopSpec 双草稿和 PackLoop 都实际剪掉候选；PackLoop 两种布局每轮提交与丢弃的节点相同。LoopCache M2/M3 另跑相位路由与私有槽复用回归。两项在集群快照 `5140f6d` 的 CPU 上通过；它们核对调度与 KV 语义，不验收 CUDA 数值或性能。

2026-12-01，深度 8 原生历史 `B=1` 的前两组已封存。90/90 个配对逐 token 匹配共享 AR，0/90 匹配冻结 HF，没有同组多种共享 AR 输出。归因待办合并为 `gsm8k:0` 第 21 个输出（SGLang `6500` / HF `9262`）和 `gsm8k:1` 第 59 个输出（`12523` / `3412`），每处对应 45 个配对。两份原生重放计划已通过 CPU 预检；完整的 GPU 重放和单 kernel 反事实尚未完成。原始快照和审计位于 `/gx/LoopSpec_bench_main_5140f6d.drtIWCfH/repo/drift_worklist.oAC7WygP/`，`audit.json` SHA-256 `7c6ac5ecd654dbe8ef5564f290a74125519fb2bfc051f4b16d996312c0b697dd`。

前六组封存后，270/270 个配对匹配共享 AR，其中 90 个也匹配冻结 HF。将四个首错与 GPU 6 上的两套独立 HF 全量输出逐题对齐，先核对输入哈希、模型、位置初始化、输出预算和首错前缀。与共享 AR 使用同版本 Torch/Transformers 的 HF，在 `gsm8k:4` 的相同前缀选择 `48`，且完整 128 token 与共享 AR 一致。在 `gsm8k:0` 第 21 个和 `math500:0` 第 85 个输出，它仍选择冻结 HF 的 `9262` 和 `394`，没有复现共享 AR 分歧。`gsm8k:1` 的同版本 HF 从首个输出就不同，不能用来解释共享 AR 的第 59 个输出；需在相同的 58-token 生成前缀上重放。该对照用于选取原卡诊断，不改变冻结参考，也不验收任何漂移。原始报告位于 `/gx/LoopSpec_bench_main_5140f6d.drtIWCfH/repo/huginn_sealed_270.XkCrP9f5/hf-environment-comparison.json`。

前九组封存后，405/675 个计划配对已采集，405 个均匹配共享 AR；其中 135 个也匹配冻结 HF，270 个为尚未归因的共同分歧，合并为六条首错见证。新增的 `math500:3` 在第 40 个输出分叉（SGLang `291` / HF `305`）。这是共享执行路径的分歧，不是观察到的方法对 AR 的算法分歧，也不等于已经证明是 kernel 漂移。该档原卡为 A800 GPU 6；快照和审计位于 `/gx/LoopSpec_bench_main_8a1e6eb.rPQvTsf3/ready/huginn-d8-b1-audit.IrXbUCSs/`。

单个 HF 见证可用 `python -m scripts.replay_huginn_hf_witness --assets "$assets" --timing "$timing" --witness-id "$id" --output "$result"` 检查。它走独立 HF 正常 prefill 和逐 token KV 缓存路径，强制目标前的冻结生成 token，目标位置只保存真实 logits 和 argmax。使用 `--plan-only` 可先校验封存输入而不占 GPU。此入口只用于同前缀诊断，不代表自然生成，也不参与计时或倍率验收。

2026-12-01，历史深度 8、`B=1` 已封存 495/675 个配对，全部匹配共享 AR；135 个也匹配独立 HF，另 360 个归并为 8 个共同分歧见证。新增的 `humaneval:0` 在第 121 个输出分岔（共享 `2089`、冻结 HF `4656`）。与共享环境使用同版本 Torch/Transformers 的独立 HF 在第 96 个输出已与冻结参考分岔，不能用自然生成解释第 121 个输出。共享原卡与强制 HF 前缀的重放计划都已通过预检，尚未执行 GPU 反事实。环境对照位于 `/gx/LoopSpec_bench_main_c1c1ed5.WzJRp53W/ready/a800-sealed-review.KSYX1FMZ/hf-environment-495.json`，SHA-256 `9de9d1eef43770d24e679487a37c933014a76fb0b774f80ec9cd00d086a25946`。

**最终封存（2026-12-01 08:33，北京时间）。** A800 GPU 6 上，历史深度 8、`B=1` 的 **675/675** 个配对全部匹配共享 SGLang AR；**270** 个同时匹配冻结 HF，**405** 个共同偏离 HF，方法对共享 AR 的差异为 **0**。最终记录逐条保留此前 630 个配对，最后一组 45 个配对均严格通过，未新增首差。已有 **9** 个首差待原卡归因，因此该档尚未计入验收覆盖或发布倍率。

原始计时位于 `/gx/LoopSpec_bench_main_5140f6d.drtIWCfH/repo/huginn_d8_numeric_collection.fnc4tfvd/historical-b1/drift-timing.json.gz`，SHA-256 `65dc6d48164b69aa2e25d894b0a181ae5fcde670593aaaaa202131f8df2f682b`；同目录 `pipeline.json` 的 SHA-256 为 `5ea91daaaab6c7362412639a7528c4c04a767fd5763d70eb29612a317a4ea7`。审计见 `/gx/LoopSpec_bench_main_a4e1a54.Eotme1IQ/ready/results/huginn-d8-historical-b1-final.RrQS7mFQ/final-drift-audit.json`，SHA-256 `9136815007aa2f01f79754a6fc12088095fe1d2b2cc54bbba759c98b092ce92e`。

### 完整 HF 环境对照

2026-12-01，重新对齐历史深度 8、`B=1` 的 9 个共同分歧。两个独立 HF 环境在同一张 A800 上运行；原环境重现冻结参考。新环境在相同前缀下有 3 题选择共享 AR 的 token（`gsm8k:4`、`math500:1`、`math500:3`），其中 `gsm8k:4` 和 `math500:3` 的完整 128-token 序列也与共享 AR 相同。另外 4 题在相同前缀仍选择冻结参考的 token；2 题在见证位置之前就与冻结参考分岔，必须强制相同前缀才能比较见证位置。

历史 `B=2` 的前 225 对中，90 对严格一致，135 对仅与冻结 HF 分歧，0 对方法偏离共享 AR。新增的 `gsm8k:4` 两行各自保留首差见证，均在第 19 个输出选择 `48`（冻结 HF 为 `57`）；单请求新 HF 也选择 `48`。这不是同批次的算子反事实，不归因、不替换冻结参考、不发布倍率。

CPU 复验入口为 `python -m scripts.compare_huginn_hf_environment`。传入 `--assets`、`--old-hf`、`--new-hf` 和 `--output`，终态档位用 `--pipeline` 验证封存记录，运行中的档位用 `--timing` 读取固定快照。实际报告在 `/gx/huginn-hf-validation.zTh2O0XE/repo/results/`：`b1.json` SHA-256 `0129d29fd5cbac661ca15dbebbc6cbe8d27d9bf0cbde9ff8943703681cbf710d`；`b2.json` SHA-256 `4f39169a2254c7512a9e2a4beb0f0e0a654c8aeb0e58071265c3ef7e02507266`。

### `B=64` 容量诊断

2026-11-30，A800 GPU 7，草稿深度 8。两个面板分别按正式 128-token 预算分配紧凑 KV 池，只选总输入最长的一组，每请求生成 6 token。共享 AR、LoopFill、LoopCache M3 和固定宽度 PackLoop 的 packed/split 两条路径均至少一次在同一轮 forward 中推进全部 64 请求。

| 面板 | KV 配置 | PyTorch 峰值显存 | 6-token 对照 |
| --- | --- | ---: | --- |
| 历史同题副本 | 紧凑池 + 共享只读 prompt KV | 39.57 GiB | 五条路径均匹配共享 AR 和独立 HF |
| 独立异题 | 紧凑池，不共享 prompt KV | 69.89 GiB | 固定 packed 有 4/64 请求与共享 AR 不同，其余路径匹配；该次未接入独立 HF 对照 |

这是单组容量和短序列诊断，不覆盖全部算法，不通过正式 128-token 正确性门槛，也不计入正式测速。原始记录位于 `/gx/LoopSpec_bench_huginn_prompt_kv.QMmBtt2X/repo/results/` 下：`huginn_kv_gate.e6HKNKy8/artifacts/historical_b64.json`（SHA-256 `ef24a1017910c404a13f1907df23038b8c432f1dc11c9f017c1b6b6147bd8ba9`）和 `huginn_b64_int64.dLZ7GfMW/result.json`（SHA-256 `2b1d30318c90df32098eb04574135d2d067b491e0a60bcb14fa4d441ef3c4b30`）。

2026-12-01 在集群 CPU 上用同一组 `humaneval:64–127`、原 6-token 预算和 22,508 个逻辑槽完成[固定 logits 路由回归](../../../tests/test_recurrent_huginn_packloop_routes.py)。此对照在真实 Huginn 调度及 SGLang metadata 生成路径中替换模型前向；两种布局使用同一套以冻结参考定义的 target logits 和可产生错误的 draft logits。packed 与 split 各推进全部 64 条请求，128 次循环 forward 中各核对 16,488 条查询的 token、位置和可见物理 KV 路径，提交/回滚轨迹相同，各丢弃 514 个候选，并归还全部逻辑槽。packed 的 4,304 个多位置组另外检查了 native metadata 的因果路径和 split 边界。原始日志：`/gx/LoopSpec_bench_main_e3ad79f.HET9aIZh/ready/huginn-b64-route-audit.abeDGEPu/cpu-verified.log`。

这只验证了固定 logits 下的调度与地址等价。旧诊断的四条差异是在普通 `EXTEND` 与 split 的比较中观察到的；旧命令未启用 native PackLoop，不能把该差异直接归因到当前 kernel，也不能以 CPU 路由结果验收 GPU token。

PackLoop 的合成校准池不同于正式负载的实际 KV 池。默认 1,056 上下文加 8 个候选位置，深度 8 的 Huginn 校准在 `B=32/64` 分别仅 KV 就需约 88.4/176.8 GiB。持有同卡宽度 sweep 时，可由 `scripts/run_shared_a800_cell.py` 在重新校准时加 `--calibration-context-cap 575`（历史）或 `618`（独立）。上界由冻结 prompt 和 128-token 预算校验，不改变计时命令。`B=32` 裁剪后校准 KV 约 48.4/52.0 GiB，两个 dry-run 都通过，尚无 GPU 实测。`B=64` 即使裁剪，校准 KV 仍约 96.9/104.0 GiB；不能用 `B=32` 成本外推填表，也不能把该问题归为正式 Huginn 前向不支持 `B=64`。

2026-12-01 的[异长校准规划器](../../../scripts/plan_huginn_ragged_calibration.py)在集群 CPU 上核对历史 15 组及独立 6 组冻结 `B=64` 请求。按每条请求自己的 prompt 长度、127 个已生成位置和 8 个候选槽计，独立面板的四个独立 recurrent KV bank 最多需 **49.90 GiB**，仍保留真实最长的 618-token 上下文。历史面板只共享相同输入的只读 prompt KV，生成位置和候选仍全部私有，预算为 **22.88 GiB**；若不共享则需 **93.94 GiB**。这只核对地址和 KV 字节数，不含权重、映射及工作区，尚未执行 CUDA 对照，不能替代所有 64 条请求同时达到最大上下文的均匀校准。集群产物：`/gx/LoopSpec_bench_main_43cbd12.DLA8sQXb/ready/results/huginn-b64-ragged-budget.RJ2Ui4ge/plan.json`，SHA-256 `9611e39dd92c028decfb7ee415b5370272aee4b405164585e05eed5c52dc5534`。

两个与四个 KV bank 的异长对照可以用[离线审计入口](../../../scripts/audit_huginn_ragged_calibration.py)核对。`--assets`、`--reference`、`--plan`、`--probe-source` 校验冻结请求、探针源码和内存几何。对照完成后，再传 `--report` 与 `--gpu-uuid`，核对原卡、packed/split 的完整配对，以及由原始耗时重算的两个草稿深度的成本和 EOQ 阈值比。审计检查探针是否报告了逐位相同的 attention 输出，不从耗时记录推断逐位等价；它不生成正式校准表或加速比。

现有均匀四 bank 对照的 320-token 上限覆盖不了 5 个冻结组（历史 1/15、独立 4/6）。上述入口也可审核异长进度计划：从冻结输入重建每行生成进度、可见上下文和物理路由哈希，并拒绝缺失或重复的进度形状。GPU 4 上排队的最终位置计划（3 组）和起始、中段、不均匀进度计划（同 3 组共 9 种形状）均通过 CPU 复核。CUDA 对照尚无结果，不能用 CPU 计划或均匀短上下文的成本代替。

### 深度 4：组批回归与容量预算

[CPU 路由回归](../../../tests/test_recurrent_sglang_huginn.py)用四条异长请求运行真实的共享执行器调度，替换的仅是计算张量的 bridge。LoopSpec 双草稿在单个请求达到 54 条活跃分支，两个浅层均产生错误候选，回滚前后使用 `(4, 8, 32)` 三条 coda 时间线。四条输出均匹配独立的标量 AR，且结束后槽位全部归还。它不是 A800 算子或 checkpoint 的逐 token 校验。

在快照 `0cd2725` 上校验历史参考和独立 384 条冻结输入，按 128-token 配置调用 `arena_geometry` 与 `HuginnKVLayout`。以 checkpoint 的 55 个 KV 头、每头 96 维、BF16 及实际物理层数计算，深度 4 的正式布局如下；显存只含 KV 缓存，不含权重、映射表或工作区。

| 外部 batch | 映射行数 | 历史不共享：逻辑槽 / KV GiB | 历史共享：逻辑槽 / KV GiB | 独立不共享：逻辑槽 / KV GiB |
| --- | ---: | ---: | ---: | ---: |
| 16 | 2,032 | 10,080 / 26.96 | 3,360 / 8.99 | 6,128 / 16.39 |
| 32 | 4,064 | 20,160 / 53.93 | 6,272 / 16.78 | 11,688 / 31.27 |
| 64 | 8,128 | 40,320 / 107.86 | 12,096 / 32.36 | 22,828 / 61.07 |

历史 `B=64` 的不共享布局超过单卡容量。若用同一历史面板覆盖到 `B=64`，应从该面板首档起统一启用只读 prompt KV 共享，再按实际峰值和逐 token 结果验收；不能把不同共享模式的端到端数据混算。已排队的深度 4 历史 `B=1` 不共享作业只做 AR 预检。
