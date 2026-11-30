# A800 Ouro：组批与数值对照

2026-11-30，A800 GPU 6，FP16，四循环。本页只记录共享 SGLang AR 对归档独立 HF AR 的诊断；没有算法加速比。完整基准仍须同时通过真实组批、共享 AR 与独立 HF AR 两项逐 token 比对，再做同卡配对计时。

## Ouro-1.4B 独立面板 `B=64`

确定性 SGLang 原生 DECODE 预检覆盖 GSM8K、MATH-500、HumanEval 各 128 条独立输入，每条固定生成 128 token。每组均有 508 次跨请求循环前向，最大同轮请求数为 64；没有串行拆批。

| 数据集 | 确定性：精确匹配的请求 | 默认：精确匹配的请求 | 全部匹配的组（两配置各自） |
| --- | ---: | ---: | ---: |
| GSM8K | 117/128 | 120/128 | 0/2 |
| MATH-500 | 119/128 | 119/128 | 0/2 |
| HumanEval | 118/128 | 120/128 | 0/2 |
| 合计 | 354/384 | 359/384 | 0/6 |

默认 SGLang 对照关闭确定性选项，使用同一 GPU、同序请求与相同输入哈希，也达到同样的实际组批规模。它恢复 13 条请求、同时新增 8 条分歧。这是 AR 自身的分歧，不是某一投机策略的正确性失败。这个档位没有进入正式计时。两份原始报告在集群 `/gx/LoopSpec_bench_main_ef82d8f.HaTwkg/repo/results/` 下：`native_ouro14_independent_b64_preflight.F8HPXe/result.json` 和 `plain_ouro14_independent_b64_preflight.2s60O6/result.json`。

## Ouro-2.6B 独立面板 `B=8`

全部 48 个冻结组上，原配置和只调整 RMSNorm 乘权重前 FP16 舍入的候选均为 34/48；候选恢复 5 组，同时新增 5 组分歧。在另外 5 个定向选取的 48-token 小组中，仅调整残差舍入为 2/5 组全对，与原配置相同。两种候选都未纳入正式配置。

以下两行都验证了与归档 HF 相同的实际 token 前缀，并在各自原 `B=8` 分组中跟踪首个循环的第一层目标行。索引从零开始。

| 样本 | 输出索引 | 原配置首处分歧 | 调整 Norm 后 | 再按 HF 形状重算 QKV 后 | 再按 checkpoint 顺序计算 RoPE 后 | 最终诊断输出 token（HF） |
| --- | ---: | --- | --- | --- | --- | ---: |
| `math500:115` | 0 | Norm 输出 | Q 投影 | RoPE query | attention context | 1626（1626） |
| `gsm8k:75` | 1 | Norm 输出 | Q 投影 | RoPE query | attention context | 1042（3346） |

同一张 GPU 上，PyTorch 2.9.1 和 2.11.0 在 HF 的独立投影形状下都能精确重放这两个样本的 QKV；SGLang 的 batch-invariant 路径重放的是共享投影。单算子 `bmm` 对照在 `B>1` 未能逐元素重放单请求 `linear`，没有作为高性能修正。逐请求 QKV 重算仅用于定位第一层，不进入正式路径。测到的下一处差异是 attention context；该观察不能单独证明 attention 内核是唯一原因，尤其不能证明 decode 已有 KV 张量完全相同。

原始报告与张量证据在集群 `/gx/LoopSpec_bench_ouro_checkpoint_norm.blP3Pzbn/repo/results/` 下：

- `ouro26_checkpoint_norm_independent_b8.VbkO24q0` 和 `ouro26_rounded_residual.JK3djw`：完整组对照与残差消融。
- `ouro26_qkv_a800.XBBBX5` 和 `ouro26_qkv_batches.9ZRSPa`：双环境形状回放与 `bmm` 对照。
- `ouro26_qkv_rotary_stage.rohmhD` 和 `ouro26_rotary_ablation.6quFmB`：同前缀算子跟踪与 RoPE 消融。

### 同输入 attention 回放

在 A800 GPU 7 的原批次重放中，仅用于诊断地对齐首个循环第一层的 Norm、QKV 投影形状和 RoPE。抓取实际进入 attention 的张量，并用 HF eager 的运算顺序回放：

| 样本（输出索引） | 对齐后 Q / 当前 K、V 差异 | 历史 K / V 差异元素数 | 原生 context 相对 HF | 用共享输入 eager 回放相对 HF |
| --- | --- | ---: | ---: | ---: |
| `math500:115` (0，prefill) | 无 | 0 / 0 | 1,108 / 2,048 | 0 / 2,048 |
| `gsm8k:75` (1，decode) | 无 | 526 / 993 | 1,301 / 2,048 | 61 / 2,048 |

两条捕获都能从 HF 自己的输入精确重放 HF context。第一条说明即使 Q/K/V 相同，attention 算术也可产生差异；第二条说明仅替换 attention 算术还不够，已进入缓存的历史 K/V 也有差异。它们只定位到算子和缓存，不是端到端修复。证据在上述集群目录的 `ouro26_attention_capture.eCc6Cr`，包括 `eager_replay.json` 和 `kv_by_position.json`。
