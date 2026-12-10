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

### `B=4` 与 `B=64` 的按请求对齐

确定性原生 `B=4` 在 GPU 4 通过 68/96 个独立批组，`B=64` 在 GPU 6 通过 0/6 组。组通过率看似差异很大，但按冻结样本 ID 和输入摘要对齐后，**384/384 条完整生成序列的哈希相同**。两档均有 **354/384** 条匹配独立 HF；剩下 30 条的首个分歧位置和两侧 token 完全相同。按数据集，GSM8K、MATH-500、HumanEval 分别为 117、119、118 条匹配。这两次运行的 GPU、KV 池和执行源码指纹不同，不是只改变 batch 的受控实验；它说明这批已观察到的分歧在 `B=4` 同样存在，且组通过率不能替代请求级比较。

[对齐工具](../../../scripts/compare_a800_independent_ar.py) 先独立审计两个终态预检的真实组批、冻结输入和 HF 参考，再按请求比较。集群产物为 `/gx/LoopSpec_bench_packloop_pair_cc644e8.RZZKT30u/repo/results/ouro14_independent_b4_b64_compare.ZwK2UsQ4/comparison.json`，SHA-256 `13415985b7da6343008a6a86698b488742ca1cdf04dc925106cf2dda1a53a5d0`。

### 算子定位

按请求 ID 和原输入摘要对齐后，17 条请求在两配置下均有分歧，16 条的首个分歧位置、候选 token 和 HF token 三者全同。三个最早的共同反例已用独立参照核对：

| 样本 | 输出索引（从零开始） | HF | 两种共享 AR |
| --- | ---: | ---: | ---: |
| `math500:19` | 0 | 2959 | 1626 |
| `math500:46` | 0 | 378 | 19573 |
| `gsm8k:76` | 1 | 3346 | 5482 |

首 token 反例在 prefill 检查；第三条保留一次已提交 token 来检查 decode。`local/ouro_stage_probe.py` 已在原 `B=64` 请求组、GPU 6 和 KV 池尺寸下用原生确定性与默认配置各重放一次。六个重放都保持相同前缀，复现了预检中的错误 token，且第一层 RMSNorm 输入与 HF 逐元素相同。最早观察到的不一致是该层 RMSNorm 输出。

| 样本 | RMSNorm 输出与 HF 不同的元素（每种共享配置） | 先转 FP16 再乘权重，与 HF 不同 | 乘权重后转 FP16，与共享配置不同 |
| --- | ---: | ---: | ---: |
| `math500:19` | 535 / 2,048 | 0 | 0 |
| `math500:46` | 535 / 2,048 | 0 | 0 |
| `gsm8k:76` | 550 / 2,048 | 0 | 0 |

用同一归档输入和 checkpoint 权重在 CPU 重放时，FP32 与 FP64 归约得到相同的上述结论。这定位了这三条反例的首个算子差异，不证明修改 RMSNorm 就能恢复整个序列。GPU 上用原 HF 布局和运算重放 attention 时，六个对照均能从 HF 的 Q/K/V 精确重现 HF context；换成共享路径采集的 Q/K/V 后仍有 1,312–1,435 / 2,048 个 context 元素不同。因此不能把原生 attention 的差异单独当成起因。

捕获和 GPU 重放位于 `/gx/LoopSpec_bench_ouro14_frontier.xNtgDRMu/repo/results/ouro14_b64_frontier.YTgeWj5Y/`；CPU RMSNorm 重放 `replay.json` 位于 `/gx/LoopSpec_bench_packloop_layout.GtejeQym/repo/results/ouro14_b64_norm_replay.27TkPVJF/`，SHA-256 `206f1ddc843f3a47a2c2d854e3cdcf3abe2ab00351c825afe3d0f6da1ee41473`。

### 全量 RMSNorm A/B

GPU 6 上保持相同的输入顺序、KV 槽位容量与确定性执行配置。对照逐请求复现了原归档的 384 条输出；候选仅启用 `--ouro-checkpoint-rmsnorm`。每条仍生成 128 token。

| 数据集 | 原配置精确匹配 | checkpoint RMSNorm 精确匹配 | 修复 | 新增分歧 |
| --- | ---: | ---: | ---: | ---: |
| GSM8K | 117/128 | 118/128 | 3 | 2 |
| MATH-500 | 119/128 | 115/128 | 2 | 6 |
| HumanEval | 118/128 | 123/128 | 8 | 3 |
| 合计 | 354/384 | 356/384 | 13 | 11 |

两种配置均为 **0/6** 个批组全过，另有 17 条请求在两种配置下都分歧。对齐这一个算子会改变匹配的样本，不能作为严格 AR 修复；不修改正式配置，也不发布此档的倍率。

原始 `control.json` 和 `candidate.json` 位于 `/gx/LoopSpec_bench_ouro14_norm_ab.nCNeDqgE/repo/results/independent_b64_norm_ab.mTE13f1a/`。[A/B 审计](../../../scripts/compare_ouro_norm_preflights.py) 用冻结输入和独立 HF 对三份 AR 记录重新校验，重算结果与 `/gx/LoopSpec_bench_packloop_layout.GtejeQym/repo/results/independent_b64_norm_audit.YVkm6Ulq/comparison.json` 逐字节相同，SHA-256 `5059d40696f7a9369e6e282f7bd3d5f7275985e5718f5c920f4ab2f60234c9c3`。

## Ouro-2.6B 独立面板 `B=8`

全部 48 个冻结组上，原配置和只调整 RMSNorm 乘权重前 FP16 舍入的候选均为 34/48；候选恢复 5 组，同时新增 5 组分歧。在另外 5 个定向选取的 48-token 小组中，仅调整残差舍入为 2/5 组全对，与原配置相同。两种候选都未纳入正式配置。

请求级别，原配置和 RMSNorm 候选分别有 16/384 和 18/384 条分歧。9 条同时分歧，其中 8 条首个分歧事件相同；候选恢复 7 条请求，同时引入 9 条。相同的组通过数掩盖了这一变化，不能当作修复证据。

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
