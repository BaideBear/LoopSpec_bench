# 纠错后能否从被撤销的读出里取回有用候选

## 计时前的假设

[间距试验](cadence.md)在轻载时有许多未用的循环行。猜错以后，即使后继位置本次已完成读出，通常也要丢掉。例如从“买了 5 个”改成“买了 3”时，原来跟在 5 后面的“个”仍然可能正确。检验同一次多深度检查里、**第一处错误右边**的读出，能否直接给更正后的新位置提供候选，减小出错后重新起草的延迟。

[LoopSkim §3.1](https://arxiv.org/pdf/2611.19896#page=4)的检查在首个矛盾处替换，丢弃后续组并从替换的位置重新启动。[LoopFill](https://arxiv.org/pdf/2611.19649#page=7)已经展示多候选在不同并发下的开销差异。非循环模型上的 [ReTrace](https://arxiv.org/abs/2608.29748) 与 [Carryover Drafting](https://arxiv.org/abs/2609.14717) 是设计启发。本文的问题集中在同一个循环批次内，来自不同深度的被拒读出何时值得立即重新进入第 0 轮。单独使用废弃候选或上下文复制已有先例。

1. 只保存预测 token ID。撤销位置及其后继的状态和 KV 一律失效。把旧读出当作更正后相同绝对位置的猜测，必须与更正后的左侧一起从前置层重新计算。只有 R32 从左到右确认的结果可以提交。
2. 先满足既有候选和输入调度，只拿当次图的空行同时启动新猜测。以后每一步仍会消耗资源，要计入图数、额外循环行比例、被接收数量、完成时间和流式停顿。拒绝以后追加的位置不能先占下一轮空位。所有附加候选在同样的图里逐位置复查。
3. 对照直接重启、从本请求前文复制最长匹配后续、使用被撤销的读出、前文无匹配时再尝试被撤销的读出。优先测轻载给足机会，保留固定 4 轮和固定 8 轮对照。若在有空行时仍只带来微小收益，不能据此单独主张 Serving 优势。

## 四个活跃槽位的初筛

[执行器](document_cadence.py) · [追加动作](document_recycle.py) · [原始记录](recycle01.json) · [核账](recycle01_audit.json) · [逐请求配对](recycle01_paired.json)

同一张 H800，Huginn-3.5B，三类任务各 8 条，预留最后 4 个输入，全部在起始时到达，最多 4 个槽位同时使用，每条固定生成 32 个位置。48 行图，追加算法在单条链上最多容纳 16 个位置，新增组最多 4 个位置。重启对照每次只开一个新位置，在没有停顿时最多同时使用 8 个位置。复制匹配本请求最近的最长后缀，匹配长度为 1 至 8，包含已知输入、已提交和仍在计算的左侧 token。允许重叠匹配，只读已存在的 token。读出后若出现第一次矛盾，保留的是这次检查中它右侧的预测序列，只有下一次被选中时才能用。后续若再次猜错可再次提出猜测，产生额外开销。

| 每次循环 | 新位置来源 | 排空 ms | 平均完成 ms | 拒绝计算量 / 必需解码计算量 | 被撤销的预测命中 / 尝试 |
|---|---|---:|---:|---:|---:|
| 8 | 直接重启 | 6924 | 3917 | 5.7% | — |
| 8 | 撤销读出 | 6803 | 3811 | 47.8% | 38 / 1278 |
| 8 | 前文复制 | 5561 | 3046 | 39.4% | — |
| 8 | 复制优先，撤销读出补充 | 5354 | 2967 | 67.4% | 30 / 875 |
| 4 | 直接重启 | 5895 | 3284 | 10.6% | — |
| 4 | 撤销读出 | 5747 | 3166 | 60.0% | 69 / 2932 |
| 4 | 前文复制 | 5265 | 2876 | 39.8% | — |
| 4 | 复制优先，撤销读出补充 | 5125 | 2824 | 61.6% | 41 / 1339 |

8 轮和 4 轮下，追加撤销读出相对只复制前文分别提前 3.73% 和 2.66% 排空。首个到末个输出的时长只有 11/24、14/24 条缩短。6144 个输出位置对齐同一后端逐位置贪心，单次测量。追加候选的命中指其 token 最终被前一个位置 R32 确认。同一个位置可能有很多次撤销尝试。计算量以四个循环处理一个位置为单位，分母为完成第一个输出之后的必需计算量。未包含首项和输入部分。命中少、代价高，需在有限行竞争下观察效果。没有复现完整的 LoopSkim 或 LoopFill。

```bash
N=docs/research/loop_reclaim/native
CUDA_VISIBLE_DEVICES="" python -B "$N/test_cadence.py"
bash "$N/run.sh" "$GPU" 160 "$N/document_cadence_bench.py" recycle01.json --count 24 --skip 44 --steps 32 --mode short --slots 4 --patterns saturated --repeats 1 --policies eight eight_recycle eight_copy eight_fallback four four_recycle four_copy four_fallback
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_cadence.py" recycle01.json > recycle01_audit.json
CUDA_VISIBLE_DEVICES="" python -B "$N/compare_recycle.py" recycle01.json > recycle01_paired.json
```

## 十二个活跃槽位

[原始记录](recycle02.json) · [核账](recycle02_audit.json) · [逐请求配对](recycle02_paired.json)　新 24 条请求，正反序各一次。10752 个生成位置与逐位置 R32 贪心一致。仍是 48 行，增加可复用的槽位数。每行均值来自两次运行，平均完成包含排队。

| 周期 | 新位置来源 | 排空 ms | 平均完成 ms | 额外计算比例 | 前文复制命中 / 尝试 | 撤销读出命中 / 尝试 |
|---|---|---:|---:|---:|---:|---:|
| 8 | 直接重启 | 2720 | 1837 | 7.8% | — | — |
| 8 | 前文复制 | 2553 | 1684 | 21.7% | 124 / 523 | — |
| 8 | 复制优先，撤销读出补充 | 2528 | 1689 | 24.0% | 100 / 351 | 21 / 235 |
| 4 | 直接重启 | 2676 | 1817 | 11.8% | — | — |
| 4 | 前文复制 | 2652 | 1797 | 14.7% | 42 / 186 | — |
| 4 | 复制优先，撤销读出补充 | 2627 | 1807 | 16.5% | 39 / 160 | 8 / 134 |
| 按并发 | 直接重启 | 2684 | 1833 | 7.8% | — | — |

追加读出后，8 轮和 4 轮的队列分别提前 0.96% 和 0.94% 排空，平均完成时间分别延长 0.28% 和 0.54%。8 轮下可确认 21 个新增猜测，同时少了 24 个前文复制命中。原因之一是“复制优先”只在单条请求内实施。不同请求按追加的位置序号、距上次输出的等待时长分配空行，在其他请求上回收的预测也可能挤占复制候选。第一组和第二组输入不同，不能直接把变化归因于并发。

```bash
bash "$N/run.sh" "$GPU" 150 "$N/document_cadence_bench.py" recycle02.json --count 24 --skip 52 --steps 32 --mode short --slots 12 --patterns saturated --repeats 2 --policies eight eight_copy eight_fallback four four_copy four_fallback switch
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_cadence.py" recycle02.json > recycle02_audit.json
CUDA_VISIBLE_DEVICES="" python -B "$N/compare_recycle.py" recycle02.json > recycle02_paired.json
```

## 在完全相同的输入上改变槽位数

[第三轮原始记录](recycle03.json) · [核账](recycle03_audit.json) · [配对](recycle03_paired.json) · [第四轮原始记录](recycle04.json) · [核账](recycle04_audit.json) · [配对](recycle04_paired.json) · [交叉复核](recycle_slots.json)

第二组输入（跳过每类前 52 条）重新用 4 个槽位跑，第一组输入（跳过 44 条）重新用 12 个槽位跑。两次都顺序、反序各一次。用[独立脚本](compare_slots.py)检查每组内的模型、代码哈希、输入指纹、前后缀长度、计划到达、输出预算和全部参照结果一致。两组无重复输入。四组记录用相同的脚本 [d303e7d9](https://github.com/BaideBear/LoopSpec_bench/tree/d303e7d9/docs/research/loop_reclaim/native) 采集。

表中相对只复制前文，增加撤销读出后，正值表示提前，负值表示变慢。命中差是两次执行的复制及回收命中总数之差。它不是额外交付的 token 数，交付预算固定，也不能据此判断每个候选的因果作用。

| 输入 | 槽位 | 循环间距 | 排空改善 | 平均完成改善 | 命中差 | 额外浪费的四轮行数 |
|---|---:|---:|---:|---:|---:|---:|
| 第一组 | 4 | 8 | 3.73% | 2.58% | +21 | 1668 |
| 第一组 | 12 | 8 | 1.83% | −0.97% | −15 | 118 |
| 第一组 | 4 | 4 | 2.66% | 1.78% | +27 | 1300 |
| 第一组 | 12 | 4 | 0.58% | 0.18% | +3 | 13 |
| 第二组 | 4 | 8 | 4.66% | 4.14% | +44 | 2004 |
| 第二组 | 12 | 8 | 0.96% | −0.28% | −3 | 134 |
| 第二组 | 4 | 4 | 3.26% | 2.28% | +41 | 1629 |
| 第二组 | 12 | 4 | 0.94% | −0.54% | +5 | 106 |

两组都能看到 8 轮下负载升高，命中差由正转负。第二组 4 个槽位时，额外确认 49 个撤销读出、少确认 5 个复制候选，12 个槽位时变成增加 21 个、减少 24 个。必须再与跨请求先用复制、只给队尾追加和简单按并发切换的做法对照。若只比无复制基线好，不能算本方法的增量。这里是固定长度、缓存命中高、有限请求流的测试，排空由最晚完成的请求决定。

```bash
bash "$N/run.sh" "$GPU" 155 "$N/document_cadence_bench.py" recycle03.json --count 24 --skip 52 --steps 32 --mode short --slots 4 --patterns saturated --repeats 2 --policies eight_copy eight_fallback four_copy four_fallback
bash "$N/run.sh" "$GPU" 135 "$N/document_cadence_bench.py" recycle04.json --count 24 --skip 44 --steps 32 --mode short --slots 12 --patterns saturated --repeats 2 --policies eight_copy eight_fallback four_copy four_fallback
for name in recycle03 recycle04; do
  CUDA_VISIBLE_DEVICES="" python -B "$N/audit_cadence.py" "$name.json" > "${name}_audit.json"
  CUDA_VISIBLE_DEVICES="" python -B "$N/compare_recycle.py" "$name.json" > "${name}_paired.json"
done
CUDA_VISIBLE_DEVICES="" python -B "$N/compare_slots.py" recycle01.json recycle04.json recycle03.json recycle02.json > recycle_slots.json
```

## 对照设计　复制有没有被其他请求的撤销读出挤占

在第二组 24 条短后缀请求上复测，再用每类跳过前 60 条的 12 条新请求检验。新请求的未缓存输入长度变为 4 至 36。均为 12 槽位、48 行图、32 个输出、同时到达、正反顺序各一次。复测和新输入的长度分布不同。既定策略如下。

- `copy` 只复制前文。`fallback` 在本请求不能复制时尝试撤销读出。两者追加时都按距链尾的位置距离，再按上一次交付时间升序排列。
- `priority` 对所有请求统一先复制前文，再分配给撤销读出。`tail` 额外规定并发降到六条及以下才能使用撤销读出。每个请求在一次追加时最多用一种来源。两种保护只针对当次追加，此后保留的候选仍会参与竞争。
- 每组保留固定间隔 8、4 及按并发门槛切换。始终没有解码时都按 8 轮推进。判断增益时，先比较同起草间距下只复制和允许撤销读出，再与只复制方法中排空或平均完成最早的一种对照。

```bash
bash "$N/run.sh" "$GPU" 175 "$N/document_cadence_bench.py" recycle05.json --count 24 --skip 52 --steps 32 --mode short --slots 12 --patterns saturated --repeats 2 --policies eight_copy eight_fallback eight_priority eight_tail four_copy four_fallback four_priority switch_copy switch_fallback switch_priority switch_tail
bash "$N/run.sh" "$GPU" 150 "$N/document_cadence_bench.py" recycle06.json --count 12 --skip 60 --steps 32 --mode varied --slots 12 --patterns saturated --repeats 2 --policies eight_copy eight_fallback eight_priority eight_tail four_copy four_fallback four_priority switch_copy switch_fallback switch_priority switch_tail
```

[复测原始记录](recycle05.json) · [核账](recycle05_audit.json) · [配对](recycle05_paired.json)

24 条短后缀请求共核对 16896 个输出位置。8 轮时，跨请求复制优先相对于单请求复制优先，把复制命中从 100 提到 125，撤销读出命中从 21 降到 7。平均完成时间从 1687 ms 降至 1674 ms，排空反而从 2525 ms 延至 2549 ms。简单的按并发切换并且只复制，排空仅 2512 ms。保护正确的候选来源只解决了局部争用。

```bash
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_cadence.py" recycle05.json > recycle05_audit.json
CUDA_VISIBLE_DEVICES="" python -B "$N/compare_recycle.py" recycle05.json > recycle05_paired.json
```

## 新输入与结论

[新输入原始记录](recycle06.json) · [核账](recycle06_audit.json) · [配对](recycle06_paired.json) · [跨实验核账](readout_audit.json) · [复算脚本](audit_readout.py)

以每项指标上最快的只复制前文方法为基准。正值代表同一场景中耗时降低。每种方法固定同一模型、缓存划分、调度容量、到达时间、输入和输出长度。额外试验代码对应 [d69146ae](https://github.com/BaideBear/LoopSpec_bench/tree/d69146ae/docs/research/loop_reclaim/native)。

| 请求流 | 方法 | 排空改善 | 平均完成改善 | 输出间隔 P95 改善 |
|---|---|---:|---:|---:|
| 24 条短后缀 | 切换间距，单请求复制优先 | 0.140% | −0.484% | 0.370% |
| 24 条短后缀 | 切换间距，跨请求复制优先 | 0.035% | 0.212% | 0.028% |
| 24 条短后缀 | 切换间距，至多 6 路时追加 | −0.039% | 0.017% | −0.093% |
| 12 条变长后缀 | 切换间距，单请求复制优先 | 0.785% | 0.108% | −0.172% |
| 12 条变长后缀 | 切换间距，跨请求复制优先 | 0.792% | 0.107% | −0.173% |
| 12 条变长后缀 | 切换间距，至多 6 路时追加 | 0.778% | 0.092% | −0.029% |

短后缀和变长后缀的最佳复制对照排空分别用 2511.94 ms 和 1795.84 ms，均为按并发切换。平均完成的最佳复制对照分别是固定 8 轮的 1681.72 ms 和按并发切换的 1330.22 ms。变长后缀下切换间距再追加，撤销预测仅命中两次，另少一次复制命中。计时仅重复两次，这个量级的差异不能支持稳定收益。

[间距试验](cadence.md)和本页共八组，110 次运行，共计 76032 个输出位置匹配同形状单位置 R32 贪心。去重后是 108 个输入，各 32 个位置，共 3456 个独立位置编号。包含多个策略和相反顺序的重测，不能视为 76032 个独立样本。这里验证的是原生 Huginn 定长贪心，未验证其他模型、采样和在线自适应长度，也没有跨后端逐位一致的主张。

**研究决定**　保留上下文复制和并发门槛作为强对照。当前不把全局读出切换或撤销候选回收作为独立的性能贡献。放宽图内候选数量在低并发下有效，跨请求分配顺序的边际价值很小。在相同后端上继续打磨这两个门槛的优先级低。

```bash
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_cadence.py" recycle06.json > recycle06_audit.json
CUDA_VISIBLE_DEVICES="" python -B "$N/compare_recycle.py" recycle06.json > recycle06_paired.json
# 在含两组 cadence 和六组 recycle 原始 JSON 的目录执行，N 用仓库中 native 目录的绝对路径。
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_readout.py" . > readout_audit.json
```
