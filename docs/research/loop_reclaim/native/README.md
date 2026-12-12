# 原生循环模型的投机解码 Serving 实验

**当前主线**　[在预填充结束前启动同一请求的投机解码](prompt.md)，按[每条请求的输出时刻](paired.md)检查提前计算的收益。高缓存命中时主要缩短了第一个和第二个 token 之间的等待。完全冷启动未观察到整体收益。

**时间边界**　[多文档和到达时机](layout.md)只测预填充后的入场与解码。[既有实现核查](overlap.md)表明合并 coda 已有先例。

## 早期工作　共享前缀与下一 token 的启动时机

[合并多代候选读出](joint_results.md)在三个独立文档组上验证了合并、入场和两次复查各自的影响。以下按探索顺序保留原始假设。

**独立方法约束**　只用 Huginn 原生权重和循环块，不调用 LoopMax 的草稿器、代码、模板、环境或轨迹。旧系统里的 9.88% 只属于该系统的实验。

## 为什么是循环模型的调度问题

考虑多个请求基于同一份长文档回答不同问题。即使共享一个物理前缀，某一步中有的请求读 R3 历史，有的读 R11，仍要取两份 KV。共享权重允许把这些行合批，却没有消掉这两次访问。若把下一 token 提前计算的启动时刻也作为调度变量，命中后继承的循环深度就能改变后续读取时刻。

每个请求的已知输入始终往前算，不等别的请求。按精确前缀和模型配置分组，组内在相同的全局时刻开启推测。比如每隔 16 轮一次，刚到的请求可能在自身 R4、R8、R12、R16 才遇到这个时刻。它用当时的原生读出猜下一个 token，提前执行子 token。若父 token 在 R32 确认命中，子 token 沿用原进度，后续访问便与同组请求对齐。若未命中，丢弃子 token，立即从正确输入重新算。每个位置只允许一个未决子 token，确认前不扩展孙节点。这是验证机制的限制，不能代表多 token 方法的速度上限。

每个循环只读自己真实深度的历史。子 token 的第 d 轮仅在父 token 已产生第 d 轮 KV 后运行。最终选择一律取 R32 的 argmax。提前计算子 token 时不可用尚未得到的父 token 的 coda KV。

- [WaveFront](https://arxiv.org/abs/2609.23033) 和 [LoopSpec](https://arxiv.org/abs/2609.17184) 是流水机制的参照。[LoopAhead 的反馈调度](https://arxiv.org/abs/2610.21594)涉及候选暂停和恢复，不能把这项能力作为贡献。
- [LoopCache](https://arxiv.org/abs/2611.24301) 轮转选用同一个循环的历史。这里的假设是通过**跨请求调整子 token 的启动时刻**，让同一物理前缀上更多精确的读自然重合。要直接比较它们的读取量、目标语义和端到端表现。
- 通用方法 [Hydragen](https://arxiv.org/abs/2402.05099) 和 [Cascade Attention](https://flashinfer.ai/2024/02/02/cascade-inference.html) 提供跨请求共享读取的实现思路。它们也要配给固定深度对照，单独核算调度带来的增量。

**证伪顺序**　先对照固定起草深度、原生 AR 和同步到达，记录完成全部输出的轮数、每步不同的「物理前缀、循环深度」组合及延迟分布。接着在同文档的真实请求上测 GPU 读取和墙钟，并加入无共享、短前缀、混合组和连续到达。如果只降低理论读取计数，或输给同内核的固定间隔策略，不主张 Serving 加速。新颖性仍待系统核实。

## 独立采集 clean01

旧 [v1 轨迹](../../global_speculation_forest/experiments/20261210-huginn-trajectory/README.md) 在每个位置既写了目标 coda，又把多个浅层读出的 KV 追加到同一历史。排除这 1536 个位置。修复后的[采集器](../../../../scripts/probe_huginn_trajectory.py)按位置在正式前向前保存前缀映射，利用 DenseTargetCache 追加时替换张量的语义，给每个读出单独复制映射。完整 R32 仅一次写入正式历史。新旧数值不能直接比较。

n33 单张 H800，BF16，冻结 cohort 中 GSM8K、MATH-500、HumanEval 各 4 条，每条 32 个位置。384 个位置的 KV 长度、重新计算的 R32 全词表 logits 和独立无探针解码的贪心输出全部通过。1 个位置 topk 首项因并列不同于 argmax，使用 argmax。R4/8/12/16 分别命中 292/331/359/375 个。此处没有人为添加公共前缀，不能证明服务端加速。

[状态和模型标识](clean01/status.json) · [压缩轨迹](clean01/positions.jsonl.gz) · [独立核查](clean01/audit.json)

仅在 n33 集群运行。先核实空闲物理卡和项目其他作业，设置环境变量 LOOP_ROOT 为模型资产目录，GPU 为该卡编号，OUT 为全新输出目录。复核已有文件只需最后一行。

```bash
N=docs/research/loop_reclaim/native
bash "$N/run.sh" "$GPU" 150 scripts/probe_huginn_trajectory.py \
  --cohort "$LOOP_ROOT/runtime/data/loopspec_bench/cohort.json" \
  --model-path "$LOOP_ROOT/runtime/models/Huginn-3.5B" --output "$OUT" \
  --samples-per-dataset 4 --positions 32 --depths 4,8,12,16,20,24,28,32 --verify-greedy
CUDA_VISIBLE_DEVICES="" "$LOOP_ROOT/runtime/.venvs/loopspec/bin/python" -B "$N/audit.py" "$N/clean01"
```

## 同一前缀的 12 个请求

[采集器](../../../../scripts/probe_huginn_trajectory.py)只把冻结 cohort 中前 12 个 GSM8K 问题排成一张题单，不使用解答。每条请求用独立的短后缀指定题号。一次 prefill 得到 771 个公共 token 的 KV，各请求继承相同历史。每条金标准路径另算一遍公共前缀。使用相同的分段 prefill 边界和相同的初始隐状态。只验证贪心语义，未评测解题正确率。

[首次试验 sheet01](sheet01/status.json) 在 gsm8k:3 的 offset 7 处与独立贪心参考发生分歧，直接排除。原因未确定。第二版显式使用 PyTorch math SDPA，对每个请求逐层核对重新计算的前缀 KV，保持逐 token 对照。

[回放代码](phase.py)中一个时间步为 4 轮。每条请求的根持续执行，未命中不阻塞。fixed 在达到指定深度后尽早启动，group 在下一个全组指定时刻启动，wait 通过推迟请求入场来对齐，入场后按 fixed 运行。计算每个时间步中不同的深度组数，累加得到理想共享下读公共前缀的组数。这里只计循环块。分组不计入实际访存、计算和额外读出开销。

```bash
bash "$N/run.sh" "$GPU" 150 scripts/probe_huginn_trajectory.py \
  --cohort "$LOOP_ROOT/runtime/data/loopspec_bench/cohort.json" \
  --model-path "$LOOP_ROOT/runtime/models/Huginn-3.5B" --output "$OUT" \
  --samples-per-dataset 12 --shared-gsm8k --positions 24 \
  --depths 4,8,12,16,20,24,28,32 --verify-greedy --math-sdpa
export CUDA_VISIBLE_DEVICES=""
"$LOOP_ROOT/runtime/.venvs/loopspec/bin/python" -B "$N/test_phase.py"
"$LOOP_ROOT/runtime/.venvs/loopspec/bin/python" -B "$N/audit.py" "$OUT"
"$LOOP_ROOT/runtime/.venvs/loopspec/bin/python" -B "$N/phase.py" "$OUT"
```

### sheet02 的结果与取舍

[采集状态](sheet02/status.json) · [逐位置轨迹](sheet02/positions.jsonl.gz) · [核查结果](sheet02/audit.json) · [256 组回放](sheet02/replay.json)

n33 的单卡采集完成。12 × 24 个位置全部通过贪心检查及 R32 重新读出 logits 精确匹配，逐请求比对的 1584 对公共前缀 KV 均完全相同。R4/8/12/16 命中 208/231/259/272 个。4 次 topk 首项和 argmax 在零间距时不同，按 argmax 取值。五项集群 CPU 单元测试通过。单个共享题单只提供行为样例，不代表 12 个独立文档组。

回放在每条请求进入 decode 后每步推进 4 个循环。间隔指相邻请求到达的步数，所有时间都是逻辑步。每种间隔测 AR、7 个固定深度及组内起草和等齐入场两种策略的所有相位。下表采用事先举例的 R16 与零偏移。组数指理想共享的前缀读取组数，一个组包含一个时间步内同一前缀、同一组四轮循环的全部查询。实际 kernel 可能多次加载。排空包括到达前的间隔，平均响应含入场等待。所有策略都交付 288 个目标位置。

| 到达间隔 | 方法 | 前缀读取组数 | 排空步数 | 平均响应步数 | 执行行步数 |
|---:|---|---:|---:|---:|---:|
| 0 | 固定 R16、组内起草、等齐入场 | 216 | 112 | 105.333 | 2368 |
| 1 | 固定 R16 | 872 | 116 | 105.333 | 2368 |
| 1 | 组内起草 | 320 | 116 | 108.167 | 2395 |
| 1 | 等齐入场 | 224 | 116 | 106.833 | 2368 |
| 3 | 固定 R16 | 984 | 137 | 105.333 | 2368 |
| 3 | 组内起草 | 366 | 140 | 107.500 | 2383 |
| 3 | 等齐入场 | 272 | 140 | 106.833 | 2368 |
| 8 | 固定 R16、组内起草、等齐入场 | 376 | 192 | 105.333 | 2368 |

**判断**　把异步到达的请求按时间对齐，的确能让原本分离的前缀访问重合。但直接等到下一个组内时刻再入场，在这两组错峰输入上已能取得更少的读取组数与更低的平均响应步数。同步到达或间隔正好整除周期时三者相同。保留组内启动作为对照，现阶段没有证据将它单独作为论文算法。后续要求同时核算入场等待、首个解码步的尾延迟、额外行数，并实测相同共享 attention 内核下的墙钟。不要把读取组数当成 HBM 流量或端到端加速。

## 跨请求注意力的核对

[实现](document_attention.py)分两步处理。第一步按同一物理文档和同一逻辑层把查询分组，最多 16 行同时读取一块公共 KV，存储每块的局部最大值、分母、加权和。第二步单独读取每条请求到当前位置为止的私有后缀，以相同的全局最大值合并。每层可用的历史严格由当前位置决定。同一个物理槽被拒绝后由正确 token 重新写入。

[attn01](attn01.json) 在 n33 H800 单卡以 24 行 × 55 头 × 96 维、771 个公共 token 的 BF16 随机张量核对。按层合读与逐行独读得到逐位相同的输出，填充行测试通过。相对逐行拼接历史的 FP32 参考，最大绝对误差 0.000889 以内。未分配的层和尾部填入 NaN。这只检查内核，不能据此断言完整模型逐 token 一致。复现时按上文空闲卡约束执行 `bash "$N/run.sh" "$GPU" 55 "$N/check_attention.py" attn01.json`。

## Huginn 原生循环执行器

[执行器](document_engine.py)直接加载 Huginn 权重。用和 sheet02 相同的 math SDPA 分段预填充，随后用同一套投影、旋转位置编码、归一化、MLP 和原生词表，在三个 CUDA Graph 内执行前置层、每次 4 个循环及输出层。循环块用 24 行容量，其余两段 12 行，空行单独写入保留槽。所有策略按相同容量测量。

[graph01](graph01.json) 的 12 个预填充输出与 sheet02 相同。第一个解码步使用分组合读与单行独读时 12 个输出完全相同，但与单条 HF math SDPA 对照只匹配 11 个。gsm8k:5 的原 HF 前二名间距为 0.0625。不能据此确定是哪个浮点操作引起差异。完整的投机解码必须逐 token 对照同一执行器、同一精度的无投机 R32。不得报告与 HF 逐位相同。

```bash
bash "$N/run.sh" "$GPU" 80 "$N/check_engine.py" graph01.json
```

[queue01 实际解码队列](queue01.md)在相同内核下对照了等齐入场、组内起草和固定起草。错峰到达时，等齐排空最快，组内起草的首步尾延迟更低。

[多代投机链的周期启动](chain01.md)将拒绝后的重算限制在同一组启动时刻。首次同执行器对照已通过，需加拒绝后等齐与不同题单的验证。

[首次合并确认、复查和起草的测量](joint01.md)在 82 个相同核心步下单独比较合并读出和同步入场。后续还需小图串行与不同文档对照。

## 多文档路由自检

[文档构造](document_inputs.py)保留各请求的完整提示及前缀归属。合读必须同时满足公共 KV 物理页和循环层相同。所有阶段按这两个条件分组并恢复原查询顺序。私有后缀在本请求的绝对位置写入，按文档长度取 RoPE 和初始状态。跨文档寻址使用 64 位地址偏移。

[混合长度核对](mcheck01.json)在 n33 H800 上用 771、126、349 token 的三份前缀测试，未分配部分填入 NaN。24 行合读与逐行读逐位相同，最大 FP32 参考误差 0.001980 以内。包含长度短于一个 128 token 分块的文档。空闲卡检查后执行 `bash "$N/run.sh" "$GPU" 50 "$N/check_multidoc.py" mcheck01.json`。历史单文档数据对应其记录中绑定的代码版本。

[多文档实测](layout.md)同时加载三份独立文档，按墙钟交错到达。所有对照都合并读出。

[后缀预填充与解码重叠](prompt.md)计入整个查询的输入计算和首 token 时间。R16 起草让第二个 token 提前，同时延迟了第一个。
