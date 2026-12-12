# 在共享前缀场景下安排下一 token 从哪一轮开始计算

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
