# Huginn 完整序列差异：同框架 AR / draft 诊断

日期：2026-11-26–27。主检查使用各框架自己的无 draft 全深度 AR，HF 仅保留为跨框架辅助参考。此前报告只用 HF 作为当前延迟矩阵的完整参考，因此“与 HF 不一致”不应直接解释成“投机接受/拒绝逻辑出错”。

## 对照协议与结果

同一 Huginn 固定权重、BF16、32 循环、相同输入 token ID、seed=20261125 与位置初始化库；GSM8K/MATH-500/HumanEval 各前 5 题、batch=1、128 输出 token。新增 60 条 AR 请求，与 360 条已有投机请求对照；每组投机三次重复输出完全相同，表中每题仅计一次。诊断耗时不用于 AR 加速比。

WFD 通过相同 CUDA Graph R 实现执行全深度串行 AR；LoopSpec/CopyLoop 不传 --loopspec，使用 LoopedRecurrentServingModel 完整前向。LoopCache 没有公开 batch AR 解码器，采用同一 BatchModel 的 prepare_batch、initialize_rows、advance_rows×32、finish_rows 与同一 indexed_batch_attention Triton kernel，宽度固定 1、无草稿、无提前提交。该项是明确记录的诊断适配。

| 方法 | 与自身 AR 完整一致：depth 8 | 与自身 AR 完整一致：depth 16 | 自身 AR 与 HF 完整一致 |
| --- | ---: | ---: | ---: | ---: |
| wfd | 8/15 | 10/15 | 12/15 |
| loopspec | 6/15 | 7/15 | 5/15 |
| copyloop | 7/15 | 8/15 | 5/15 |
| loopcache | 7/15 | 10/15 | 9/15 |

跨框架差异和同框架 draft 差异都存在，不能相互替代。例如 gsm8k:0 的 LoopSpec/CopyLoop 首 token 为 428，自己的 AR 首 token 同为 428，而 HF 为 269。该首 token 差异不经过投机验证，不能归因于 draft。

## 采样与首次分歧 logits

所有请求 mode=greedy。服务端实际 temperature=0、top_k=-1、top_p=1；SGLang 在 greedy 分支执行 torch.argmax，LoopSpec/CopyLoop 的 GreedyDecisionPolicy 同样为 torch.argmax；LoopCache 为 logits.argmax；WFD 的 direct/draft/verify 均以 argmax 决策。配置文件中 temperature=0.7 仅供非 greedy 模式，不是本轮生效温度。

重跑三条 WFD 样本的两个草稿深度，AR 和投机完整输出分别复现原结果，且所有实际直接/验证决策均等于各自 logits 的 argmax。首次分歧之前 AR/draft 输入前缀相同，以下 logits 来自同一 WFD graph R 实现：

| 样本 | 深度 | 首次分歧 token | 候选 token ID | AR logits | draft logits |
| --- | ---: | ---: | --- | --- | --- |
| gsm8k:4 | 8 | 19 | 48 / 57 | 14.625 / 14.6875 | 14.75 / 14.75 |
| math500:4 | 8 | 9 | 1742 / 56690 | 13.6875 / 13.6875 | 13.625 / 13.6875 |
| math500:4 | 16 | 9 | 1742 / 56690 | 13.6875 / 13.6875 | 13.625 / 13.6875 |
| humaneval:2 | 8 | 52 | 7586 / 14513 | 11.75 / 11.75 | 11.6875 / 11.75 |

math500:4 的第 9 个 token：AR 对 token 1742 与 56690 都给出 13.6875，argmax 选择较小索引 1742；draft 对 token 1742 给出 13.625，对 56690 给出 13.6875，因此选择 56690。两个分支都遵守相同 argmax 规则；差异发生在模型算出的 logits 上，不是随机抽样或不一致的并列处理。该量级为对应 BF16 区间的一档表示间隔。

## 精度辅助对照与归因边界

将相同 BF16 已舍入权重和初始状态上转 FP32，使用本框架 eager AR/draft：上述三题、两个草稿深度共 6/6 组的 128-token 完整序列一致。因 varlen Flash 不支持 FP32，FP32 控制关闭 CUDA Graph 并走参考 attention 路径；该实验同时改变精度和 kernel，只能支持数值执行路径对这些案例有影响，不能声称单独隔离了 BF16 或证明其他方法全部差异都同源。

已排除所检查案例中的随机采样选错；已观察到跨框架 prefill 差异和同框架并列/近似并列 logits 排序变化。WFD 的不同 wave 宽度、逐行 varlen attention 和多位置 coda 与串行 AR 的运算形状不同，在 BF16 中会形成数值差异。LoopSpec、CopyLoop、LoopCache 也保留同框架 AR/draft 不一致，尚未逐位置完成层级归因，不能据此排除其缓存/调度实现问题。

[逐题比较 CSV](benchmarks/huginn_native_ar_20261127/native_comparisons.csv)、[完整 logits 与对照汇总](benchmarks/huginn_native_ar_20261127/summary.json)、[来源哈希审计](benchmarks/huginn_native_ar_20261127/audit.json)。原始 AR 输出位于本机 results/huginn_native_ar_20261126；所有诊断与历史性能记录分目录保存，主表严格序列差异标记不清除。
