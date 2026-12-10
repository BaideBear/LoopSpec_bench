# Huginn R8 对照：无条件 suffix 扩张明显拖慢当前候选

代码 `7c8052cf7e22ddefaf0b0ee6b7bfd65e284b27ae`，Huginn-3.5B BF16，目标深度 32，
B64，每请求 128 输出 token，GPU4，同一执行器共享 AR。每臂一次，仍使用手写开发输入，
不属于冻结 mixed64。5 个臂全部匹配完整 AR，没有 OOM 或运行失败。

| 方法 | 相对 AR | 计算行 / 解码 token |
|---|---:|---:|
| AR | 1.000× | 32.000 |
| WaveFront，draft R8 | **1.407×** | 37.008 |
| CopyLoop，draft R8 | 1.042× | 60.173 |
| Forest：R8 单分支，全局 N4，无 suffix | 1.302× | 36.772 |
| Forest：R8 单分支，全局 N4，有 suffix | 0.990× | 44.677 |

![同卡深度8对照](speedup.svg)

两个 Forest 臂使用相同读出、单分支生成、预算和排序，仅 suffix_budget 从 0 改为 4。
启用 suffix 后，吞吐下降约 23.9%，每解码 token 的计算行增加约 21.5%。
这是本轮开发输入上的实际代价，不是对所有 context-copy 工作的普遍结论。

无 suffix 控制已经接近精简单路径，但比 WaveFront 慢约 7.4%，仍没有胜出。
两者实际计算量也略有不同：Forest 的单分支取 Top-k 第一项，WaveFront 取 argmax，
同分排序及预算处理可能影响投机轨迹；没有记录逐节点轨迹，不能将时间差全部归因于某一个组件。
只有最终输出一致已经得到验证。

## 下一步假设

目前浅层分叉受门控，根节点 suffix 查询和新浅层节点的 suffix requery 仍会无条件发起。
下一轮应把“是否发起 suffix 扩张”也交给已取得的 draft 读出：
先比较无 suffix、原无条件 suffix、草稿信号支持后才创建 suffix 三个控制。
记录触发次数、实际复用和废弃计算；保留全深度提交与跨请求预算。
不能通过离线目标答案选择候选，也不能把中间置信度当作提交证书。

原强基线、B1 最好路径和 mixed64 冻结输入保持不变。这个候选尚未达到 SOTA，
因此不将此次筛选扩成全部正式矩阵。

[指标](metrics.csv) · [审计](audit.json) · [原始收据](b64.json.gz) · [重建脚本](summarize.py)
