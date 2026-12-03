# 深层反馈扩展到其他 batch 与 Ouro-2.6B

源版本 `60291e5`，旧集群 GPU5（Ouro-1.4B）和 GPU4（Ouro-2.6B），
9 个批次、54 个臂均完成并通过共享 AR 输出核对，无本轮测速 OOM。
每臂一次、每请求 128 token，沿用四个手写开发输入；不是冻结 mixed64 成绩。
结果先经 n32 直传新集群，再归档精简收据与图表。未改动原始主矩阵。

![端到端加速与实际计算行数](batch-speedup.png)

Ouro-1.4B 的 B16 上，R1/2/3 加近零分数剪枝得到 3.024× AR，
同轮 LoopCache M1 为 2.955×，单次观测约高 2.3%。B32 仍落后于 LoopCache。
B1/B8 的原 LoopFill N16 更快，固定 N4 不能覆盖低 batch 的宽树收益。

Ouro-2.6B 的 B64 上，该策略为 2.668×，LoopCache M1 为 2.831×，仍落后约 5.8%。
B1 的 LoopFill N16 达 5.438×，N4 深层反馈仅 3.151×。这排除了直接把固定 N4
当作全 batch 解决方案的设想，后续需要把宽度分配与并发下的真实成本联系起来。

图中的逐请求对照阈值为 .05，全局深层策略阈值为 1e-12，不能把两者差异全部归因于配额共享。
单次小幅领先不能当作稳健领先，更不能当作完整 mixed64 或外部 SOTA 结论。

重建：`PYTHONPATH=. python docs/research/global_speculation_forest/experiments/20261203-depth-bands/summarize.py`。
