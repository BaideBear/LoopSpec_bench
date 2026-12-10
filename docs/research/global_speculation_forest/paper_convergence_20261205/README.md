# 论文方向收敛记录 · 2026-12-05

最新用户范围已收敛为**Huginn主模型、扩大各batch优势、面向HPDC、Raven后续迁移**。
2026-12-06补充：保留原七档领先的组合作为重要正面原型；
剪枝的独立收益未成立不撤销组合结果。优先完成n33 H800 baseline与A800到期交接，
随后在H800扩大优势，见[交接记录](../experiments/20261205-huginn-h800-fixed64/handoff_20261206.md)。
H800现已完成并独立核验64批/768臂，所有输出匹配共同AR：
[H800结果图与报告](../experiments/20261205-huginn-h800-fixed64/report.html)。
首轮无树循环图已实现并完成真实GPU检查，但速度尚未形成可扩大的优势，
包括明确B64 CUDA OOM及容量受限后的负结果，见[原始开发实验](../experiments/20261206-huginn-core-segment-graphs/README.md)。
见[HPDC/Huginn研究计划](hpdc_huginn_plan.md)，其范围覆盖本目录旧的全模型要求。
2026-12-06用户进一步质疑跨请求置信度剪枝的净收益与LoopFill依赖。
新的[研究转向建议](tree_free_pivot_20261206.md)明确不再将未成立的全局剪枝包装为主贡献，
提出先以无树WaveFront验证动态循环状态的分段图执行，并设停止条件；
它是建议与验证计划，尚无新实现或新速度结论，不修改原64目标。
最新独立分配保护路径面板已完成并审计64/64组，所有输出见证匹配共同SGLang AR。
七档候选/本面板最强原参考分别为B1 1.1050×、B2 1.1906×、B4 1.1948×、
B8 1.1488×、B16 1.0392×、B32 1.1010×、B64 1.0529×。
候选包含shared coda；B64预算控制仍比同上下文完整执行慢2.11%，不能把总体领先归于剪枝。
这不是对所有原生实现、所有工作负载或在线serving的SOTA结论。
独立coda面板已完成B1–B32共58组，shared/separate吞吐比约1.0017–1.0247；
B64因KV容量预检失败而缺测。见[单因素报告](../experiments/20261205-huginn-coda-only-fixed64/report.html)。

这次调整将主线收窄为：**共享循环执行器中，利用部分循环状态与依赖闭包进行跨请求工作推进，以形成近期有序提交**。
英文工作标题：**Commitment-Aware Speculative Work Scheduling for Recurrent Serving**。
这是待验证的研究假设，不是已完成的新算法或论文结论。

当前最需要回答的问题是：在候选来源、公共执行优化和资源约束相同时，
跨请求联合分配能否胜过充分调优的独立分配与已有成本感知 admission？
若回答是否定的，就不再用“Forest”包装公共运行时优化的收益。

## 阅读入口

1. [论文方案与实验决策](paper_plan.md)：核心问题、最小算法、实现边界、对照、阶段门槛。
2. [历史与主张台账](history_and_claims.md)：12 轮历史讨论、证据等级、保留/暂停/否决的想法。
3. [相关工作核查](primary_work_audit.md)：MFH 代码、LoopFill、PackLoop 的重叠与区别。
4. [可浏览 HTML](report.html)：上面三份文档的合并阅读版，附现有 Huginn 和最新 native gate 结果图。
5. [原件与哈希清单](source_manifest.json)：原 ZIP、MD、9 个 manifest 成员逐字节核验。
6. [coda前缀共享单独归因](coda_prefix_contribution.md)：上下文与轨迹变化、
   原AR/target验证边界、六个已有单因素开发点及独立64消融合同。

另有[原论文检索清单](literature_manifest.json)。补查SmartSpec等通用工作后，已加入不使用部分stage进度的goodput强控制，
避免将通用动态预算误认为新的循环模型算法。

原 ZIP [保存在这里](sources/2026-11-29_loop.zip)，没有改写其中的历史；
大体积 HTML 只保留在 ZIP 内。另提取了 [完整历史文本](sources/history.md)、
[原始 Forest](sources/original_forest.md)、[Depth–Breadth 提案](sources/depth_breadth.md)、
[旧审查报告快照](sources/agent_review_export_snapshot.md)、
[用户提供的规划 MD](sources/Recurrent_Speculative_Serving_Paper_Plan.md)。
ZIP 中最后的 `.bin` 与这份 MD 字节完全相同，是 UTF-8 文档。

## 这次实际改变的优先级

- P0：相关工作边界核查与 Huginn 正面结果的因果归因；停止继续扩展 Ouro 参数搜索。
- P1：最小 Raven-Llama 资格检查；与 P0 的 Huginn 检验共享判断标准。
- P2：同一生成器、状态容器和执行器中的独立/等额/活跃数/全局分数/全局工作价值对照。
- P3：前两关成立后，做真实时间到达、共享模型实例的在线 serving。
- P4：Raven-OLMo 作为注意力/KV 差异检查；复杂深度宽度联动、shadow、训练策略均推迟。

2026-12-05 已在运行的 native gate 有限实验已收尾：3 个开发组、45 个臂全部匹配共同 SGLang AR，
无失败，但所有 gate 配置均未超过 unit-fast，更未超过本轮 PackLoop。
[独立实验与审计](../experiments/20261205-ouro-native-gate-controls/README.md)保留全部结果。
这进一步支持停止以 Ouro 门控作为下一条主线；它不构成对所有 Ouro 调度的普遍否定。

## 约束没有被附件覆盖

附件里的“新校准数据库”“3–5 次重复”等是历史提议，不自动成为执行指令。
当前仍使用已约定的固定 **64 次 batch 执行、每臂一次**协议、共同 SGLang AR，
不重新跑 HF AR、不追加独立成本校准。论文阶段需要的稳定性证据列为待满足条件；
单遍结果不报告置信区间或稳健 SOTA。

当前外部 goal 保持未完成；这份方向调整不等于已经达到所有 batch 档位的性能目标。
此轮没有启动新的 Raven GPU 实验，也没有修改已有 baseline 的算法行为。

后续执行已发现一项分类修正：Shared-Coda会改变浅层draft上下文，不能只作为等价的公共kernel优化。
[Huginn归因实验](../experiments/20261205-huginn-attribution-controls/findings.md)已经完成：
六个开发组、54个计时臂全部匹配共同AR，无OOM或容量失败，终态备份已回读核验。
24对plain/metadata控制的工作计数相同，观察吞吐改善5.07%–42.52%；
当前纯global path-score分配未通过独立净收益门槛，不扩大为正式64测试。
这些开发结果支持继续分离上下文、执行与调度贡献，不能证明新的全档位SOTA。

Raven-Llama已有[作者页面元数据观察记录](primary/raven-llama/README.md)，
但集群获取元数据超时，尚未下载权重、验证权重身份或完成运行时适配。
下一轮工作的入口是部分循环状态/依赖/成本的真实机会证据，以及Raven的适配资格；
不能把元数据可读当作跨模型实验已经成立。

## 复核方式

`archive_inputs.py --history <原ZIP绝对路径> --plan <原MD绝对路径>` 重验输入与归档；
`build_report.py` 从上述 Markdown 和已保存图表生成 HTML，不运行模型或产生新测速。
MFH 最小源码快照及逐文件 SHA/blob 见 [primary/mfh/manifest.json](primary/mfh/manifest.json)，
固定于 `d0b01f7386d3b1856845f5ab41798783db2c27cf`。
