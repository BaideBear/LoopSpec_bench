# Huginn-3.5B / d8 / historical：B64九组完整对照

B64九组、99个计时臂全部完成，所有方法逐token匹配同组共享SGLang AR，无OOM、中断或重测。
固定候选load_joint16_quiet_metadata：R8/R16/R24全局N3，低负载复制与预算保底规则不改。
源码05a08f1，GPU6，同模型、同物理arena，所有方法预热后统一逻辑空闲槽位顺序。

| 方法 | token/s | 相对AR |
|---|---:|---:|
| AR |283.996|1.000×|
| Forest |492.791|1.735×|
| WaveFront |484.094|1.705×|
| LoopSpec |471.234|1.659×|
| LoopSpec双草稿 |463.387|1.632×|
| CopyLoop |324.541|1.143×|
| PackLoop |310.193|1.092×|
| LoopCache M1 |199.827|0.704×|
| LoopFill N16 |186.858|0.658×|
| LoopCache M2 |179.612|0.632×|
| LoopCache M3 |124.807|0.439×|

候选比本轮九个对手中的最强WaveFront高1.80%。这是R8对照条件下本档的实测领先；
其他草稿、其余batch、独立面板尚未由此覆盖，不能宣称整体SOTA或稳定优势。
Forest累计10536次core、2537472实际行；WaveFront为11664次core、2663424行，分别少约9.67%和4.73%。
更深反馈与工作减少相符，但本轮没有同配置等分预算对照，不能把全部收益归于跨请求分配。
γ和实际行/token在CSV与work图中单独给出；高γ不等于高吞吐。

共有优化按实际路径启用：AR/WFD/LoopFill/Forest为metadata quiet，LoopSpec/双草稿/CopyLoop为atomic阶段复用；
LC与PackLoop保留原生路径。没有HF AR或新校准。PackLoop沿用原成本，跨卡UUID差异与461实测/493估计shape明确保留。
B64 slot=6部分阶段与GPU7短开发实验并行，记录见竞争暂停handover/finite-status；其余当前B64阶段没有该短开发工作。
单次配对不提供方差或充分因果归因；这些限制保留在HTML中。

现有B64终态已直传共享存储并GET回读，1925360bytes，SHA一致。本目录保存精简完整结果、绑定、源/输入核验、CSV和图。
剩余B32/16/8/4/2各9组、B1十组已按原计划衔接，共55组；与本B64合计仍为原跨batch64次执行。
后续保持同一算法配置，新可选暂停字段关闭的跨版本物理行为已与05a08f1回放核验；每档仍记录其实际源码摘要。
B32仅在明确标记下借用同组B64 active-count成本表，原缺项SHA不隐藏。每档终态单独备份，不重复已完成B64。

[HTML与吞吐图](report.html) · [工作量图](work.png) · [CSV](metrics.csv) · [审计与未测覆盖](audit.json) · [B64直传回读](b64-backup.json)。

## B32 新增终态

同一原固定计划的 B32 九组也已完成，共 99 个计时臂全部匹配共享 AR，无 OOM、中断或重测。
与 B64 合计 18/64 组、198 个计时臂；后续 B16/8/4/2/B1 仍在原队列运行。
B32 沿用源码 e06d507，新增可选竞争暂停关闭，旧候选的逐物理 Lane 等价已检查。
本档 PackLoop 原始 calibration 字节缺失，只在显式允许下借用同一组 B64 的 active-count 成本表，
覆盖真实 1..32 活跃数；493 个估计形状和 GPU UUID 差异保留，不是新校准。
这限制了对 PackLoop 的最优性解释，不能省略。备份见 b32-backup.json。
B32 的部分时段与 GPU7 的 Ouro 零分暂停正式任务并行；各方法仍独占同一物理 GPU6，单次测试不提供共享主机影响的方差估计。

Forest 372.072 token/s，最强同档 loopspec_dual 354.965，相对高 4.82%。同样是单次配对，不提供稳定性或跨草稿 SOTA 保证。

## B16 新增终态

原固定计划的 B16 九组、99 个计时臂全部完成并匹配共享 AR，无 OOM、中断或重测。
Forest 204.021 token/s，最强同档 loopspec_dual 203.639，领先 0.19%。
与 B32/B64 合计收齐 27/64 次、297 个计时臂；剩余 37 次原条目继续运行，无重新抽样。
本档 PackLoop 使用原同档成本，仅 GPU UUID 不同；不借用 B64 表、不做新校准。
部分时段 GPU7 运行 Ouro 开发和诊断任务，各臂仍独占同一 GPU6；单次测量不提供共享主机影响的方差估计。
同卡单次配对不等于跨草稿或全档 SOTA。备份见 b16-backup.json。
