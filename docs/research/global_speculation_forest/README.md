# Global Speculation Forest 研究记录

**负载边界已确认：**[B16/B32十臂](experiments/20261205-huginn-direct-load/report.html)
全部匹配共同AR；local direct相对full分别约−2.7%/−0.9%，不将min16规则推广。
已冻结[protected_direct_active64的完整固定64方案](experiments/20261205-huginn-protected64-independent/README.md)：
活跃数低于64回退同驻留完整执行，达到64才保护路径；保留原九baseline并增加同轮完整执行控制。
新规则不继承此前B64加速比，实际状态以新队列收据为准。

**最新执行效率资格检查：**[直接读取实际节点的选择器](experiments/20261205-huginn-direct-selector/report.html)
完成B64一个开发组五臂，全部匹配共同AR；reference/direct的实际工作与决策计数相同。
local direct401.257 token/s，full394.253，单遍观察高1.78%；global direct390.370未胜出。
不是新SOTA或正式64结论。下一步先检查B16/B32的负载边界，不将一个开发点推广至全档。

**当前范围（2026-12-05最新用户调整）：**以Huginn为主模型，扩大各batch优势并面向HPDC收敛论文；
Raven作为后续结构迁移，Ouro旧结果保留、不再分配新搜索算力。
见[HPDC研究计划与贡献门槛](paper_convergence_20261205/hpdc_huginn_plan.md)。
这项范围调整覆盖下文旧的全模型目标表述；Huginn全档稳健领先及论文机制仍未完成。

**最新实验终态：**[执行预算B64九臂](experiments/20261205-huginn-stage-budget/report.html)
全部匹配共同AR，无OOM、中断或重跑。cap3少算约5%–6%却增加约16%–21%的core调用，
shared吞吐相对完整执行下降约9%–12%；不推广为正式64，也不宣称跨batch分配有效。
已有轨迹的[一步路径诊断](experiments/20261205-huginn-stage-budget/path-diagnostic.json)
提示硬上限会暂停大量原轨迹最终提交的行；已实现[保护路径的四臂对照](experiments/20261205-huginn-path-budget/README.md)，
通过43项CPU检查。[GPU四臂已全部正确完成](experiments/20261205-huginn-path-budget/report.html)，
完整执行392.439 token/s，保护路径local/global为389.707/386.658；core增幅约2%，
但没有建立净加速，不扩正式64。local约−0.70%的单遍差异不能建立稳定排序。

**后续状态机会诊断：**[独立B8/B64四条真实轨迹](experiments/20261205-huginn-state-opportunity/report.html)
已完成并匹配原控制与共同AR；B64约95%的执行步有root进度差异，但祖先多行闭包只占约0.2%，
简单剩余工作加权也没有改善事后提交行指标。没有新速度结论。
后续[驻留/执行预算分离对照](experiments/20261205-huginn-stage-budget/README.md)已完成GPU筛选，
结果见上；负结果与原始工作量证据保留。

**上一轮归因终态：**[Huginn上下文/执行/分配归因](experiments/20261205-huginn-attribution-controls/findings.md)
完成六个开发组、54臂，全部匹配共同AR，无OOM/容量失败。metadata的24对控制工作计数相同，
观察提速5.07%–42.52%；当前纯global path-score分配没有独立净收益证据，不扩大该配置正式64。
[结果图](experiments/20261205-huginn-attribution-controls/report.html)保留源输入、共同arena、审计与GET备份。
Shared-Coda改变draft上下文，已修正此前将其笼统视为公共kernel优化的分类。

**2026-12-05方向调整：**已归档用户提供的规划MD与12轮ChatGPT历史，进入[论文收敛方案](paper_convergence_20261205/README.md)（[合并HTML](paper_convergence_20261205/report.html)）。
主线收窄为共享循环执行器中的跨请求投机工作调度；优先Huginn因果归因、MFH强对手核查及Raven-Llama资格检查。
暂停Ouro新机制搜索、任意深宽联动和shadow扩展，不追加独立成本校准。原性能goal保持未完成。
既有原生gate有限检查已完成45臂、全部匹配共同AR，但三阈值均未胜出；
[结果与审计](experiments/20261205-ouro-native-gate-controls/README.md)已收取。下面的历史“待测/运行中”叙述按当时状态保留。

[近期算法与实验审查报告](agent_review_report_20261205.md)（[HTML及汇总图](agent_review_report_20261205.html)）汇总当前实现、正负结果、证据边界和交给其他 Agent 的审查问题。

最新终态：Huginn d8 historical、Huginn d8 independent、Huginn d4 historical、Huginn d4 independent 四个候选面板均已完成各自 64 次冻结批推理；四个面板的候选均在 7/7 档观察超过同轮九个投机基线。B16的0.45%小优势不能声称稳定。Ouro 主面板仍未达到全档最强；Ouro中间四档52臂已收回，linear仍低于PackLoop；gap三档24臂已收回，均慢于原Forest。整体目标尚未完成。下文保留各阶段历史状态，不代表当前仍在运行。

2026-12-05新增：[深度/宽度联动45臂](experiments/20261205-ouro-depth-breadth-controls/report.html)及[结构margin30臂](experiments/20261205-ouro-unit-margin-controls/report.html)均已完成，75臂全部匹配共同AR，但未超过强参考，不扩大完整64。R12/Top2增加了实际行，unit margin虽减少core和行却未带来一致净收益；B64 unit fast仅为同轮最强的0.9487倍。下一轮[原生gate的Extend/Wait](native_gate_followup.md)已通过CPU行为检查、GPU速度待测，保留成熟R3并检查实际coda/head节省与同步成本。

[全部 HTML 报告与图表入口](experiments/index.html)同时链接正式基线和后续开发实验。

2026-12-05补充：[Ouro-2.6B资格检查](experiments/20261205-ouro26-unit-margin-controls/report.html)结束，B16的15臂全部匹配共同AR，但unit fast为PackLoop的0.8298倍。B64模型加载阶段KV容量拒绝（need 160256 / available 133734），没有计时点；原日志、退出码和GET回读备份均保留。按实际slot0共同arena修正的[独立B64变体](experiments/20261205-ouro26-unit-margin-slot64/report.html)已完成15臂、全部匹配AR，unit fast为PackLoop的0.8954倍；不覆盖原失败。

最新确认：新N16/N12/N3候选的Huginn d8 / historical完整64次已结束，704臂全部匹配共同AR，无OOM、中断或重复。B1/2/4/8/16/32/64相对同轮各档最强基线分别领先16.25%/13.97%/13.59%/12.00%/0.45%/4.86%/2.12%；[完整报告与图](experiments/20261204-huginn-middle12-b8/report.html)。同一188c396源码、同一候选计划和GPU7；B8九组与后续55次的队列顺序、依赖、全部终态及服务器备份GET已严格核验，PackLoop原成本也重新绑定核验。B16接近单遍噪声，不能称稳定领先；此结果只覆盖本候选d8历史面板，尚非跨草稿、独立面板或全模型SOTA。

前一N16/N3候选的Huginn d8 / independent B32也完成原九组、99臂全部匹配共同AR，285.365 token/s比最强WaveFront 259.871高9.81%；[独立面板报告](experiments/20261204-huginn-independent-high/report.html)。
该候选B64原0.92预算在计时前触发KV容量拒绝，不是CUDA OOM；相同六组以各方法共同的0.94预算在GPU6重试已全部成功，363.232 token/s比同轮最强WaveFront 341.401高6.39%，66臂全部匹配AR。独立面板当前验收15/64次，其余49次未测。
两个候选、面板及内存配置分别保存，不能拼成同一条曲线。PackLoop沿用旧成本表，跨卡差异明确记录，没有新校准。
新N16/N12/N3候选的[独立完整64次](experiments/20261204-huginn-middle12-independent64/README.md)已在GPU6启动，PID3316960；按原七档配额重测全部方法和共同AR，不复用旧候选成绩。计算代码逐字节与历史188c396一致，运行器42cadee支持B64各臂共同0.94预算。23项CPU检查通过；新候选B64原六次现已完成，66臂全部匹配AR，358.794 token/s比同轮最强WaveFront340.047高5.51%；当前验收6/64次，其余58次继续，旧N16候选成绩不复用。
GPU7原历史队列已结束；[同候选d4历史64次](experiments/20261204-huginn-middle12-d4-historical64/README.md)在有限Ouro对照结束后自然接续，源42cadee计算代码与188c396逐字节相同，无新校准。独立d8队列仍在GPU6运行。前一候选独立B64的成功终态于2026-12-04 18:38北京时间核实，其成绩不计入新候选。

更早的N3联合候选Huginn d8 / historical完整64次已收齐：5/7档超过同档九个对手，但B4/B8分别落后26.47%/21.69%。
Ouro d1 / historical B64仅零分暂停的九组全部输出一致，1099.018 token/s仍落后M1的1207.737约9.00%。
首轮完整Ouro64次也未达到目标。全模型、全档位SOTA目标保持未完成；后文按轮次保留历史记录。

本轮Ouro试验来自[已有分支精确margin审查](incumbent_margin_review.md)：暂缓弱优势挑战，减少已投入链的浪费。
原Forest不会仅因赢家变化就立即删除旧链。精确gather旧子logit与只gather控制已通过本地/远端各56项CPU检查；[有限B32/B64对照](experiments/20261204-incumbent-margin/README.md)已在原GPU6任务自然结束后完成B32/B64共10个开发臂，全部匹配AR；真实发生8/16次hold，但没有减少行或core forward，B64仍落后M1，不扩大正式64次。GPU6已释放，GPU7继续原历史队列。

轻量活跃链与全局分支缓存已完成三个开发任务、16个计时臂，全部匹配 AR；B64 恢复有效但净提速未成立。
[短窗口诊断](experiments/20261204-shadow-profile/report.html)已完成，GPU kernel 总时长相近，不能据此把全部差距归因于 Python。
[窄链增加后缀前瞻](narrow_chain_horizon.md)已实现并通过本地/A800各30项检查；已完成15个A800开发计时臂，全部匹配AR但B64净收益未成立；共享执行预算也已完成21个A800开发臂，真实借用成立但净加速未成立，保留完整负结果。保护前缀的新预算已通过本地/A800各42项检查，正在独立GPU对照；整体 SOTA 目标仍未达到。

新增[互斥分支与提前差值对照](experiments/20261204-exclusive-early/report.html)完成12个开发臂，全部匹配AR。B64真实省行11.59%，但core增加10次，仍落后M1；提前hold也未改善净吞吐，不扩展正式验收。后续隔离单路径读出成本，不能把行数减少直接当成速度收益。

再完成[单路径归一化读出成本对照](experiments/20261204-unit-readout/report.html)10臂，全部匹配AR。同argmax、同实际工作下省掉归一化/Top2后，B32/B64分别提升3.94%/6.84%，但相对M1为+6.20%/−4.27%，尚不扩大正式验收。单位权重明确是受限单路径的结构标记，不能冒充宽树中的概率。[共享空余预算保留跨深度歧义](ambiguity_borrowing.md)也已完成12个开发臂、全部匹配AR；各17次真实借用、48/96个实际借用cell，但均未减少core。B64仍落后M1约4.81%，不扩大正式验收，保留[负结果图表](experiments/20261204-ambiguity-spare/report.html)。

下一步没有直接扩成“延后target攒窗口”：最简[CPU因果窗口控制](experiments/20261204-window-cadence-cpu/report.html)在完全正确draft下也未减少core，有拒绝时反而增加；这不代表GPU打包没有价值，但不能把等待直接算成串行收益。[单路径Forest的线性执行控制](experiments/20261204-unary-specialization/report.html)也完成14个GPU开发臂，全部匹配AR、无OOM。B64 split为953.141 token/s，比原unit Forest高5.50%、比同轮M1高2.37%；B1仅25.365，落后LoopFill16约32.99%。GPU总工作计数一致，尚无逐pass GPU轨迹和独立主机时间归因；中间档与PackLoop EOQ尚未覆盖，不进入全档正式推广。这是已有策略的实现控制，不是新的共享算法。

用户于 2026-12-03 提交的[原始思路](Loop_Global_Speculation_Forest.md)按字节原样归档。
SHA-256 为 `7bf3689f45c92edf44a1d9717b79894b516b99c480a2a45fd9880f0e1cab66e2`。
原文的算法、公式和 Go/No-Go 门槛属于研究假设，尚不是已验证结论。

同日新增的 [Depth–Breadth 研究思路](Loop_Depth_Breadth_Forest_Research.md)已原样归档。
[与当前实现的关系](depth_breadth_integration.md)区分全局剪枝与生成前的 Extend/Fork/Wait，
并明确原文诊断数据的证据边界。当前优先进行[置信度跨请求剪枝](confidence_pruning.md)；
不因新文档的建议而恢复大规模校准或重复测速。

目标保持为固定 mixed64 测试的所有档位达到当前强基线水平，大 batch 必须超过最强基线，B=1 达到或尽可能接近最强基线。
这里的“最强”首先指本项目九个已测方法，不能据此宣称超过所有公开工作。
公开论文的新颖性与外部 SOTA 需另行核对。暂不引入训练或有损提交。

## 冻结验收与数据边界

- 沿用冻结计划 `1f626be4f48d94b9314370924034795a9ae28bc67fdaacad8fab10b7c7e4a7cc`。
  每个模型、草稿标签、面板在 B=1/2/4/8/16/32/64 合计 64 次批推理，每臂一次。
- 主矩阵 84 档、756 个基线成绩保持原样。固定批历史与独立面板分别报告。
  强对手同时检查相同草稿档和跨草稿的最好成绩，不能只胜过 N=8 LoopFill。
- 共用同卡、同输入、同精度、同输出预算的全深度 SGLang AR。正式候选还需和最强对手同卡配对。
  不运行 HF AR。不额外进行大规模成本校准。一次计时可供筛选，接近噪声的差距不能宣称稳健领先。
- [84 档目标表](baseline_targets.csv)由 `python -m scripts.analyze_forest_targets` 重建。
  N8 消融与主矩阵是不同实验，表中的归一化差距只用于筛选，不能当作同轮胜负。
- 手写[开发输入](development-prompts.json)用于初轮筛选。运行器归档实际 token IDs，检查与已冻输入无重合。
  开发批不计入 mixed64 成绩。冻结评测用于验收，若看完其结果再改策略，记录为探索迭代并安排独立确认。

## 已确认的瓶颈与可证伪假设

N8 在 B64 的历史/独立面板加速分别为 Ouro-1.4B 的 1.078/1.070×、Ouro-2.6B 的
1.707/1.561×、Huginn 的 0.846/0.793×。对应最强主矩阵成绩明显更高。
N8 每输出解码 token 的循环计算行数约为 Ouro-1.4B 6.97/6.41、Ouro-2.6B 5.91/6.07、
Huginn 54.89/51.96，均超过完整 AR 的 4 或 32。
减少废弃计算是机会，但必须确认是否因更长串行等待而抵消收益。

历史面板的同一批请求是同输入的确定性副本，无法预期仅靠候选质量异质性获得全局预算收益。
因此全局分配、Loop 进度利用、物理行打包都必须单独对照。不能把固定 N 调小的收益归因于 Forest。

## 2026-12-03 第一轮实现

`bench/recurrent/forest.py` 通过已有 `Runtime.BatchPolicy` 接口接入同一 SGLang ModelRunner。
复用 LoopFill 的候选、浅层读出、后缀检索和精确提交。
每个活跃请求的精确根节点每轮必进，剩余预算按路径分数在 batch 内选择。
被暂停节点保存已有 hidden/KV，仅在祖先对应深度已完成或同轮合法推进时才能恢复。
统计全部执行、提交、废弃和未决 cell，末尾候选也计入，不把在途工作当成接受。

首轮对照为 AR、原 LoopFill N16、N8、独立执行上限 2、全局平均执行上限 2/4，以及
路径分数除以剩余 Loop 数的实验评分。后者只是未校准启发式，已有执行量不是可追回的收益。
“2”是每活跃请求平均每轮最多执行两个 cell，含必进根节点，不是树的 N=2。

这版保持每请求 N16 的驻留上限，尚未实现全局驻留预算、Row Bundle 成本模型和物理行打包。
因此它是 B2/B3 的执行预算对照及进度评分探针，不能标成完整 B6。
原九个基线的入口和默认参数不变。

首轮 A800 开发探针已完成。[结果与下一轮判断](experiments/20261203-execution-budget/README.md)。
14 个臂全部匹配共享 AR，但简单全局执行预算仍未超过 N8 LoopFill，尚未达到强基线目标。

第二轮已接入精确因果链打包并完成 A800 检查，[结果](experiments/20261203-tree-layout/README.md)
显示打包控制仍然退化。所有 20 个臂匹配 AR，保留实验开关，不更改基线默认布局。

第三轮[跨请求置信度驻留剪枝](experiments/20261203-confidence-pruning/README.md)也已完成。
17 个臂匹配 AR，真实配额转移得到确认，但当前全局 N8/N4 没有一致速度收益，远未超过强基线。
第四轮[生成前的分叉/等待门控](experiments/20261203-generation-gates/README.md)已完成三模型 32 个开发臂。
全部匹配 AR，固定单分支改善部分大 batch 结果，但置信度门控没有超过强对照。
Huginn [较深读出与 suffix 的独立对照](experiments/20261203-huginn-deep-control/README.md)也已完成，
5 个臂匹配 AR；无条件 suffix 增加了明显无效计算。
第五轮 [draft 触发 suffix 扩张](experiments/20261203-suffix-gates/README.md)完成 17 个臂且全部匹配 AR，
减少查询有效，但全局预算和更宽 N8 仍未赢过逐请求预算，更未超过强对照。
[保持选择语义的主机端优化](experiments/20261203-host-work/README.md)也完成 10 个臂，输出和执行量
均已核对；仍未超过强对照。
[较深读出与反馈剪枝](experiments/20261203-depth-feedback/README.md)完成 14 个开发臂，
最好结果与同轮强对照的差距缩小至 Ouro 约 4.3%、Huginn 约 0.8%，但尚未胜出。
截至这一轮，8 轮共 129 个开发臂全部输出一致，无测速 OOM；完整 mixed64 候选验收尚未开始。
当前没有候选达到完整 mixed64 的目标。

随后完成 [Ouro 跨 batch 与 2.6B 对照](experiments/20261203-depth-bands/README.md)的 54 个开发臂，
以及 [Lane 构建优化](experiments/20261203-flat-plan/README.md)的 12 个开发臂，均匹配共享 AR。
已归档开发臂合计 195 个；Ouro-1.4B B16 出现一次约 2.3% 的小幅领先，
但低 batch 和大 batch 仍未全面达到强对照，Lane 优化也没有端到端收益。
[新集群迁移证据](migration_20261203/README.md)另含三模型共六个短验证臂，不计入开发测速数量。

12 月 4 日新增归档 [100 个已完成开发臂及图表](experiments/report_20261204.html)，
累计 295 个开发测速臂均匹配共享 AR；另有六臂短验证确认同进程实际模型与 KV 复用。
补齐了 Huginn 七档 batch、Ouro B2/B4、多样输入以及 winner-only 深层改判对照。
Huginn 中等 batch 的深层反馈收益在多样输入中仍出现，但 B64 尚未超过 WFD8。
Winner-only 虽降低废弃计算，吞吐仍退化。下一项开发假设为[条件中间读出](conditional_feedback.md)。
随后[条件读出的六臂 B64 对照](experiments/20261204-conditional-feedback/README.md)全部匹配 AR，
策略省略约 58% 的 R16 读出请求（当时仍完整执行 coda/head），但仍未超过同轮 WFD8，累计归档 301 个开发测速臂。
再完成 [真实词表行选择和流水线行预算的七臂对照](experiments/20261204-rowcap-selective/report.html)，
全部匹配 AR，累计归档 308 个开发测速臂。N3 确实限制峰值行，词表选择确实减少物理投影行，
但两者仍未超过 WFD8；匹配的全局 N3 也未优于逐请求 N3。
这些都是开发实验，正式 mixed64 候选验收仍未开始。

随后完成[共享 coda 缓存的八臂 B64 对照](experiments/20261204-shared-coda/report.html)，
全部匹配 AR，累计归档 316 个开发测速臂。共享缓存改变 draft 上下文，只带来约 2% 的小幅变化，
本轮最好 Forest 仍落后 WFD8 约 7.5%。下一项独立控制是[回收完成请求的固定行预算](capacity_recycling.md)，
用同总预算的均分版本区分“尾部预算回收”与“置信度跨请求分配”的贡献。
[该控制的六臂实测](experiments/20261204-capacity-recycling/report.html)也已完成并匹配 AR，累计 322 个开发测速臂。
额外尾部额度没有减少 forward 数，均分回收接近同轮 WFD8，但全局回收退化，尚不能作为正式主候选。
跨轮基线速度变化较大，保持各轮配对并记录限制，不把一次接近当成稳健领先。

[首草稿保护的五臂开发对照](experiments/20261204-root-draft-floor/report.html)随后在常驻 GPU7 完成，
全部匹配 AR，累计 327 个开发测速臂。直接统计发现原全局策略没有剪除任何请求全部合格根子节点，
保护机制没有改变执行工作，也未超过 WFD8。当前测试[共同执行器的槽位状态存储](tensor_state_storage.md)，
同时为 WFD 和 Forest 提供开关，检查逐节点 tensor 管理能否减少；尚无 GPU 性能结论。

该[状态存储的七臂 GPU 对照](experiments/20261204-tensor-state-bank/report.html)现已完成并匹配 AR，
累计 334 个开发测速臂。模型工作量不变，但 WFD/全局 Forest/逐请求 Forest 分别退化约
21.7%/11.6%/12.4%；显式 gather/scatter 版本保持关闭，不能作为高效底座改进提交到正式配置。
随后实现并完成[完整前沿状态复用的七臂对照](experiments/20261204-frontier-state/report.html)，
累计 341 个开发测速臂。全部匹配 AR，复用确实发生且模型工作量一致，但吞吐变化不一致：
逐请求 Forest 提升约 4.4%，WFD 与全局 Forest 分别退化约 4.4%/1.6%；保持默认关闭。
随后完成[剩余 loop 数修正排序的六臂对照](experiments/20261204-remaining-residency/report.html)，
累计 347 个开发测速臂。全部匹配 AR，但全局/逐请求版本均未缩短最长串行路径，
实际工作略增、吞吐下降，仍未超过 WFD8；不启用为默认。原始分数的排序/剪枝仅约 0.066 秒，
不能用排序成本解释全部差距。正式 mixed64 候选验收仍未开始。

随后完成[事件记账的六臂对照](experiments/20261204-event-accounting/report.html)，
累计 353 个开发测速臂。输出、工作量和完整剪枝轨迹一致；全局/逐请求 Forest 本次分别
改善约 1.5%/0.7%，仍落后同轮 WFD8 约 4.6%/3.1%。主机记账重复减少，但这不能替代算法收益。
随后完成[历史分数衰减的六臂对照](experiments/20261204-feedback-memory/report.html)，累计
359 个开发测速臂。全部匹配 AR，但实际工作与最长路径均增加；全局下降约 4.2%，
逐请求单次提升约 1.2%，仍未超过 WFD8。历史记忆保持默认关闭。
记忆引入了 4 个请求步骤失去全部根子节点的情况（必要精确根始终推进），
随后完成[历史记忆与首草稿保护五臂对照](experiments/20261204-memory-root-floor/report.html)，
累计 364 个开发测速臂。保护消除了四次首草稿丢失，最长路径 1384→1344，
仍长于无记忆的 1320，吞吐仍落后 WFD8 7.1%。历史记忆继续默认关闭。
随后完成[连续无事件 loop 调度合并的六臂对照](experiments/20261204-quiet-windows/report.html)，
累计 370 个开发测速臂。配对的模型工作与逻辑轨迹完全一致，调度轮减少约 75%–84%，
但吞吐未提升；本地诊断发现新路径的通用对象复制开销。
随后完成[直接构造 quiet lane 的六臂对照](experiments/20261204-quiet-direct/report.html)，
累计 376 个开发测速臂。Forest 351.3→363.0 token/s（+3.32%），计算与逻辑轨迹完全相同，
仍低于同轮最强 WFD8 的 369.5 token/s 约 1.78%；未达到 SOTA，开关仍默认关闭。
随后实现并完成[连续 core / KV 路径元数据复用的十二臂对照](experiments/20261204-quiet-execution/report.html)，
累计 388 个开发测速臂。AR/WFD8/Forest 相对原路径分别提升 12.55%/33.88%/39.11%，
各自的配对模型工作与逻辑轨迹不变。优化后的 Forest 为 488.3 token/s，WFD8 为 484.7，
单次差距仅 0.74%，尚不能认定稳定领先或 SOTA。
随后完成 [B32/B16 的十二臂匹配对照](experiments/20261204-quiet-bands/report.html)，累计
400 个开发测速臂，全部匹配共享 AR。全局 N3 比优化后的 WFD8 分别快约 3.1%/6.9%，
但逐请求 N3 又比全局版快约 3.1%/2.9%；跨请求分配优势仍未成立。
随后完成[保底 N3 再按置信度借用的十八臂对照](experiments/20261204-local-quota/report.html)，
累计 418 个开发测速臂，全部匹配 AR。借用相对逐请求版在 B16/B32/B64 分别为
+0.53%/−0.49%/−2.87%；平均请求步数下降 0.91%，最长路径仍为 1280 步，计算行增加
1.72%。随后完成[在线进度与正路径分数限制借用的八臂 B64 对照](experiments/20261204-borrow-gates/report.html)，
累计 426 个开发测速臂，全部匹配 AR。条件减少了额外行，但最长路径仍为 1280；
无条件借用与逐请求版的快慢顺序还跨轮反转，不能以小幅单次差距宣称领先。
门控保持默认关闭。随后完成[R24 反馈七臂 B64 对照](experiments/20261204-r24-feedback/report.html)，
累计 433 个开发测速臂，全部匹配 AR。全局／逐请求配对分别提速 4.96%／3.21%，
实际最长路径减少 80／32 步；解码 coda/head 行增加约 32%，成本已计入耗时。
R24 逐请求版为 512.6 token/s，比同轮优化后 WFD8 快约 6.25%。随后完成
[B32/B16 的十四臂扩展](experiments/20261204-r24-bands/report.html)，累计 447 个开发测速臂，
全部匹配 AR。全局 R24 在两个新增档位比自身旧配置快约 8.1%／7.0%，逐请求约 1.4%／4.1%。
还不能宣称全部强基线或正式 mixed64 达标；下一项[原子周期执行复用](atomic_cycle_execution_plan.md)
用于补齐 LoopSpec 等强对照可兼容的公共优化，再进行正式比较。
随后完成[LoopSpec 单／双草稿原子周期执行复用的十一臂 B64 对照](experiments/20261204-atomic-cycle/report.html)，
累计 458 个开发测速臂，全部匹配 AR。单／双草稿 metadata 相对各自原路径提升
32.65%／19.31%，真实 core、coda/head 行及每请求工作保持一致。全局／逐请求 R24
本轮比优化后 WFD8 快 6.81%／3.54%，但跨轮快慢次序反转，不据此选择全局赢家。
随后完成[B1–B32 的 42 臂同代码对照](experiments/20261204-atomic-bands/report.html)，累计 500 个开发测速臂，全部匹配 AR。
优化后的双草稿 LoopSpec 是 B1–B16 最强对照，WFD8 是 B32/B64 最强对照；
全局 R24 在 B32/B64 分别领先 11.09%/6.81%，B1 距该有限对照约 2.07%，B4 仍落后 1.92%。
全局与逐请求的稳定优势仍未成立；这些数据不包含全部九个基线、R4 优化后对照或正式 mixed64。
[冻结候选验收接入核对](mixed64_candidate_integration.md)确认原配额、输入和 single-pass 入口；当前没有启动正式候选验收。
随后完成[CopyLoop 公共执行复用的 B64/B1 二十臂对照](experiments/20261204-copyloop-cycle/report.html)，
累计 520 个开发测速臂，全部匹配 AR。CopyLoop metadata 在 B64/B1 分别提升 32.36%/9.19%，
模型工作量不变；B1 CopyLoop 29.379 token/s，明显高于 R24 的约 13.8，低 batch 仍差约 53%。
下一项算法方向转向[低并发复制容量及批次尾部预算](low_load_copy_capacity.md)，先做容量/后缀的独立消融。
本地 LoopFill N8/N16 的公共执行别名已通过 CPU 物理与 emission 检查，GPU 对照未执行；
[执行覆盖表](execution_coverage.md)明确各基线的已验证范围和剩余工作。
随后完成[候选容量×复制来源的 B64/B1 消融](experiments/20261204-lowload-copy/report.html)，累计 546 个开发测速臂，全部匹配 AR。
B1 的 N16/Q4 将实际 core 从 1080 降到 536，吞吐约提高 95.2%；B64 的同一配置却约减半。
LoopFill N8/N16 的公共执行 GPU 对照也已完成。下一步验证在线负载门控，并扩展 B1 输入覆盖；
不能用两个静态配置的最好端点拼接为已完成的统一算法。
随后完成[在线负载四档对照](experiments/20261204-load-control/report.html)40臂、
[B1跨四条开发输入确认](experiments/20261204-b1-diversity/report.html)32臂，
以及[两个Ouro模型的端点验证](experiments/20261204-ouro-load/report.html)44臂，累计662个开发测速臂。
全部匹配共享AR。B64重复输入的活跃数最低为4，没有触发A≤2复制开关，不能称为尾部复制收益已验证。
B1跨输入聚合在每个输入内匹配arena，跨输入容量变化已单独披露；它不等于正式统一arena验收。
随后完成[静态N16/Q4的B2/B4容量控制](experiments/20261204-wide-low-batch/report.html)16臂，累计678个开发测速臂，均匹配共享AR。
扩容仍比LoopFill慢约5%–6%；下一轮固定N16/Q4与coda共享，隔离较早读出和Top-2分支的影响。
随后完成[深度×分支控制](experiments/20261204-lowdepth/report.html)24臂，累计702个开发测速臂，全部匹配共享AR。
B2/B4增加分支减少串行core，B1则没有收益；[在线活跃数分档](active_load_bands.md)据此保持读出深度、动态切换候选预算与分支。
[原mixed64输入规划](experiments/20261204-mixed64-plan/README.md)已验证84档/768批及九对手执行配置，
但PackLoop既有成本绑定和正式cell运行器仍未完成；该计划不等于正式验收已启动。
[Ouro B64的两份顺序Nsight轨迹](experiments/20261204-ouro-profile/report.html)发现置信度读出成本和额外计算行，
原始trace已服务器直传并回读校验；诊断不计测速臂或加速结果。新的活跃数分档实现及相关检查49项通过。
[执行层边界与后续算法假设](quiet_execution_plan.md)区分已实现路径和未实现算法方向。

新集群只保留一张卡，由真实常驻模型服务执行任务并接收下一份计划。
按最新授权，其他卡空闲时可以临时使用第二张，总数不超过两张，临时任务结束后释放。
首轮 [Huginn Nsight 诊断](experiments/20261204-huginn-profile/README.md)已完成并备份，
据此分别测试真实词表行选择与[匹配流水线宽度的全局行预算](row_budget_control.md)。
旧集群约 00:30 开始拒绝连接，到期后未取回的 winner 任务不计为已完成结果。
到期前的主证据、三模型和运行环境已备份；[到期后增量备份](migration_20261203/post-midnight-backup.json)
另保存新集群已完成收据与运行代码，约 759 KiB，服务器整包回读 SHA-256 已核对。

CPU 验证覆盖因果依赖、暂停恢复、不同长度和 EOS、连续到达、根节点推进、公平预算和 cell 守恒。
GPU 开发探针 `scripts.probe_forest` 先测 Ouro-1.4B B1/B64，所有臂使用同一个执行器。
每个探针只执行一批开发输入，逐臂保留计时、输出证据、模型及代码摘要、GPU UUID。
CUDA OOM 和 KV 拒绝保留原始异常，不降 batch 或用 0× 填补。

## 最初迭代路线（保留记录）

以下为最初路线；当前优先级以用户后续指定的置信度跨请求剪枝为准，布局和 profiler 暂居其后。

1. 测全局与独立执行预算，确认节省的 cell 能否换来真实时间收益，检查调度 CPU 开销。
2. 同候选来源下接入合法链段打包。现有 Native PackLoop 只支持因果链，不能把共享祖先的两条分支
   直接塞进普通 causal EXTEND。先处理可证明独立的链段，再决定是否需要树形 attention。
3. 记录同前缀 readout、部分进度、废弃 cell 与物理行轨迹。用支持合法重放的轨迹估计机会。
   不把离线未来信息或不可验证反事实当在线算法。Oracle 门槛按原文约 15–20% 机会筛选。
4. 实现全局驻留和 Row-aware 边际选择，与调优的独立预算、原 PackLoop 及统一候选后的强布局分别对照。
5. 锁定配置后按完整 mixed64 跑三模型、两草稿标签、两面板七档，更新结果图和逐档胜负/差距。
6. 静态批成立后验证动态到达、负载升降及尾延迟。动态 serving 是原文研究范围，尚未完成。

每次实验在独立目录保留配置、来源指纹、输入、原始逐臂收据和失败信息，再上传精简结果。
没有 GPU 实测与完整强基线对照之前，不报告已达到 SOTA。

随后完成[在线活跃数分档](experiments/20261204-active-bands/report.html)36个开发测速臂与9个短验证臂，累计738个开发测速臂。
全部匹配共享AR，无OOM；B2/B4较旧规则改善但仍落后LoopFill，B64尾部复制未获得净收益。
[PackLoop既有成本依赖核对](experiments/20261204-cost-dependencies/README.md)确认Ouro-1.4B全部28档依赖齐全，另外两模型共9份成本表尚未定位；不启动新校准。

[固定64组首轮完整候选对照](experiments/20261204-frozen64-ouro14-start/README.md)已在GPU6启动Ouro-1.4B / d1 / historical。
跨七档合计64组，每组共享AR、九基线和固定候选；GPU7为唯一常驻卡，临时卡结束后释放。
首次旧计划默认字段不匹配在GPU前被拒，已保留记录；新计划只补默认字段，不改变输入或候选。
代码a6a17a6的干净快照25项检查中23通过、2项GPU检查跳过；新集群CPU21项通过。
正式结果尚未汇总，不宣称全档SOTA。

[首个正式终态档位B64](experiments/20261204-frozen64-ouro14-d1-historical/report.html)完成9组、十个方法均匹配AR。
Forest 1017.129 token/s（AR的2.007倍），落后LoopCache M1的1103.733约7.85%；
core少1.48%但实际计算行多4.34%，仍未达成高batch SOTA。B32及后续档位继续执行。
完整B64证据已直传共享存储并回读；[读出算子资格检查](readout_qualification.md)排在整轮之后，不更改当前正式执行。

B32随后完成，Ouro-1.4B/d1/historical已有18/64个正式终态组、2/7档。
B32 Forest为692.265 token/s（AR的2.466倍），落后PackLoop约6.78%；全部输出匹配共享AR，无OOM。
正式图表已扩展B32/B64，其他档位缺项保留，未填零或混用开发成绩。

B16完成后，Ouro-1.4B/d1/historical累计27/64组、3/7档，全部匹配共享AR，无OOM。
B16 Forest为398.426 token/s（2.721倍AR），落后PackLoop约12.39%。
[正阈值剪枝的连续执行支持](positive_confidence_quiet.md)已实现：干净快照与远端CPU各34项通过，
不改变给定阈值算法的物理计算；新候选GPU消融排在当前正式队列及算子资格检查之后。

B8完成，Ouro-1.4B/d1/historical累计36/64组、4/7档，全部输出一致、无OOM。
B8 Forest为215.774 token/s（2.846倍AR），落后PackLoop约14.97%；正式图表已包含B8/16/32/64。
读出算子新增54个人工CPU用例，7项验证器测试通过；独立公式与旧softmax的数值差异单列，不冒充GPU或算法结论。

[稳定并发负载分析](steady_load_budget.md)逐组核验B8/16/32/64：请求数从不下降，尾部复制未触发，
对应组的core次数、首请求实际工作及输出hash均相同。因此这四档沿用了同一窄策略，
不能把当前尾部门控视作已覆盖所有负载变化；下一项预算规则需响应稳定A下的实际行规模。

B4完成，Ouro-1.4B/d1/historical累计45/64组、5/7档，所有输出一致、无OOM。
B4 Forest为113.379 token/s（3.011倍AR），落后PackLoop约17.71%。
稳定负载整体行预算steady_rows已实现为开发别名，通过23项相关CPU检查；尚无该版本GPU速度。

B2完成，Ouro-1.4B/d1/historical累计54/64组、6/7档，全部输出一致、无OOM；只剩B1十组。
B2 Forest为69.118 token/s（3.639倍AR），距本档最强LoopFill约4.69%。
steady_rows开发队列已在自包含快照上通过A800 CPU36项检查，等待前序正阈值消融后在GPU6执行。

Ouro-1.4B/d1/historical首轮已完成64/64组、7/7档，合计704次计时臂，所有方法输出匹配共享AR、无OOM。
B1 Forest为36.103 token/s（3.711倍AR），距LoopFill约3.63%；当前七档均未达最强，整体SOTA目标仍未完成。
整轮证据包3,852,044字节已服务器直传并回读。读出算子首次基线因参考输出ABI错误停止，
失败收据和约8KB备份保留；参考函数已修正写入输出缓冲，尚未取得新的GPU/NCU通过证据。

[正阈值剪枝GPU消融](experiments/20261204-positive-confidence/report.html)完成24个测速臂与8个短验证臂，
累计762个开发测速臂。全部匹配AR，无OOM；B1行数约减少23%但吞吐基本不变，
B4/B64全局core增加且吞吐略降，当前不采用该阈值为性能默认值。steady_rows任务已接手GPU6。

[steady_rows独立开发实验](experiments/20261204-steady-row-budget/report.html)完成30个测速臂与10个短验证臂，
累计792个开发测速臂，全部匹配AR、无OOM。B8全局/等分分别提高约3.6%/6.3%，
但B64退化、B1未改善；未达到全部档位目标，不设为默认。GPU6有限任务结束后已释放。

[暂停与读出门控分离实验](experiments/20261204-shadow-head/report.html)完成六臂短验证和六臂B64测速，
全部匹配AR、无OOM；约36%的draft读出被跳过，仅读出门控891.54仍低于LoopCache922.52。
六臂预热后统一空闲逻辑槽位，原全局慢点仍未定位；不把该差距全部归算法。
下一项复用原冻结B64九组进行全部九baseline对照，候选为既有.8门控，不调整阈值。

[置信度门控的原冻结B64九组确认](experiments/20261204-gated-frozen64-ouro14-d1-historical/report.html)完成99臂，
全部匹配共享AR、无OOM。候选1094.23 token/s，LoopCache1192.02，落后8.2%；
省略约42%的draft读出仍未补齐差距，不扩成该候选的全矩阵重测。
三模型入口与Huginn B64 ragged依赖已接入；24项新端CPU检查通过，
固定R8/R16/R24候选的Huginn d8/B64九组全九对手确认已启动，尚无终态速度。

[非零弱路径的有界竞争暂停](competition_pause.md)已实现并通过34项CPU检查，尚无GPU速度。
它按相对同父最佳边的累计路径差暂缓计算，保留原全局预算和可恢复hidden/KV；.125固定，不做阈值校准。
当前Huginn正式对照继续使用05a08f1，不受这些未部署改动影响。

[Huginn历史B32的既有成本复用](experiments/20261204-b32-cost-reuse/README.md)已通过原冻结d4/d8各3456次几何lookup检查。
两份原B32成本仍缺失；新增显式借用同组B64活跃数成本面，并标注近似输入，不重新校准。
与05a08f1原生产者的逐物理lane回放确认：新增暂停字段关闭时，原候选工作和提交保持一致。

[Huginn原冻结前四组快照](experiments/20261204-huginn-frozen64-progress/report.html)已审计并直传备份，44臂全部匹配AR；
候选533.50 vs最强已完成对手WaveFront514.29，暂领先3.74%，不是完整九组或跨草稿SOTA。
[其余55次固定执行](experiments/20261204-huginn-frozen64-remaining/README.md)已通过新端30项检查并等待当前B64终态，合并仍是原64批。
[竞争暂停GPU对照](experiments/20261204-competition-pause/report.html)全部正确但未提速：827.64 vs零分暂停899.16。
行数减少4.45%、core多1和规划多0.051s不能解释全部差距，后续需做执行成本诊断；此策略未推广。
GPU7旧空闲服务退役后由真实新模型进程3158767承接，GPU6正式队列保持原样，最多两张卡。

[Huginn d8/B64完整九组](experiments/20261204-huginn-frozen64-d8-historical/report.html)已完成99臂，全部匹配共享AR、无OOM。
候选492.79 token/s（1.735×AR），本轮最强WaveFront484.09，领先1.80%；其他草稿与档位仍待覆盖。
其余55次已自动进入B32，成本借用范围和缺项SHA写入实际绑定。
[Ouro仅零分暂停的正式B64九组验证](experiments/20261204-zero-frozen64-start/README.md)已在GPU7启动，
不推广未胜出的非零margin；全程仍最多两张卡，旧服务在确认无待执行工作且结果已备份后交接。

## 12月4日16时后：Huginn完整面板与下一步

[Huginn d8历史原固定64次](experiments/20261204-huginn-frozen64-d8-historical/report.html)已全部完成，704计时臂全部匹配共享SGLang AR，无OOM、中断或重测，完整队列及备份GET回读核验通过。
Forest在B1/2/16/32/64分别相对本轮最强同d8对手高15.98%/3.20%/0.19%/4.82%/1.80%；B4/B8仍落后26.47%/21.69%。B16差距很小，不宣称稳定领先；整体SOTA目标仍未完成。

[B4第一组的后缀单因素实验](experiments/20261204-huginn-suffix-factor/report.html)六臂全部正确：N16/Q4为87.304 token/s，N16/Q0为52.271，同卡LoopFill74.996。实际后缀计算19072个深度cell，其中9600提交；它是已观察输入的机制证据，不是整档成绩。
由此预声明[统一活跃负载策略](huginn_single_band.md)：≤8请求N16/Q4，>8请求N3/Q0，仍由同一个ForestController沿实时负载切换。12项干净快照检查及新端CPU检查通过；原B4九组、全九对手的新候选对照已在GPU7启动，源码b597284。原候选64次成绩保持独立，不能把两候选择优拼成完整成绩。

[保护投入前缀的跨请求窄链预算](experiments/20261204-protected-narrow-budget/report.html)27个开发计时臂全部正确，但B64的883.913 token/s仍低于LC914.802。保护减少暂停和core，额外扩张8392个cell的代价明确记录；此方向尚未推广到正式面板。

[跨请求置信度准入](experiments/20261204-confidence-admission/report.html)已完成21个开发计时臂，全部匹配共享AR、无OOM。54项干净快照与A800 CPU检查通过。B64全局真实借用37个pass，但888.812 token/s仍低于LC938.278；等分911.997。只对新候选准入、不暂停已有路径仍未带来净收益，core269高于M1的268，当前不扩大正式64次测试。精简175724byte证据包已服务器直传并GET回读，负结果和图表完整保留。

[Huginn统一负载策略的完整B4](experiments/20261204-huginn-single-band/report.html)九组99计时臂全部正确、无OOM。80.014 token/s，相对同轮最强CopyLoop69.424高15.25%；core6496 vs7576，实际行335680 vs263168。保持同一b597284候选在GPU7衔接其余55次（B8/B2/B1/B16/B32/B64），不重复B4，不拼接不同候选的成绩。目前新候选只有9/64次、1/7档，整体目标仍未完成。

[异质输入高batch确认](experiments/20261204-huginn-independent-high/README.md)已在GPU6启动：Huginn d8/independent原B32九组、B64六组，共15次、165计时臂，同一实时负载候选。原B32成本27621bytes已按原引用SHA精确补入另一个证据包，原包不动、没有新校准；17项干净快照与新端CPU检查通过，Forest/AR与b597284逐Lane等价。启动前4次路径/恢复上下文错误独立保留，均未触发GPU计时。GPU7历史面板仍运行原队列，整体SOTA目标未完成。

最新[B8完整九组](experiments/20261204-huginn-single-band/report.html)全部正确，Forest124.816 vsCopyLoop130.738，仍落后4.53%。新候选累计18/64次；B8与B4 core同为6496，实际行恰翻倍，下一步按[宽度过渡](huginn_width_transition.md)隔离N=8/12/16。剩余driver在B8计时完成后因漏导入unseal退出，原worker返回0及成功收据、错误、服务器备份分别保存。当前配置不继续扩大剩余46次，已完成点不重跑；GPU6异质输入B32/B64队列继续，全档SOTA目标仍未完成。

[B8宽度单因素](experiments/20261204-huginn-width-factor/report.html)六臂全部正确：N8/N12/N16为151.393/168.398/145.775 token/s，同卡CopyLoop130.860。N12较N16少12.35%计算行、多4.60%core，吞吐高15.52%；它仍只是原slot0观察输入机制。基于此预声明[≤4 N16、5..8 N12、>8 N3的单一策略](huginn_width_transition.md)，24项干净快照与新端CPU检查通过；[完整B8九组全对手确认](experiments/20261204-huginn-middle12-b8/README.md)已在GPU7启动，源码188c396。GPU6的独立高batch确认仍为前一候选，不混记新算法覆盖。整体SOTA目标未完成。


已接入有包含证明的独立B32成本面复用：保留请求自己的原width工件，只借用完整B64注意力成本面，记录原缺失SHA与新来源，不生成成本值。40项CPU检查及真实缺项绑定通过，既有历史面板和独立B64报告回归通过。由此准备[Huginn d4独立原64次](experiments/20261204-huginn-middle12-d4-independent64/README.md)在原GPU7历史队列结束后接续，不修改当前运行快照或占第三张卡。

新middle12候选独立面板B32原九组现已完整验收，99臂全部正确、无OOM或重跑；287.802 token/s比同轮WaveFront260.249高10.59%。连同B64共15/64次、165臂，剩余49次继续原队列；原B32注意力成本按原SHA恢复，仍披露跨卡近似，不与旧候选合并。[两档独立图表](experiments/20261204-huginn-middle12-independent64/report.html)。

为判断Ouro的下一个统一候选，新增[中间档完整对照计划](experiments/20261204-ouro-middle-controls/README.md)：原Ouro-1.4B/d1历史slot0，B32/B16/B8/B4，每档共同AR、原九基线、unit窄链、线性split与N16/Q4宽树，共52臂。PackLoop保留真实EOQ和原成本输入；这是开发机制筛选，不替代正式64次，也不把各档最快方法拼成算法。计划在GPU6现有Huginn独立面板自然结束后接续，等待不占额外GPU。

22:14实测接续驱动均存活：d4独立面板PID3354445等待原GPU7历史队列，Ouro中间档PID3355985等待原GPU6独立队列，两者均没有GPU上下文。新卡实际推理仍仅GPU6/7各一条；已归档实时命令、GPU进程清单、远端40/31项CPU检查、冻结输入绑定与服务器GET回读SHA。接续源分别a8bccbf/ace6aa7，启动状态不计作速度或SOTA证据。

Huginn d4历史面板原B64九组现已验收，99臂全部匹配共同AR、无OOM或重跑。Forest492.027 token/s，d4九对手中WaveFront277.572最高，AR为284.546；相对包含AR的最强参考为1.729×。此处Forest自身仍R8/R16/R24，不把对d4对手的77.26%解释成跨草稿SOTA优势。当前9/64次，余55次继续原队列。[原始收据、成本近似及图表](experiments/20261204-huginn-middle12-d4-historical64/report.html)。

Ouro-2.6B六份旧成本缺项已完成[显式batch轴估计的CPU资格](experiments/20261204-ouro26-cost-estimates/README.md)：同模型、同FP16、同草稿原表，保持请求自己的width与上下文边界；19,968次CPU查询通过。只对未测batch范围复用源边界成本比值，原字节、原GPU身份和六个缺失SHA全部保留。默认严格路径不变，无新校准或Ouro-2.6B测速，现有两卡队列不变；这不证明PackLoop同卡最优或全模型SOTA。

新middle12独立面板B16原九组已验收，99臂全部正确、无OOM或重跑；178.507 token/s比同轮双草稿LoopSpec170.656高4.60%。独立面板累计24/64次、264臂，B16/B32/B64观察领先4.60%/10.59%/5.51%，余40次继续原队列；[三档原始曲线](experiments/20261204-huginn-middle12-independent64/report.html)。这尚非低batch、d4独立或全模型完成。

Ouro-2.6B显式成本近似入口已在新集群b226586快照完成44项CPU检查和六档正式select_cell绑定验证，19,968次查询通过；输入、width及四个源文件blob与已推送提交核对一致。无GPU测量或新测速，有限进程22:40自然结束，5269bytes精简包已服务器直传GET校验。[实际入口审计与近似边界](experiments/20261204-ouro26-cost-estimates/runtime-audit.json)。

新middle12候选独立B8原十组已验收，110臂全部正确、无OOM或重跑；114.011 token/s比同轮CopyLoop99.174高14.96%。独立面板累计34/64次、374臂，已完成B8/B16/B32/B64，余30次继续B4；d4历史B32九组也验收，375.241 token/s、相对AR2.648×，累计18/64次、198臂，其余46次继续B16。两面板图表分别更新，原成本复用和跨草稿范围均披露。

新增[已提交target反馈驱动的跨请求排序原型](experiments/20261204-target-feedback-cpu/README.md)，保持原提案与读出，只用本次推理中已验证根的真实命中修正候选排名。重复前缀去重，冲突证据撤销并隔离，错误前缀的投机target不训练；包含实际输出位置和前缀摘要的有界见证。30种CPU合成配置全部精确，纯记账与原控制逐Lane一致，但共享反馈在六种场景均未减少core；当前不新增GPU队列、不推广正式64次。小型真实张量模型另验完整target与KV释放；这不是A800测速。[CPU工作量图表与负结果](experiments/20261204-target-feedback-cpu/report.html)。

新middle12独立B4原十组也已验收，110臂全部正确、无OOM或重跑；63.816 token/s比同轮CopyLoop53.297高19.74%。累计44/64次、484臂，五档B4/B8/B16/B32/B64均观察领先，余20次按原B2/B1队列继续。[五档同候选独立曲线](experiments/20261204-huginn-middle12-independent64/report.html)。新反馈原型另在A800主机完成16项针对性CPU检查、30种重放逐项匹配本地，30040bytes包已直传GET校验，无GPU测速；它仍未推广。

Huginn d4历史B16原九组也验收，204.943 token/s比同轮d4双草稿LoopSpec156.428高31.01%，相对AR2.915×；99臂全部正确，无OOM或重跑。该面板累计27/64次、297臂，余37次继续，d4与d8结果不混合。后续[低成本置信读出和在线深度/宽度候选](next_depth_breadth_candidate.md)已归档为待验证计划，没有改动现有队列或声称新速度。
