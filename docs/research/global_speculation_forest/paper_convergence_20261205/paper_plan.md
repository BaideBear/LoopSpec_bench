# 面向论文的收敛方案

**2026-12-05最新范围修订：**用户指定Huginn为主模型、Raven为后续扩展，目标会议HPDC。
后续以[HPDC/Huginn计划](hpdc_huginn_plan.md)为准，覆盖本文旧的Ouro和全模型目标要求。
执行预算cap3的九臂筛选已全正确完成但性能回退，不进入正式64；
纯全局分配与剩余工作加权仍没有独立净收益证据。
保护路径的后续四臂也已全正确完成，串行损失降到约2%，
但local/global仍为同轮full的0.9930/0.9853，不扩大正式64。

## 1. 一句话问题与拟议贡献

**在多个请求共享同一个循环模型时，怎样把有限 GPU 工作分配给最可能形成近期有序提交的投机路径，
同时避免为了更高接受率付出更多串行推进、读出与 KV 成本？**

工作标题为 *Commitment-Aware Speculative Work Scheduling for Recurrent Serving*。
Forest 保留为状态容器。论文要验证的是跨请求工作选择的必要性，以及该决策与物理执行的耦合；
不以“所有 draft 都能画成树”“全局 TopN”“置信度越高越优先”作为主要贡献。

假设贡献只有三项，且目前都还需要实验：

1. **问题刻画**：相同总候选预算在请求间并不等价；不同上下文、进度与候选质量造成提交价值和物理边际成本不同。
2. **调度机制**：以合法依赖闭包为分配单元，联合考虑剩余工作、祖先生存、布局增量成本与请求进度。
3. **系统证据**：在统一 SGLang 执行路径和公共优化下，超过强独立预算/admission控制，并在真实在线 goodput 或尾延迟上受益。

第三点不成立就不能写成已验证的 serving 算法。通用 value/cost 贪心本身不够新；
相关工作核查见 [primary_work_audit.md](primary_work_audit.md)。
第一轮通用文献核查还发现SmartSpec已有基于负载、接受率、KV和时间模型的联合决策。
因此更具体的候选贡献是**可暂停/恢复的部分循环状态如何跨请求联合推进**；
必须证明知道各节点已完成stage、依赖闭包和物理布局，比stage-blind预算控制多解决了问题。

## 2. 从当前结果能得出什么

**2026-12-05实现核查修正：**`share_readout_cache`将浅层coda路由到完整深度的前缀缓存，
会改变draft上下文；它不是单纯等价的执行优化。归因实验将其列为语义因子，
与quiet/metadata主机优化分开，忠实baseline不被静默替换为shared-coda变体。

Huginn 是值得继续检验的正面起点。当前固定候选四面板完成2,816臂，
相对同草稿标签九个参考在各 batch 档位观察到领先。
但它包含 Shared-Coda上下文变化、Quiet Metadata执行优化、活跃数规则和分支/后缀策略，
全局置信度分配的独立贡献尚未成立。d8 historical B16 的领先只有约0.45%，
不能以一次计时宣布稳健胜出；跨草稿最强配置、MFH 尚未进入同一充分比较。

![已保存的四面板观察值，非新实验](../agent_review_huginn_relative.png)

Ouro 的多轮负结果说明少行、更多中间信号或更高局部覆盖不自动转为更快提交。
已在运行的 native gate 最后一组有限检查现已完成：

| B | SGLang AR token/s | PackLoop | unit-fast | gate=0 | gate=.1 | gate=.5 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 9.962 | 39.756 | 31.192 | 29.675 | 22.205 | 12.241 |
| 16 | 155.029 | 537.155 | 472.716 | 438.025 | 333.541 | 183.234 |
| 64 | 578.471 | 1575.805 | 1463.930 | 1375.520 | 1042.393 | 675.859 |

三个 historical slot0、每档15臂，45臂输出全部匹配共同AR，没有失败。
这是开发筛选，**不是45次独立样本，也不是正式64面板**。
阈值0与unit-fast的计算/生成行为一致但有判断路径开销；.1/.5虽少做部分工作，
core次数却从146增至201/383。结论是这三个预声明gate配置未通过净收益门槛，
不推广为“原生gate永远无效”。

![原生gate开发筛选](../experiments/20261205-ouro-native-gate-controls/performance.png)

此轮停止新的 Ouro 机制搜索，不删除负结果。先聚焦 Huginn + 待资格检查的 Raven-Llama；
Ouro 进入架构/执行边界讨论。若 Raven 失败，不靠增加无约束的调参掩盖泛化缺口。

### 2.1 后续首轮Huginn归因：54臂完成

[完整归因结果](../experiments/20261205-huginn-attribution-controls/findings.md)已完成B1/B8/B64两面板六组，
54臂全部匹配共同AR，无OOM/容量失败、中断或重测，整包GET哈希通过。
24对plain/metadata的工作计数相同，metadata净吞吐观察改善5.07%–42.52%。
shared-coda有draft上下文变化，不是等价kernel优化，其效果也非普遍正向。

固定shared/metadata时，historical三档和independent B1的global/local计数相同；
independent B8仅+0.21%、B64为−2.02%。**当前纯全局path-score分配没有通过独立净收益门槛**，
不扩大该配置的正式64，不再用它解释此前整体候选的领先。
单遍、固定臂顺序和actual-slot arena限制完整列在结果中，不能将这些点与旧正式均值拼接。

后续新的部分循环状态/成本调度，先需要真实工作机会或反事实证据；
逐请求分配保留为强控制。原全模型/全batch性能goal仍未完成。

![Huginn三因子的匹配对照，单遍开发结果](../experiments/20261205-huginn-attribution-controls/factor-effects.png)

### 2.2 部分状态机会轨迹：两组四条完成

[独立B8/B64的四条轨迹](../experiments/20261205-huginn-state-opportunity/findings.md)已完成。
逐请求输出、计算量、core次数和读出量均匹配已封存的同语义控制，
同时匹配已保存共同SGLang AR的输出digest；没有新增速度结论。

B64的root进度差异出现在约95%的执行步，一步假想选择也确实会因进度信息变化。
但需要多行祖先闭包的动作在B64仅约0.17%–0.26%，B8则约42%：
依赖闭包本身不足以解释高batch收益。简单path-score/剩余循环数在四条轨迹上
均未改善事后提交行指标；该hindsight观察也不是改变调度后的因果结果。

实际轨迹没有“保留但未执行”的部分状态。这使下一条可证伪实验更明确：
保留同一驻留森林，将执行行预算单独设为每请求3行，比较local/global/remaining，
真实暂停与恢复，保留已资格验证的metadata窗口。
[首轮计时预声明](../experiments/20261205-huginn-stage-budget/README.md)限定原独立B64 slot0、
共同AR与两种上下文的匹配控制；未通过同上下文full与local门槛就不扩大正式64。
它仍是启发式控制，不能冒充完整提交价值或边际时间模型已实现。

## 3. 最小算法：先固定候选来源，再研究工作选择

### 3.1 状态与可执行单元

每个请求保留自己的候选树和随机状态。节点身份至少包含 request、完整 ancestry/prefix、
绝对position、completed loop、attention role、KV owner/generation与有效读界。
相同token值不允许跨请求复用hidden/KV。全局共享的是资源决策和可共享的候选统计。

第一版只用既有浅层读出与候选生成器，不同时引入新的 suffix 源、TopK、任意读出深度或 learned gate。
候选深度/宽度固定，Advance、Readout、Suspend/Resume、Commit 都显式记账：

- Advance 推进到下一个固定阶段；Readout 是单独可计时的必要代价。
- 暂停不等于释放，驻留KV仍占资源；恢复只允许原上下文与owner仍有效的状态。
- 完整target按顺序决定提交。Commit不是由scheduler猜测token。
- Suspend的驻留上限、年龄和淘汰规则统一；淘汰后若重算必须计入工作。

一个可选工作包不是孤立node，而是**在当前执行轮可合法一起推进的最小依赖闭包**。
缺少的祖先或必须的读出也进入包。两个包重叠时按集合并集计工作和收益，
不能重复给祖先或同一可提交token记分。后续阶段不允许越过真实未完成依赖提前运行。

### 3.2 目标与可实现近似

给定本轮已经选中的工作集合S、尚可加入的合法工作包b：

`ΔV_H(b | S) = E[H窗口内新增有序提交token | S∪b] − E[同窗口内新增有序提交token | S]`

`ΔC(b | S) = T_pack(S∪b, context, layout, readouts) − T_pack(S, context, layout, readouts)`

选择正增益、可装入剩余资源且不违反进度约束的包。H固定为预声明的一段流水线窗口；
最初采用一个固定流水线周期，不能事后按最快结果选择H。
这个窗口避免“当前一步不能立刻提交，所以所有投机动作价值都是0”的短视问题。
不能把浅层概率直接当 `ΔV_H`，也不能把已经做过的loops加进未来奖励。

精确求期望不现实。第一版的**显式近似**是：

1. 从已有path score得到未经校准的祖先生存代理，结合已观测ordered FINAL receipts，
   按深度/候选来源维护小型在线统计；不读取未来target结果，不对当轮未结算路径做标注。
2. 把在H内能够到达完整target边界的合法prefix作为价值对象，
   对重叠prefix只算一次；不能在窗口内完成的路径先按保守值处理。
3. 对比“仅path score”“仅进度”“二者组合”，验证这种保守代理是否真的改善端到端结果。
   若代理误差太大，承认它是heuristic，不虚构精确收益保证。
4. 成本复用现有可绑定工件和正常执行中的在线观测；
   缺失shape/context不外推成已测真值。使用统一保守fallback并计数，
   成本近似或不可分辨时退回等额/固定预算选择。

成本不是每个node独立耗时的和。一次同形状batch有共享权重、context读取、padding与graph桶，
加入一个包可能几乎不增加kernel时间，也可能触发新桶/额外同步。
`ΔC`接近0或受噪声影响为负时，不给“无穷大优先级”，按已声明最小可分辨成本与容量约束处理。
所有公共观测/记账开销在共同控制中一致，调度器额外开销进入实测wall time。

此阶段不另建校准工作负载，不训练预测模型。若现有成本不足以区分决策，
那是本轮算法可行性的实测限制，不默默增加用户已取消的校准阶段。

### 3.3 进度、资源与公平性

先构建共同的必需服务集合：每个已接纳请求在有合法依赖时获得root/commit关键路径进展。
这不要求每次kernel都强行推进每个root，允许所有方法共用的stage packing，
但必须有明确的最长等待轮数。额外投机工作竞争剩余预算。

资源上限至少包含每轮token-loop工作、布局兼容性、额外驻留KV和读出行。
预算上限一致不表示各方法的实际工作量必然一致；应同时报告实际少用/多用多少。
短期公平用“距上次root进展的等待”而非置信度补偿；
持续低分请求不能被饿死。报告等待分位数与最大停顿，
吞吐提升若来自牺牲某类请求则不能算无条件改进。

## 4. 如何从现有代码改，避免另造一套执行器

| 层 | 当前资产 | 第一阶段增量 | 验收 |
| --- | --- | --- | --- |
| 请求/节点/状态 | `bench/recurrent/runtime.py`、state/KV bank | 工作包和identity见证；保留现有Lane/Retention | 暂停/恢复/淘汰无错误KV复用 |
| 候选 | `ForestTree(LoopFill)` | 固定生成器与上限，独立于新分配器 | 不同分配控制的候选输入相同 |
| 分配 | `ForestController.prepare/select` 路径 | 依赖闭包、在线统计、边际包成本、进度约束 | 能还原独立/等额/path-score控制；不偷读未来 |
| 物理执行 | LoopSpec兼容SGLang ModelRunner、已有Ouro/Huginn适配 | 增加可复用的cost observation与pack描述 | 公共kernel/graph/layout按能力对齐 |
| Raven | 本项目尚无通过资格检查的适配 | 先验证prelude/core/coda、32次depth与逐role KV | 最小全深度AR和stage执行通过；再接Forest |
| 在线接纳 | Runtime有continuous/chunked能力，但arrival_tick是调度tick | 单实例wall-clock入口/队列/时间戳，逐请求到达与完成 | 实际arrival trace和TTFT/TPOT可复核 |

现有`ForestController`的`probability/remaining`仍是启发式，
不是上述完整提交价值调度器。已有实现先保留；研究模块使用独立配置与版本，
通过同一executor A/B，不覆盖历史baseline。

`Runtime`明确拒绝quiet_window>1与continuous/chunked admission同时开启。
因此不能把当前固定batch的quiet优势直接移植进在线结论。
在线对照对所有方法共同关闭不兼容路径，或先完成同等语义的公共优化移植并重新验证。
KV布局、CUDA Graph、前缀复用等是否启用都以实测路径/日志为证，不能只写“基于SGLang”。

## 5. 最小实验矩阵与先后门槛

### P0a：Huginn正面结果的归因

先固定当前候选生成规则、读出R8/R16/R24与输入，交叉：
coda上下文separate/shared × 主机执行plain/quiet-metadata × 分配global/independent，
共8个臂/组。活跃数分档N与suffix策略在这一步固定，随后单独比较。
同coda上下文/分配下，plain与metadata要求逐物理工作一致；
不同coda上下文允许draft与工作变化，但完整target仍须正确。
某格能力不支持则显式缺失，不能静默将忠实baseline改为新的draft上下文。

开发只用B1/B8/B64每档一个预声明组，两种同质/异质输入，共6组48臂，加每组共同AR共54臂。
这些是定位用的开发执行，不声称替代正式64，也不隐含重复5次。
保留root进展、work、coda/head行、planning/packing/sync开销。
若开销计数本身影响性能，公共计数与详细trace分别标记，正式测速不开昂贵trace。

**门槛**：在相同上下文语义和公共执行优化下全局分配仍有独立价值，才进入调度新算法；
若收益仅由主机优化解释，转为运行时论文候选；
若收益由coda上下文解释，按draft-context变体单独研究，而非归因于跨请求分配。

### P0b/P1：Raven-Llama最小资格检查

优先模型ID为 `smcleish/Recurrent-Llama-3.2-train-recurrence-32`。
先核对实际config、权重revision/许可证、prelude/core/coda层数、GQA与stage KV规则；
第三方fixture只作线索。没有权重或兼容性证据前不宣称已支持。

先做极短前缀/短输出的stage–完整AR一致性和状态重用检查。
通过后仅在B1/B8/B64做共同SGLang AR、LoopSpec、WaveFront、PackLoop、MFH、当前Forest的小规模资格测试。
PackLoop在32循环模型上必须声明是完整可执行移植还是仅trace replay；没有真实执行就不填吞吐点。
MFH公开入口不支持共同GPU请求batch时，同步报告“原实现边界”，不把MPS客户端数冒充batch。
Raven参数由固定版本profile和资格检查决定，不按最终测速最优点拼接。

**门槛**：能执行且机制观察支持迁移，才扩大Raven；否则记录适配失败或架构反例。

### P2：真正检验跨请求分配

同一请求内生成器、节点上限、executor、精度、初始KV、总资源上限与输入trace，预声明：

| 控制 | 决策 | 回答的问题 |
| --- | --- | --- |
| A | 每请求独立固定上限，支持足够强的开发期N选择 | 全局是否胜过强per-request预算 |
| B | 全局池平均分配、回收未用配额 | 仅回收空闲配额是否足够 |
| C | 仅按活跃数变化的预算规则 | 当前load规则是否解释收益 |
| D | 全局path-score分配 | 请求间质量差异是否有用 |
| E | 依赖/进度/边际物理成本的工作包选择 | 完整机制相对简单规则的额外价值 |
| F | 在共同底座实现MFH式yield/cost admission | 是否只是已有admission换名字 |
| G | SmartSpec启发的load/acceptance/cost控制，调度决策不使用部分stage进度 | 是否只是通用SD动态预算在循环模型上的适配 |

满载、所有请求都有足够候选时A和B可能完全相同，应作为no-op一致性检查，
不能凭空把它们描述成两个独立增益。C的总预算变化须有A/B/D/E匹配同一预算日程的对照；
禁止用“全局多给预算”冒充更好的分配。
配置、per-request基线的N候选范围、预算日程在正式运行前冻结。
G仍保留执行所需的真实state与正确性保护，只对调度器屏蔽进度信息；
其提议/预算决策适配需单列，不能冒充已完成SmartSpec原实现复现。
额外做同资源预算曲线和同延迟目标曲线，不能强求所有策略实际执行量相同。

输入包含同质复制、独立真实请求、异质context/候选质量/剩余输出；后者不能按最终target
拒绝率挑选“容易赢”的请求。记录质量代理与实际最终复用的关系。
Oracle只可离线分析收益上限，不作为可部署基线。

**门槛**：D若不优于A/B/C，先停止“跨请求质量分配有效”的主张；
E若不优于D/F/G，不能把复杂cost/value机制或部分循环状态调度作为主要贡献。
看Huginn和Raven的同一套机制，不能为两模型写完全不同的事后规则。

### P3：真实在线serving

只有前两关通过才实现和运行，单模型实例共享状态与batch执行。
固定外生wall-clock arrival trace，记录实际入队、接纳、prefill、首token、每次提交、完成时间；
各方法服务速度不同不能改变后续请求的到达时间。支持Poisson与固定burst两类轨迹，
load档位用开发期共同AR测得的容量比例预声明，不能看结果后挪点。

goodput定义为单位wall time中完成且同时满足预声明TTFT/TPOT SLO的请求数；
同时给aggregate committed token/s、P50/P95/P99、排队、最大root停顿、
内存和容量失败。固定batch的64个执行组也能是64个预定义trace窗口，
每窗口可含多请求，不能把64误当64题；在线协议与既有固定batch面板分开。
稳态/排空时间、warmup与丢弃窗口规则提前写明，不把启动和排空任意挑掉。
64次约束不足以稳定估计P99时报告样本量与不可辨识性，不做虚假尾部精度承诺。

MFH比较分两栏：作者公开原入口/MPS协议作为外部系统参照，
共同运行时的忠实算法移植用于因果比较。二者不能互换标签。
LoopFill、PackLoop同样区分论文忠实行为与公共系统适配。

## 6. 测量、正确性与证据合同

- 正式每个model × draft × panel仍为**总计64次batch推理**，分布到B1/2/4/8/16/32/64。
  historical配额10/9/9/9/9/9/9；independent为10/10/10/10/9/9/6。
  每臂每组一次，128输出/request，warmup生成4token并排除计时。保留原frozen-plan SHA。
- 同组同GPU、输入/顺序、target、精度、EOS与arena、规范KV槽位；共同SGLang AR，不跑HF AR。
  新研究的未见面板另存新manifest，不能静默修改旧冻结计划。
- 公共优化按适用能力公平开放；算法特有的额外决策开销保留在其计时里。
  kernel带来的数值漂移可接受，但要在相同prefix下定位logit/argmax与算子路径，
  严格区分非法KV、提交顺序错误与数值差异。不能仅凭“有kernel差异”推定一切漂移合理。
- 同时记core token-loop rows、真实KV读取组、readout rows、串行core calls、保留/废弃/在途工作、
  计划/packing/sync开销、KV峰值。无硬件计数器时字节数称估算，不能称实测带宽。
- CUDA OOM、KV容量拒绝、预检、信号和缺失依赖分别记录；不补0×，不降batch替代失败。
- 单条方法曲线用一个冻结配置，不拼接不同draft/GPU/panel的最快点；
  “最强参考包络线”只用于比较，不是一个真实统一部署算法。
- 当前协议适合快速筛选与工程验收；未获新重复授权前不重复3–5次、不伪造CI。
  论文的“稳定提升”仍是待满足条件；单遍小幅差异只报告观察值。

## 7. Go / No-Go与停止条件

正式广泛测速前将机制有意义阈值预登记为：高负载B16/32/64相对共同底座最强对手的
中位吞吐改善至少5%，同质与B1明显退化需要解释；单遍越过5%也不自动叫统计显著。
在线要求goodput–tail Pareto改善，SLO数值在trace运行前冻结。

进入论文主张阶段至少需要：

1. 公共优化归因完成；全局机制有独立净收益。
2. 同预算超过充分调优per-request、load rule、global score、MFH式admission和stage-blind goodput控制。
3. Huginn与Raven-Llama两者成立，或主动缩小模型适用范围并重估论文价值。
4. 真实共享在线执行有收益，公平性与正确性不被牺牲。
5. 相关工作机制边界和通用serving文献检索完成，结果原件与偏差可复核。

任一核心门槛失败，停止添加margin、TopK、shadow等解释性补丁。
若只有Shared-Coda/Metadata带来稳定收益，改写为 **Recurrent Execution Runtime Optimization**
候选论文；若仅Huginn有效，明确模型范围；若整体没有强于已有方法的可复现收益，则不声称新算法。

## 8. 接下来做什么、暂不做什么

首先交付已核验的历史/文献/证据归档与本方案；本轮已完成这一步以及native gate收尾。
接下来的计算顺序为：Huginn公共优化归因 → Raven-Llama资格检查 →
固定候选的A–G机制筛选 → 通过者正式64 → 在线共享服务 → Raven-OLMo补充。
在等待卡或适配时可以并行做CPU正确性和源码核查，不需要空转占卡。

不承诺未经profile的完工时间，不把实现完成当实验完成，
也不把计划中的模型、在线负载、成本模型和采样支持写进“已完成”列表。
