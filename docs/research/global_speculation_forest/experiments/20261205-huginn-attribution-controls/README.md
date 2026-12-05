# Huginn归因：coda上下文 × 执行路径 × 分配范围

**终态：六组54臂已完成、全部匹配共同AR，无OOM或容量失败，独立审计与终态GET回读通过。**
[结论与数表](findings.md) · [HTML图表](report.html) · [审计](audit.json)。
当前纯global path-score分配没有通过独立净收益门槛，不扩大该配置正式64。

预声明六个已观察冻结slot0开发组：d8、B1/B8/B64、historical/independent。
每组共同SGLang AR一次，加2×2×2八个候选臂，共54臂，每臂一次，
每请求128输出，warmup生成4token排除计时。不是正式64、不是盲测、不声称SOTA。

固定`load_single16_middle12_copy8_quiet_metadata`的R8/R16/R24、N16/N12/N3活跃数规则、
Q4/活跃数门控、单分支和事件计数。仅交叉：

| 因子 | 两档 | 行为 |
| --- | --- | --- |
| coda上下文 | separate / shared | separate为各浅层独立coda KV；shared使用完整深度coda前缀，**会改变draft上下文** |
| 主机执行 | plain / metadata | quiet_window1普通路径 / quiet_window8+metadata复用；要求物理工作、候选和提交一致 |
| 分配 | global / independent | 当前合法候选在跨请求池中竞争 / 每请求上限；总预算日程相同 |

`shared_metadata_global`除实验alias外逐字段等于原候选。AR保留原始公共执行配置。
allocation没有实际竞争时允许退化为no-op，不将时间噪声解释成分配收益。
shared-coda与separate之间不能要求候选轨迹相同，也不能把差别当kernel精度误差。
所有slot0使用预声明固定臂顺序；单次小幅差距仍可能包含执行顺序和系统状态影响。

各组共用按实际slot0计算的arena，额外分配独立R24所需coda银行；
保留原panel的prompt-KV共享语义（historical共享、independent不共享）。
独立B64全部臂统一0.94显存预算，其余沿用原默认；这是明确开发配置，不能与旧正式曲线拼接。
本实验不测PackLoop、不新增校准，仅比较归因因子。原输入计划、规范KV槽位、源码、权重manifest、
实际readout和工作计数、退出状态及持久备份均绑定。

初始两项本地检查暴露了测试桥mapping只有64行与geometry保留R4 bank的测试假设错误，
已修正测试规模/断言；未修改生产执行器来满足测试。
CPU验证检查配置因子、原候选还原、coda存储路由、共同arena，以及各上下文/分配策略中
plain与metadata的逐物理调用/提交/工作一致；成功后才能启动GPU。

失败按CUDA OOM、KV admission、容量预检、信号、runtime/mismatch分别保存；不降batch、不重测已成功臂。
启动与结果状态以launch/terminal收据为准，不把本预声明当作完成证据。

GPU审计中的“work identical”仅指core/readout、每请求work和generation等已记录计数相同；
CPU物理桥另有逐调用检查。没有将计数相同当成完整GPU逐lane/state轨迹等价证明。
