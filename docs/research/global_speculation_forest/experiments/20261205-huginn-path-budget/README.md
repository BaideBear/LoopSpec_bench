# 保护提交路径的软执行预算：预声明

来源是已经完成的cap3负结果与原完整执行轨迹，未读取本实验未来target。
原轨迹的同状态一步诊断中，local3/global3暂停的行约59%–70%最终会提交；
保护当前最高score连续路径后，此比例约9%–10%。这些只是hindsight诊断，
不模拟改变调度后的未来，也不与实际cap3的epoch轨迹等同。

只运行原independent B64 slot0一组四臂：AR、shared_full、
shared_path_local3、shared_path_global3。每臂一次、128输出/request、warmup4。
共享同一物理GPU7、input token、请求顺序、arena、metadata和shared-coda语义。
使用上一实验相同的实际slot arena；不重新校准，也不重跑旧cap3计时臂。
这是开发筛选，不是正式64或盲测。

所有驻留、生成、readout和target行为保持一致，只有执行选择变化：

- 每个活跃请求的exact root始终推进。
- 沿当前可见最高path-score的子节点递归保留连续路径；同分用稳定key。
- 加入状态前检查真实循环进度与合法祖先闭包，不越过未完成祖先。
- protected路径超过3行/请求时，允许软上限超额；不能为满足行数砍断路径。
- local按请求独立花剩余预算；global按整个batch花剩余预算。
- 选择epoch保持到实际反馈、root/frontier变化或依赖阻塞；暂停保留真实hidden/KV。
- active<16时沿用完整执行，避免改动低batch行为。

配置通过已有`forest_stage_budget`执行入口；新priority=`protected`。
它没有校准的接受概率、近期提交价值或物理时间成本，不宣称已实现完整论文模型。
统计真实保护路径量、软预算超额、暂停、带进度恢复及调度开销，全部开销纳入计时。

门槛：正确且实际触发；胜过同轮shared_full才扩正式64；
global胜过同轮local，才能讨论跨请求分配贡献。否则不借用整个候选的历史领先解释新机制。
保存原始异常/OOM/KV容量信号，不降batch代替。结束退出并清理任务登记，
直接持久备份并GET核验；最多使用GPU7一张。
