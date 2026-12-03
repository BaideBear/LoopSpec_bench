# 按活跃请求数切换候选容量与分支

前置证据：[容量控制](experiments/20261204-wide-low-batch/report.html)以及
[深度×分支](experiments/20261204-lowdepth/report.html)。B2/B4深Top-2将实际core从1032减到936，
B1则core不变而额外计算增加。因此这轮保持R8/R16/R24，不引入动态草稿深度。

| 当前活跃请求 A | 每请求候选预算 | 分支 | suffix Q |
|---|---:|---|---:|
| A>4 | 3 | single | 0 |
| 2≤A≤4 | 16 | Top-2 | 4 |
| A=1 | 16 | single | 4 |

精确根另保留。总预算等于当前A乘以上表N；全局置信度分配与同总预算的逐请求等分各保留一版。
策略不读取输入ID、数据集标签、已知答案或未来完成时间。规则发生在公共prepare边界，
低负载查询、被剪掉的已执行行、残留复制候选都计时计数。高batch尾部A=4会真实触发扩容、复制和分支。

实现字段 `active_bands=((1,16,'single'),(4,16,'all'))`，高负载回到原N3 single。
与 `suffix_max_active=4` 共同使用。记录每次活跃数、预算、分支及复制启用状态；
预算审计、逐请求配额、物理arena规划同步覆盖新规则，旧收据仍可读取。
连续新到达测试覆盖A从1增长到5再下降，CPU物理oracle覆盖常量负载与对应静态策略每次core/coda一致，
并检查metadata复用一致、完整target提交和KV释放。连续到达不声称支持quiet模式。

开发别名为 `load_bands16_quiet_metadata` 与 `load_bands16local_quiet_metadata`。
GPU计划：B2/16token短检查，随后B64、B4、B2、B1各臂一次128token；与原在线全局/等分、
优化AR、WFD、CopyLoop和LoopFill同卡同arena对照。不改正式mixed64冻结输入或九个基线参数。
这是待实测的新在线规则；不得拼接前面的静态胜出点当作其性能。
