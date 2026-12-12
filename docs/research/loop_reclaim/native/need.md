# 在借出循环段之前检查不借用的结果

[原生解码](frontier.py) · [首次超时判定](admission_forecast.py) · [调度](traffic_reserve.py) · [审计](audit_traffic.py) · [配对分析](need_report.py)

[逐请求对照](coverage_changes.md)给出了两种情况。严重过载时，R24 根可以通过一次短驻留拿到本来会迟到的确认输出。每秒 8 条的两个负载里，即使 60 次借用都达标，也没有一次改变借用者本人的达标状态。用借用次数、借用后成功率或预测通过率做目标，都会把这两种情况混在一起。

## 动作

只在全部槽都已经就绪、当前没有临时占用、没有排队超过或等于 1250 ms 的请求时考虑借出。存在等待者且有空位时仍优先分配空位。只借给以 R24 开始且尚未输出的会话，普通入场不会中断已经服务的会话。每条流交付三项后才可成为借出者，剩余配额需要大于两项，保护最初两条长流。满足条件的借出者中优先剩余配额最大的。

给一个新到的 B 发出借用，需要以下三项同时成立。

1. 正常等下去，B 的首项预计迟到。对所有当前正在运行的请求，按根还剩多少段和已知的剩余配额估计释放时间。逐一模拟已经到达的等待者如何获得空位。等待第二项者排在第一组，按绝对期限排序。其余请求按 order 的规则。传输在同一条复制流上串行，根可以在自己要读的历史就绪后开始计算。
2. 现在借用，B 的第一项预计来得及。传输其末段长历史和首尾层，再用一个 8 轮步达到 R32。只让它交付一个 token，随后归还该段，原会话的前 24 轮长历史继续留在设备上。
3. 借用后，所有已欠的第二项以及 B 的第二项预计都能准时。沿用 pledge 的[空位预算](reservation.md)。B 的后继在判断时按最坏 R0 估计，交付真实结果后按实际根的深度安排。没有空闲槽被保留给未来请求。

满足条件者按到达先后选择。这里对空位的估计使用当前已知的生成上限、根进度、当前到达和已发生的输出时间。之后的拒绝、实际释放时间和未来到达均不可见。该启发式方法每次只模拟现有队列。若有 Q 个等待请求和 S 个槽，逐轮扫描候选并维护槽释放的最小堆，计算成本为 O(Q² + Q log S + S)，需另外计入执行器端到端时延。

## 配对比较

| 方案 | 判断第一项是否需要借用 | 检查第二项 | 实际搬运 |
|---|---|---|---|
| order | 始终不借 | 无需 | 整条正式进入 |
| pledge | 不判断必要性 | 是 | 分段 |
| need | 模拟当时已到达的队列 | 是 | 分段 |
| solo | 只看最早的空位 | 是 | 分段 |
| needone | 模拟队列，有未再次入场的借用者时禁止再借 | 是 | 分段 |
| 完整搬运 need | 模拟队列 | 沿用分段的估计 | 整条 |
| 完整搬运 needfull | 模拟队列 | 按完整的往返传输估计 | 整条 |

主比较是 need 相对于 order 和两种完整搬运方案的全组每秒达标请求。还应报告 pledge 以检验加入第一项必要性预测的价值。要求首项不超过 500 ms，所有后续间隔不超过 750 ms。同步检查每轮传输量、两类用户的完成时间、第二项间隔、谁多达标和谁失去达标。多种策略的时钟反馈会改变排队状态，完整搬运与部分搬运可能选到不同的人。仅当全程收益超过强准入对照才进一步推广，若只减少模型状态传输，只汇报数据移动上的差异。

## 实验边界

第 33–38 批的推理及调度代码固定在 [8fd99e76](https://github.com/BaideBear/LoopSpec_bench/tree/8fd99e76/docs/research/loop_reclaim/native)。这些批次没有使用 need。新增实现先在 n33 的隔离目录通过调度与预测测试，并在第 29–36 批已记录的轨迹上核对逐请求统计。CPU 测试没有提供 need 的实际服务性能。

这轮预先列出的开发对照如下。39–42 复用 29–32 的短时过载，43–44 复用 33–34 的每秒 8 条，45–46 复用 37–38 的每秒 10 条。全部通过输入、开始状态、生成配额、预定到达、模型清单哈希和 R32 参照逐项匹配。按相同方法次序与相反次序各运行一次。先看过载数据，与 order 没有可靠差异时，应分析限制，无须把所有已列命令都跑完。每秒 6.25 条的两组输入已无 R24 首项救回空间，暂不列入开发运行。所有这些数据都是已知负载，若确认有增益仍须在独立新输入上复查。

## 复现命令

第 39–46 批使用[加入暂存区之前的执行器](https://github.com/BaideBear/LoopSpec_bench/tree/45334a7c/docs/research/loop_reclaim/native)。由 n33 项目 Python 环境在原始记录目录执行。每次一张已空闲的卡，结束立即释放。配置 LOOP_ROOT 为模型和代码资产所在的目录，GPU 为设备编号。

```bash
N=docs/research/loop_reclaim/native
bash "$N/run.sh" "$GPU" 300 "$N/traffic_bench.py" traffic39.json --seed 117 --length 1536 --initial 8 --hot 2 --cap 8 --pattern burst --warm 12 --repeats 2 --tick-ms 40 --copy-ms 100 --backed --stagger --committed 4 --physical --arms sany+order@3/path sany+need@3/path sany+pledge@3/path sany+solo@3/path sany+needone@3/path sanyfull+need@3/path sanyfull+needfull@3/path
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_traffic.py" traffic39.json > traffic39_audit.json
```

```bash
N=docs/research/loop_reclaim/native
bash "$N/run.sh" "$GPU" 300 "$N/traffic_bench.py" traffic40.json --seed 118 --length 1536 --initial 8 --hot 2 --cap 8 --pattern fast --warm 12 --repeats 2 --tick-ms 40 --copy-ms 100 --stagger --committed 4 --physical --arms sany+order@3/path sany+need@3/path sany+pledge@3/path sany+solo@3/path sany+needone@3/path sanyfull+need@3/path sanyfull+needfull@3/path
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_traffic.py" traffic40.json > traffic40_audit.json
```

```bash
N=docs/research/loop_reclaim/native
bash "$N/run.sh" "$GPU" 280 "$N/traffic_bench.py" traffic41.json --seed 119 --length 1024 --initial 8 --hot 2 --cap 8 --pattern burst --warm 12 --repeats 2 --tick-ms 40 --copy-ms 66.66666666666667 --backed --stagger --committed 4 --physical --arms sany+order@3/path sany+need@3/path sany+pledge@3/path sany+solo@3/path sany+needone@3/path sanyfull+need@3/path sanyfull+needfull@3/path
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_traffic.py" traffic41.json > traffic41_audit.json
```

```bash
N=docs/research/loop_reclaim/native
bash "$N/run.sh" "$GPU" 280 "$N/traffic_bench.py" traffic42.json --seed 120 --length 1024 --initial 8 --hot 2 --cap 8 --pattern fast --warm 12 --repeats 2 --tick-ms 40 --copy-ms 66.66666666666667 --stagger --committed 4 --physical --arms sany+order@3/path sany+need@3/path sany+pledge@3/path sany+solo@3/path sany+needone@3/path sanyfull+need@3/path sanyfull+needfull@3/path
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_traffic.py" traffic42.json > traffic42_audit.json
```

```bash
N=docs/research/loop_reclaim/native
bash "$N/run.sh" "$GPU" 300 "$N/traffic_bench.py" traffic43.json --population 48 --horizon-ms 5000 --seed 121 --length 1024 --initial 8 --hot 2 --cap 8 --pattern fast --warm 12 --repeats 2 --tick-ms 40 --copy-ms 66.66666666666667 --backed --stagger --committed 10 --physical --arms sany+order@3/path sany+need@3/path sany+pledge@3/path sany+solo@3/path sany+needone@3/path sanyfull+need@3/path sanyfull+needfull@3/path
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_traffic.py" traffic43.json > traffic43_audit.json
```

```bash
N=docs/research/loop_reclaim/native
bash "$N/run.sh" "$GPU" 300 "$N/traffic_bench.py" traffic44.json --population 48 --horizon-ms 5000 --seed 122 --length 1024 --initial 8 --hot 2 --cap 8 --pattern fast --warm 12 --repeats 2 --tick-ms 40 --copy-ms 66.66666666666667 --backed --stagger --committed 10 --physical --arms sany+order@3/path sany+need@3/path sany+pledge@3/path sany+solo@3/path sany+needone@3/path sanyfull+need@3/path sanyfull+needfull@3/path
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_traffic.py" traffic44.json > traffic44_audit.json
```

```bash
N=docs/research/loop_reclaim/native
bash "$N/run.sh" "$GPU" 300 "$N/traffic_bench.py" traffic45.json --population 48 --horizon-ms 4000 --seed 121 --length 1024 --initial 8 --hot 2 --cap 8 --pattern fast --warm 12 --repeats 2 --tick-ms 40 --copy-ms 66.66666666666667 --backed --stagger --committed 10 --physical --arms sany+order@3/path sany+need@3/path sany+pledge@3/path sany+solo@3/path sany+needone@3/path sanyfull+need@3/path sanyfull+needfull@3/path
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_traffic.py" traffic45.json > traffic45_audit.json
```

```bash
N=docs/research/loop_reclaim/native
bash "$N/run.sh" "$GPU" 300 "$N/traffic_bench.py" traffic46.json --population 48 --horizon-ms 4000 --seed 122 --length 1024 --initial 8 --hot 2 --cap 8 --pattern fast --warm 12 --repeats 2 --tick-ms 40 --copy-ms 66.66666666666667 --backed --stagger --committed 10 --physical --arms sany+order@3/path sany+need@3/path sany+pledge@3/path sany+solo@3/path sany+needone@3/path sanyfull+need@3/path sanyfull+needfull@3/path
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_traffic.py" traffic46.json > traffic46_audit.json
```

将 k 设置为实际已跑完的最后一批编号。

```bash
CUDA_VISIBLE_DEVICES="" python -B "$N/need_report.py" . "$k" > need_report.json
```

## 复算已完成的第 39 批及之后的结果

[按场景的复算表](need_tables.md)列出了已完成的批次。原始记录在 n33 单卡上按上述参数测得。由包含原始记录的目录运行下列 CPU 命令。仓库中的原始数据位于 docs/research/loop_reclaim/native，在该目录中执行时 D 设为当前目录。下列命令按实际归档的最后一个批次逐一复核触发条件，再校对所有汇总。

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=""
D=.
k=46
for f in $(seq -f "traffic%02g" 39 "$k")
do
    python -B "$D/audit_traffic.py" "$f.json" | cmp - "${f}_audit.json"
done
python -B "$D/need_report.py" . "$k" | cmp - need_report.json
python -B "$D/need_grid.py" . "$k" | cmp - need_grid.json
python -B "$D/need_tables.py" . "$k" | cmp - need_tables.md
```

## 第 39 批，1536 位置突发

[原始记录](traffic39.json) · [审计](traffic39_audit.json) · [汇总](need_report.json)。第 39 批以 [80d761ca](https://github.com/BaideBear/LoopSpec_bench/tree/80d761ca/docs/research/loop_reclaim/native) 的代码运行，与第 29 批的输入、到达、起始状态和参照相同。14 次运行、6888 个计时内输出、344 次交接。监控在进程成功退出时出现查询超时，复查设备已释放。

下表的达标数分两轮报告，其余字段是每轮均值。原有组完成时间只统计不受保护的 6 条。新到第一、二项均从该请求到达算起，P95 为当轮 16 个新到请求的完成时间按最近秩计算的第 16 个值，实际等于本轮最慢的新请求。时间单位为 ms。每个方法的初始 8 条均达标。

| 方案 | 达标 | 每秒达标 | 借用 | 原有完成 | 新到第一项 | 新到第二项 | 新到 P95 完成 | 全体平均完成 | 双向 GB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| order | 11、11 | 3.11 | 0 | 929 | 1399 | 1459 | 2973 | 1892 | 68.71 |
| need | 14、14 | 3.90 | 6 | 1033 | 1296 | 1506 | 3229 | 1948 | 83.49 |
| pledge | 14、14 | 3.82 | 6 | 1032 | 1317 | 1538 | 3304 | 1961 | 83.50 |
| solo | 12、12 | 3.42 | 4 | 994 | 1396 | 1511 | 3148 | 1947 | 78.58 |
| needone | 13、13 | 3.62 | 4 | 973 | 1427 | 1539 | 3007 | 1965 | 78.46 |
| 完整搬运 need | 13、13 | 3.59 | 5 | 1059 | 1371 | 1551 | 3230 | 1994 | 112.15 |
| 完整搬运 needfull | 13、13 | 3.60 | 5 | 1059 | 1368 | 1549 | 3227 | 1992 | 112.15 |

need 相对 order 每秒达标高 25.42%。12 次借用都达标，其中 10 次改变了本人原先超时的结果，其他新到中有 4 次失去达标机会。两轮净增加 6 次达标。原有组平均完成慢 11.11%，新到 P95 慢 8.62%，全体平均完成慢 3.00%。相对整份搬运的 needfull，传输降低 25.56%，每秒达标高 8.36%。与未检查是否需要借用的 pledge 相比，达标集合完全相同，达标速率差异只有 2.08%。尚不能将主要收益归功于新加的判断。

## 第 40 批，1536 位置快速到达

[原始记录](traffic40.json) · [审计](traffic40_audit.json)。14 次运行、7000 个计时内输出、316 次交接。与第 30 批的起始状态、到达和输出参照一致。实验成功退出后监控重查确认设备已释放。

| 方案 | 达标 | 每秒达标 | 借用 | 原有完成 | 新到第一项 | 新到第二项 | 新到 P95 完成 | 全体平均完成 | 双向 GB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| order | 9、10 | 2.65 | 0 | 974 | 1431 | 1494 | 3011 | 1917 | 68.73 |
| need | 13、13 | 3.43 | 5 | 1098 | 1437 | 1638 | 3127 | 2033 | 86.75 |
| pledge | 13、13 | 3.43 | 5 | 1098 | 1437 | 1638 | 3128 | 2034 | 86.75 |
| solo | 12、12 | 3.26 | 4 | 1061 | 1437 | 1585 | 2943 | 1992 | 83.13 |
| needone | 10、10 | 2.74 | 2 | 987 | 1436 | 1535 | 3043 | 1957 | 74.72 |
| 完整搬运 need | 12、12 | 3.24 | 4 | 1095 | 1477 | 1620 | 2990 | 2029 | 111.95 |
| 完整搬运 needfull | 11、11 | 3.03 | 3 | 1073 | 1468 | 1590 | 2990 | 2002 | 103.28 |

全体原有 8 条在各方法均达标。need 和 pledge 每轮都借用五次，计时接近。order 在两个方向的运行里相差一次达标，说明有临界时刻影响结果。need 比只允许一人等待重新入场的 needone 每次多达标三条，原有组则慢约 111 ms。

## 1536 个历史位置，两批合并

共 48 份不同输入，每份按正逆序各跑一次。两批都是已有开发负载。计时从请求继续生成开始，不含此前的预填充或检查点创建。所有方法按固定工作量排空队列。全程达标要求首项 ≤ 500 ms，之后任意间隔 ≤ 750 ms。每秒达标用四轮的达标数之和除以四轮总耗时。双向传输为每轮平均 GB，原有完成与新到 P95 完成以 ms 计。

| 方案 | 达标 / 96 | 每秒达标 | 双向 GB | 原有完成 | 新到 P95 完成 |
|---|---:|---:|---:|---:|---:|
| order | 41 | 2.879 | 68.72 | 952 | 2992 |
| need | 54 | 3.659 | 85.12 | 1065 | 3178 |
| pledge | 54 | 3.622 | 85.12 | 1065 | 3216 |
| solo | 48 | 3.335 | 80.85 | 1028 | 3046 |
| needone | 46 | 3.176 | 76.59 | 980 | 3025 |
| 完整搬运 need | 50 | 3.415 | 112.05 | 1077 | 3110 |
| 完整搬运 needfull | 48 | 3.315 | 107.71 | 1066 | 3109 |

与 order 相比，need 挽回 19 次借用者的超时，另有 6 个未借用的新到观测失去原先的达标机会。初始会话在二者下均为 32/32，全部交付间隔在 need 下均达标。**净增加 13 个达标观测，每秒达标提高 27.07%**。双向传输增加 23.86%，平均完成延后 4.54%，可抢占原有用户平均完成延后 11.95%，新到 P95 完成延后 6.21%。

与完整搬运 need 和 needfull 比，每秒达标分别高 7.15% 和 10.38%，传输分别少 24.03% 和 20.98%。前者是这两组输入里更强的完整搬运对照。调度规则相同，实际时钟仍会改变触发次数，差异包含按段恢复后调度更灵活的影响。这是特定负载的独立信号，不足以推导稳态容量。

### 对时限的敏感性

[计算程序](need_grid.py) · [全部结果](need_grid.json)。使用此前的首项 400–600 ms、步长 50 ms 和后续间隔 500–1000 ms、步长 25 ms 的 105 个组合。只修改评价标准。所有调度器均按原先的 500/750 ms 运行。各点共享同一实测轨迹，不能视为 105 次独立试验。

| 对照 | need 每秒达标更高 / 相同 / 更低 | need 达标数更多 / 相同 / 更少 |
|---|---:|---:|
| order | 100 / 0 / 5 | 101 / 1 / 3 |
| pledge | 105 / 0 / 0 | 0 / 105 / 0 |
| solo | 102 / 0 / 3 | 102 / 3 / 0 |
| needone | 101 / 0 / 4 | 101 / 2 / 2 |
| 完整搬运 need | 102 / 0 / 3 | 102 / 3 / 0 |
| 完整搬运 needfull | 86 / 0 / 19 | 86 / 19 / 0 |

比较 order 时，失利的五组都放宽了首项时限至 550 或 600 ms，同时将最大停顿限制在 500–550 ms 范围。相比取消第一项必要性判断的 pledge，两种算法在 105 组上的达标数全部相同，主时限下连达标者集合都相同。每秒达标高 1.02% 完全来自排空耗时差异。两次计时不能证明这项小差异稳定。

### 结论与下一步

当前较有力的证据支持在过载恢复时，允许 R24 根使用其他流末段空间，并按后继剩余循环量安排再次入场。预测不借用是否会迟到的额外贡献仍待确认。先用每秒 8 条的轨迹检查是否减少无效借用，再用每秒 10 条检验是否漏掉可以挽回的请求。若仍与 pledge 相近，优先保留更简单的方法。论文还需要未用于开发的历史和到达顺序、自然停止、预填充共存和更长的持续负载。

## 第 41–42 批，1024 个历史位置的短队列

[完整指标](need_tables.md) · [汇总程序](need_tables.py)。两批均有 8 个物理槽、24 条请求、错开的保存位置及 4 个只保留已确认状态的新请求。代码沿用第 39 批的版本。每次新批次都重建同一份输入、预热和 R32 贪心参照，由 need_report 逐字段检查匹配关系。

[第 41 批突发输入](traffic41.json)与第 31 批配对。[审计](traffic41_audit.json)核对 14 次运行、6552 个计时内输出和 340 次交接。need 两次分别达标 15/24，order 分别为 13/24 和 12/24，相比 order 每秒达标高 12.07%，但可抢占的原有请求平均完成慢 11.83%。两种完整搬运也都达到 15/24。在这组负载中，完整搬运 needfull 的达标速率最高。need 相对它少传 25.52%，每秒达标低 1.99%。相比 pledge，达标集合完全相同。该批进程正常退出时监控查询超时，重新检查通过，设备已释放。

[第 42 批快速到达](traffic42.json)与第 32 批配对。[审计](traffic42_audit.json)核对 14 次运行、6608 个计时内输出和 348 次交接。need 两次各达标 14/24，order 分别为 12/24、13/24，取消首项必要性预测的 pledge 分别为 14/24、15/24，两个完整恢复对照均是 14/24。监控在成功退出后重查设备空闲通过。

两批合并，order 达标 50/96，need 达标 58/96，两种完整恢复均为 58/96，pledge 为 59/96。need 相比 order 每秒达标高 11.39%，代价是原有组平均完成晚 9.87%、新到 P95 完成晚 6.00%。相比更快的完整恢复 needfull，传输少 27.33%，每秒达标低 1.12%。虽然分段组相对完整恢复多挽回 8 个借用者，其它新到用户同时少达标 8 次。这解释了全组人数完全相同。结论限定为 1024 个历史位置、两个开发负载。在较短历史上减少数据移动没有带来稳定的用户收益。

## 第 43–44 批，每秒 8 条

[第 43 批](traffic43.json)复用第 33 批输入。[原始事件核验](traffic43_audit.json)共 14 次运行、13216 个计时内输出、650 次交接。进程正常退出的监控查询超时，设备重查空闲通过。两轮中 need 共借用 5 次，pledge 借用 22 次。相比 pledge，need 每秒达标提高 2.64%，传输减少 10.56%。但这 5 次借用对应的请求在 order 中都能达标。相对 order，其他用户 3 次由超时转达标，5 次失去达标资格，达标总数从 90/96 变为 88/96。中间 24 条到达的达标速率相同。

保留了 solo 对照两轮 45/48 和 37/48 的差异。第二轮在计时开始后 2612.71 ms 的一个计算步耗时 467.81 ms，该轮所有有计算的步的中位耗时为 36.02 ms。其它 13 次运行的最长单步都未超过 41 ms。原始事件的最后一项减第一项包含该步从调度决策开始到 CPU 看见输出的时间，不能直接断言是 GPU 计算问题。还未确定成因，不用这次差异单独论证预测精度。


[第 44 批](traffic44.json)与第 34 批共用输入。[审计](traffic44_audit.json)覆盖 14 次运行、12768 个计时内输出和 630 次交接。七组两轮均达标 45/48。pledge 共借用 35 次，need 未借用。监控查询在进程成功退出后超时，复查设备已空闲。

两批合并，order 达标 180/192，每秒 7.330 条。need 达标 178/192，每秒 7.241 条。pledge 达标 176/192，每秒 7.131 条。必要性预测把借用次数从 57 降至 5，相对 pledge 传输减少 15.59%，每秒达标增加 1.54%。与 order 相比，need 每秒达标低 1.21%，传输多 1.80%，新到 P95 完成晚 3.72%，可抢占原有组平均完成晚 1.26%。二者在中间 24 条到达上的达标速率均为每秒 6.917 条。此负载下直接采用 order 更简单，没有证据支持启用借用。

## 第 45–46 批，每秒 10 条

[第 45 批](traffic45.json)与第 37 批共用输入。[审计](traffic45_audit.json)覆盖 14 次运行、13216 个计时内输出和 760 次交接。进程完成时监控查询超时，重查设备空闲通过。need 两轮达标 35/48 和 36/48，order 达标 35/48 和 34/48。相对 order，借用者中多达标 7 个，其他新到请求有 3 个从超时变为达标，8 个由达标变为超时。每秒达标提高 1.88%，但中间 24 条到达中每秒达标从 6.311 降为 6.131。新到请求首项等待超过 1250 ms 的次数由 13 增至 16。solo 在中间组达到每秒 6.852 条。

[第 46 批](traffic46.json)与第 38 批共用输入。[审计](traffic46_audit.json)覆盖 14 次运行、12768 个计时内输出和 740 次交接。进程退出时监控查询超时，退出码为 0，重查设备已空闲。need 两轮均达标 34/48，order 为 33/48 和 34/48。两轮汇总后，need 每秒达标 5.886 条，低于 order 的 5.927 条。

两个输入合计，need 的借用者挽回 16 次，其他新到用户得到 7 次，失去 20 次。总达标数从 136/192 变为 139/192。把两边任一距离时限在 25 ms 以内的变化排除，挽回 17 次、损失 19 次。按原始统计，全组每秒达标提高 0.61%，中间组由 6.298 降至 6.016，等待第一项超过 1250 ms 的次数由 31 增至 38。传输增加 13.59%，新到 P95 完成延后 5.14%，可抢占原有流平均完成延后 3.28%。105 组时限下达标数均较多，每秒达标则有 42 组落后。单看全程达标数会遗漏排空变慢的代价。

## 第 39–46 批的决策

较长历史下的集中到达仍值得研究。较短历史下的持续到达没有稳定的净收益。把必要性预测作为减少多余抢占的辅助手段保留，不将其作为论文主贡献。优先验证[在暂存区直接完成最深的根](band.md)，争取让首项提前且不打断原有用户。所有对照分配同样大小的缓冲区，并加入只预取不执行的对照来识别收益。
