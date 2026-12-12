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

以下预先列出下一轮的开发对照。39–42 复用 29–32 的短时过载，43–44 复用 33–34 的每秒 8 条，45–46 复用 37–38 的每秒 10 条。全部通过输入、开始状态、生成配额、预定到达、模型清单哈希和 R32 参照逐项匹配。按相同方法次序与相反次序各运行一次。先看过载数据，与 order 没有可靠差异时，应分析限制，无须把所有已列命令都跑完。每秒 6.25 条的两组输入已无 R24 首项救回空间，暂不列入开发运行。所有这些数据都是已知负载，若确认有增益仍须在独立新输入上复查。

## 复现命令

以下是候选运行命令，不表示已经完成。由 n33 项目 Python 环境在原始记录目录执行。每次一张已空闲的卡，结束立即释放。配置 LOOP_ROOT 为模型和代码资产所在的目录，GPU 为设备编号。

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
