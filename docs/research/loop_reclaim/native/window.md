# 根据待交付根的循环深度决定首次恢复量

[带宽下界](first_window.md) · [在线调度](traffic.py) · [独立的事件复算](audit_traffic.py) · [状态迁移测试](test_traffic.py)

## 执行规则

原生 Huginn 自投机，计算步为 8 轮，只有 R32 贪心确认后才交付。普通恢复先传输必要短尾和首尾层，接着按在途位置依赖连续换入四段长历史。分段借用的前提是接手一个在用的槽，借用者的根已在 R24。只覆盖该槽后八轮和首尾层，借出者低 24 轮的长历史留在设备。借用者只交付一项，随后归还或由下一个合格请求接手。同一个借出者最多接待三次，每个新借用者都重新检查原持有者的期限。后续按新的根深度重新排队，若纠错导致回到 R0，则按四段估计计算需求。

候选 **sany+win@3/path** 与 [此前的受限借用](fairness.md) 共用一次借用配额。普通驻留保证至少三个输出，余量不超过两个时不再被抢占。对于已交付过的请求，只有已累计交付至少三项、剩余超过六项且未曾借用时可以短驻留。对于第一次换入的 R24 请求，使用以下额外判断。

1. 只检查已经到达、仍在主机排队、尚未交付过的请求。以首项期限减去剩余计算步数乘 40 ms 的估计时间排序。继续使用整条换入策略的传输预算，1536 个位置按 100 ms 估计。
2. 逐一检查包含当前请求的队首集合，设共有 m 个，最末调整期限为 T。按当前布局，整条连续传输需要至少 132m − 96 层长历史，已让最后一个 R24 根享受提前交付。如果该量按比例换算的时间超过 T 减去当前时刻，且同一集合内至少另有一个根经过一段或更多计算，才为当前请求启用部分恢复。后一个条件确保整条传输的最后一位仍能够省下一些历史。
3. 这是逐次决策，计算预算是估计，忽略正在传输的数据、借出者回传、动态短尾和后续交付。在紧急情形中可能发现已经错过的期限，也可能过晚启用。离线的最小拆分次数不作为在线决策输入。独立审计按事件重构当时的队列，比较拆分前后两种需求量，并逐次核对是否真的做了对应选择。

## 实验前固定的比较

25、26 两批分别复用 23、24 的输入、保存状态、到达与配额，专用于已知过载场景的诊断。每批正逆序各一次。仍以首项 500 ms、后续每个相邻间隔 750 ms 内完成的请求数除以有限队列耗时为主要指标。报告所有 16 条新到请求的前两项交付时间、第一至第二项超时、后续超时、6 条原有可抢占会话的完成时间、全体平均完成和传输量。初始预填充和快照创建在计时外。

| 方法 | 首次换入允许借用 | 后续允许借用 |
|---|---|---|
| slack@2、slack@3、urgent@3 | 否 | 否 |
| drain | 只用空槽 | 否 |
| sany+cap@3 | 否 | 一次 |
| sany@3 | 否 | 可重复 |
| sany+front@3 | 每个合格的 R24 | 否 |
| sany+gate@3 | 按队列压力 | 否 |
| sany+all@3 | 每个合格的 R24 | 与首次共一次 |
| sany+win@3 | 按队列压力 | 与首次共一次 |
| sanyfull+win@3 | 使用 win 的规则，但搬回全部历史 | 与首次共一次，同样搬回全部历史 |

预选的普通对照为 slack@2。额外比较同 q 的 slack@3 和此前两批长上下文中达标数更高的 sany@3。若第一项提前却扩大第一项至第二项的停顿，不能以首项改善单独支撑论文贡献。

```bash
N=docs/research/loop_reclaim/native
bash "$N/run.sh" "$GPU" 300 "$N/traffic_bench.py" traffic25.json --seed 117 --length 1536 --initial 8 --hot 2 --cap 8 --pattern burst --warm 12 --repeats 2 --tick-ms 40 --copy-ms 100 --backed --stagger --committed 4 --physical --arms slack@2/path sany+win@3/path sany+all@3/path sany+gate@3/path sany+front@3/path slack@3/path sany+cap@3/path sany@3/path sanyfull+win@3/path urgent@3/path drain/path
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_traffic.py" traffic25.json > traffic25_audit.json
```

```bash
N=docs/research/loop_reclaim/native
bash "$N/run.sh" "$GPU" 300 "$N/traffic_bench.py" traffic26.json --seed 118 --length 1536 --initial 8 --hot 2 --cap 8 --pattern fast --warm 12 --repeats 2 --tick-ms 40 --copy-ms 100 --stagger --committed 4 --physical --arms slack@2/path sany+win@3/path sany+all@3/path sany+gate@3/path sany+front@3/path slack@3/path sany+cap@3/path sany@3/path sanyfull+win@3/path urgent@3/path drain/path
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_traffic.py" traffic26.json > traffic26_audit.json
```

## 验证集与指标

另外固定 27、28 两批未用过的历史。长度选在 768 和 1536 之间的 1024 个位置，种子分别为 119 和 120。传输时间估计仍和历史长度成正比，计算步估计不变。两批独立于参数选择和压力诊断，不要求末尾题目与旧输入完全不同，不推断生产负载的分布。候选、对照、顺序和主阈值不因前两批结果改变。每个场景仍各有 24 条请求，8 条初始驻留，其中 2 条受保护。突发场景初始会话已有完整主机备份，快速场景首次抢占要回传对应的历史，不能将两种场景的差异单独归因于到达模式。

[复算程序](window_report.py)按请求 ID 配对，先在同一请求内平均正逆序两次，再计算候选相对各个对照的差值。对发生首次短驻留的请求，追踪下一次入场时的实际根深度，拆分从首项到重新入场的等待及重入到第二次交付的时间。该子集受方法选择影响，所有面向用户的比较仍使用完整请求组。每一个方法两次的达标数之和除以耗时之和。对 105 组时限的补充分析使用同一批已记录的交付时刻，不作为多次独立重复。

```bash
N=docs/research/loop_reclaim/native
bash "$N/run.sh" "$GPU" 280 "$N/traffic_bench.py" traffic27.json --seed 119 --length 1024 --initial 8 --hot 2 --cap 8 --pattern burst --warm 12 --repeats 2 --tick-ms 40 --copy-ms 66.66666666666667 --backed --stagger --committed 4 --physical --arms slack@2/path sany+win@3/path sany+all@3/path sany+gate@3/path sany+front@3/path slack@3/path sany+cap@3/path sany@3/path sanyfull+win@3/path urgent@3/path drain/path
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_traffic.py" traffic27.json > traffic27_audit.json
```

```bash
N=docs/research/loop_reclaim/native
bash "$N/run.sh" "$GPU" 280 "$N/traffic_bench.py" traffic28.json --seed 120 --length 1024 --initial 8 --hot 2 --cap 8 --pattern fast --warm 12 --repeats 2 --tick-ms 40 --copy-ms 66.66666666666667 --stagger --committed 4 --physical --arms slack@2/path sany+win@3/path sany+all@3/path sany+gate@3/path sany+front@3/path slack@3/path sany+cap@3/path sany@3/path sanyfull+win@3/path urgent@3/path drain/path
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_traffic.py" traffic28.json > traffic28_audit.json
```

## 第 25 批，突发诊断

[原始事件](traffic25.json) · [逐次审计](traffic25_audit.json) · [所有方法与配对指标](window_report.json)。22 次运行，10824 个计时内输出，1115 次交接。输入、检查点、到达、配置和 R32 参照与 23 号逐项一致。进程退出码 0，记录状态 ok，全部审计通过。外层监控最后一次 nvidia-smi 查询超时，复查设备已释放。以下为两轮均值，时间是从各自到达算起的 ms，首项、第二项和两列超时均只统计新到组。间隔超时指第一项与第二项相隔超过 750 ms。原有完成只包括六条可抢占会话，达标数覆盖全部 24 条。

| 方法 | 首项 | 第二项 | 首项超时 | 间隔超时 | 原有完成 | 传输 GB | 两次达标 | 每秒达标 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| drain | 1417 | 1472 | 16 | 0 | 954 | 68.71 | 8、8 | 2.29 |
| slack@2 | 571 | 637 | 8 | 0 | 2841 | 215.03 | 3、3 | 0.72 |
| slack@3 | 564 | 628 | 8 | 0 | 2915 | 217.32 | 3、3 | 0.72 |
| sany+cap@3 | 543 | 607 | 7.5 | 0 | 2866 | 195.70 | 4、4 | 0.99 |
| sany+front@3 | 456 | 964 | 6 | 7 | 2097 | 201.16 | 4、4 | 0.91 |
| sany+gate@3 | 543 | 753 | 7 | 2 | 2526 | 208.86 | 4、4 | 0.96 |
| sany+all@3 | 428 | 919 | 5 | 7 | 2467 | 199.41 | 4、4 | 0.98 |
| sany+win@3 | 520 | 644 | 7 | 1 | 2641 | 196.23 | 5、5 | 1.19 |
| sanyfull+win@3 | 687 | 1027 | 9 | 3 | 2686 | 199.53 | 6、7 | 1.59 |

win 每轮只在 5 个符合条件的首次抢占里允许 1 次分段借用。两次借用的会话重入时根都处于 R16，平均在第一项后等 966 ms 才被再次调入，随后再用 120 ms 交付第二项。两条均超时。all 的 14 次首次借用也全部错过第二项，重入时两次 R8、十二次 R16。win 比普通 slack@2 多两条达标，但这两条增益并非直接来自首次借用者的成功。完整传输的 win 对照和直接跑完在场请求的 drain 都更高。drain 保住了 8 条初始流，16 条新到会话无一达标。后续需保留 drain，分开报告初始与新到两组的达标数。

## 第 26 批，快速到达诊断

[原始事件](traffic26.json) · [逐次审计](traffic26_audit.json)。22 次运行、11000 个计时内输出、1064 次交接，与 24 号核对通过。与 25 号一样，最后一次监控查询超时，进程退出码 0，记录状态 ok，复核及设备释放检查通过。

| 方法 | 首项 | 第二项 | 首项超时 | 间隔超时 | 原有完成 | 传输 GB | 两次达标 | 每秒达标 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| drain | 1479 | 1541 | 16 | 0 | 983 | 68.73 | 8、8 | 2.26 |
| slack@2 | 652 | 725 | 9 | 0 | 3109 | 225.36 | 2、2 | 0.50 |
| slack@3 | 682 | 758 | 11.5 | 0 | 2973 | 221.06 | 2、2 | 0.50 |
| sany+cap@3 | 644 | 717 | 11 | 0 | 3295 | 209.13 | 2、2 | 0.50 |
| sany+front@3 | 531 | 1342 | 6 | 11 | 2319 | 207.31 | 3、3 | 0.72 |
| sany+gate@3 | 662 | 1231 | 10 | 6.5 | 3144 | 217.16 | 3、2 | 0.58 |
| sany+all@3 | 506 | 1210 | 6 | 10 | 2455 | 195.64 | 4、4 | 0.96 |
| sany+win@3 | 549 | 1060 | 10 | 7 | 2846 | 201.73 | 4、4 | 1.00 |
| sanyfull+win@3 | 764 | 1230 | 11 | 4 | 2946 | 221.00 | 6、6 | 1.45 |

win 每轮有 7 次首次借用。两轮共 14 次，重入时均处于 R16。第一项后平均排队 890 ms，重入到第二项平均 183 ms，14 次全部超时。两批合计 win 达标 18/96，高于预选基线 10/96，低于整条传输的 win 25/96 和 drain 32/96。win 在这两批中每轮平均 1 条新到会话达标，drain 为 0。win 两批共 16 次首次借用，借用者没有一条全程达标。只根据首项压力拆分会把负担推到下次恢复。

25、26 号均使用原监控进程。后续[监控](../gpu/guard.py)在查询超时且实验已退出时额外要求重新查询确认设备空闲才返回子进程退出码。若进程仍在运行，继续按原逻辑终止实验。两次空闲检测、单卡锁、任务时间上限和监控间隔不变。[四项模拟测试](../gpu/test_guard.py)在 n33 CPU 上通过。

## 只满足首项期限还缺什么

[复核程序](rolling.py) · [手工测试](test_rolling.py)。令 s 为观察时刻，取尚未在 s 完成、且在 s+250 ms 之前或恰好到达的请求。在所有流满足首项 500 ms 和后续 750 ms 的情况下，其中每条都需要在 (s, s+750 ms] 至少交付一次。若在 s 之前从未交付，首项期限最晚为 s+750 ms。已经交付过的会话，下一项最晚也要在 s+750 ms 交付。按各自真实完成时间统计，人数只在到达减 250 ms 时上升。枚举这些时刻及时间零，取人数最多的最早窗口。

在整请求连续换入、每个槽最多拥有一条会话、从主机恢复且不重算的条件下，窗口开始时最多有 8 条请求可以不换入就交付，包含已经在排队复制的槽。若需要服务 M 条，至少要在该窗口内传入 max(0,132(M−8)−96) 层的长历史。最后一个允许在只收到最后八轮和首尾层后就交付。和首项下界相同，这里忽略短尾、写回与所有运算。分段驻留可以让多个请求的部分历史同时占用一个槽，此时不直接适用这个整请求下界。

用记录中的完成时间估计的是**给定这些会话存活区间**的带宽要求。不同算法可以让请求提前完成并改变 M。该估计不能作为所有调度器都会失败的证明。实际窗口中的交付数只要求交付至少一项，并不代表一条流全程都达标。

[逐次窗口结果](rolling.json)显示 25 号在 s=535 ms、26 号在 s=502 ms 出现 24 条请求都需要在后续 750 ms 内交付的情形。仅用 8 个整请求槽，满足所有请求至少需要 87.20 GB/s。假设 H2D 为 56 GB/s，至少 6 条会错过这个窗口。win 在两批窗口中平均交付给 16.5 和 17 条不同会话，slack@2 均为 15 条，drain 为 13 和 11 条。窗口内覆盖更多流和让更多流全程达标可以有不同的排序。
