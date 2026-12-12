# 同一到达顺序下改变请求速率

## 更长的到达队列

[到达生成与输入清单](horizon.py)从两个新种子构造每批 48 条定长历史，每份长历史包含 1024 个位置，保留末尾输入。最初在设备放 8 条，保护两条，后续 40 条由主机恢复，其中 10 条只保留已确认上下文。每批先衔接真实 Huginn 推理 4–12 步，后续生成配额依旧为已知上限。所有方法使用 8 个实际槽，32 行循环图。48 条会话对应六组各 8 条的主机快照，不附加占位显存。

每个种子先抽 40 个指数间隔，统一缩放使第 40 条请求恰好在 6400、5000 或 4000 ms 到达，对应 6.25、8 或 10 条每秒。即同一批到达的相对时刻固定，改变负载。末条时刻固定，不能把这当作独立的无边界泊松过程。

将 40 条实际到达的请求全体作为新到组，完整计入迟到和排空。另单独报告其中第 9 到 32 条共 24 条中间到达的请求，把最前和最后的 8 条作为边界。每条从预定到达开始计时，记录到达至首个和第二个确认输出的等待，最大相邻交付间隔、平均与 P95 完成时间、原有组达标和新到组达标。中间组达标数除以从第 8 到第 32 条到达的时长，对应这个到达窗口内满足 SLO 的请求速率。该指标计入窗口后完成的请求，属于按到达分组的有限队列统计。另报全体达标总数除以从零至排空的耗时。

[预生成核对](horizons.json)。n33 CPU 已重新构造 96 条历史并确认整段输入哈希与第 1–28 批不重合。29–32 复用 25–28 的历史。每批末尾题目有 29 和 26 道曾在前面的批次出现，两个新种子之间重合 7 道。两批计时内的生成上限分别合计 944 和 912。最大 500 ms 内到达量依次为 8、9、10 和 5、6、7。此处只确认输入与到达轨迹，不含 GPU 实测结果。

## 看到新负载实测结果之前固定的比较

主候选 **sany+pledge@3/path**。从[先前两次误判](reservation.md#两个预测通过却超时的例子)出发，借用前对所有已交付首项但未正式入场的流一起计算第二项期限。若有人等了至少 1250 ms，先停止新增借用。出现空槽时，已借用过的流按第二项绝对期限最早优先。其余请求的准入规则与 order 相同。与 reserve 相比，预测本身不变，执行时优先兑现已经给出的借用机会。它不锁定空槽，也无法保证预测准确。

[实现](traffic_reserve.py) · [调度与换入](traffic.py) · [计时和校验](traffic_bench.py) · [独立审计](audit_traffic.py) · [统计程序](horizon_report.py)

| 对照 | 要回答的问题 |
|---|---|
| drain/path | 相对先到先服务、非抢占运行至完成能否增加达标会话 |
| sany+order@3/path | 无借用，仅按可行性与等待时间选择下一个完整换入的请求能否取得相同效果 |
| sany+immediate@3/path | 保持重入优先和停止新增的条件，取消空槽时间预测，能否达到同样效果 |
| sanyfull+pledge@3/path | 沿用分段版本的判断，但实际搬运整份历史。分段是否有独立价值 |
| sany+reserve@3/path | 原有长等待优先策略延缓了哪些借用者，又保护了哪些用户 |
| sanyfull+wholecost@3/path | 允许完整版本在预测中为一次借出归还计算两次全量复制，同时修正借出者的完成预测 |

两种完整传输对照与主候选使用相同的 path 顺序。R24 根可以在最后一段就绪后开始计算首项，因此首项可行性仍按 36/132 的历史量估算。区别在于整份历史必须复制完才可归还。实际决策都受设备时钟影响，策略对照没有强行重放同一交接顺序。

预先指定首项 ≤ 500 ms 且所有相邻间隔 ≤ 750 ms。主指标是全组达标总数除以排空时间，并检查中间到达组达标率和原有请求服务是否恶化。每种到达速率按两组输入合并，各自正逆序各一次。重复运行只反映同一输入上的计时波动。对照比较同时保留完整搬运两种版本，不能只挑弱的一种。若只优于 drain 或 order 而不优于完整搬运，优先解释为普通排队或临时交付的收益。若只减少传输而没有提升达标速率，结论限于数据移动。相邻 9 种时限也在原始计时上复算。

每次计时之前已在主机准备长历史、在途状态与同后端 R32 贪心参照，恢复初始 8 条请求。计时包含后续调度、所有到达后换入、原生推理、交付及队列排空。模型装载、会话预填充、初始状态恢复、创建快照及组间初始化不计时。测试没有自然结束、开放式持续请求或端到端预填充负载。

## 复现

在 n33 上使用项目环境，每次仅在 GPU 空闲时运行一批。需配置 LOOP_ROOT，指向模型与环境目录。先在 CPU 上运行 test_horizon.py 和 test_traffic.py。前者对六组主机快照做模拟，还把第 25 条开始的到达推迟 1 s，检查更改前的事件完全不变。

```bash
N=docs/research/loop_reclaim/native
bash "$N/run.sh" "$GPU" 300 "$N/traffic_bench.py" traffic33.json --population 48 --horizon-ms 5000 --seed 121 --length 1024 --initial 8 --hot 2 --cap 8 --pattern fast --warm 12 --repeats 2 --tick-ms 40 --copy-ms 66.66666666666667 --backed --stagger --committed 10 --physical --arms drain/path sany+pledge@3/path sany+order@3/path sany+immediate@3/path sanyfull+pledge@3/path sany+reserve@3/path sanyfull+wholecost@3/path
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_traffic.py" traffic33.json > traffic33_audit.json
```

```bash
N=docs/research/loop_reclaim/native
bash "$N/run.sh" "$GPU" 300 "$N/traffic_bench.py" traffic34.json --population 48 --horizon-ms 5000 --seed 122 --length 1024 --initial 8 --hot 2 --cap 8 --pattern fast --warm 12 --repeats 2 --tick-ms 40 --copy-ms 66.66666666666667 --backed --stagger --committed 10 --physical --arms drain/path sany+pledge@3/path sany+order@3/path sany+immediate@3/path sanyfull+pledge@3/path sany+reserve@3/path sanyfull+wholecost@3/path
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_traffic.py" traffic34.json > traffic34_audit.json
```

```bash
N=docs/research/loop_reclaim/native
bash "$N/run.sh" "$GPU" 300 "$N/traffic_bench.py" traffic35.json --population 48 --horizon-ms 6400 --seed 121 --length 1024 --initial 8 --hot 2 --cap 8 --pattern fast --warm 12 --repeats 2 --tick-ms 40 --copy-ms 66.66666666666667 --backed --stagger --committed 10 --physical --arms drain/path sany+pledge@3/path sany+order@3/path sany+immediate@3/path sanyfull+pledge@3/path sany+reserve@3/path sanyfull+wholecost@3/path
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_traffic.py" traffic35.json > traffic35_audit.json
```

```bash
N=docs/research/loop_reclaim/native
bash "$N/run.sh" "$GPU" 300 "$N/traffic_bench.py" traffic36.json --population 48 --horizon-ms 6400 --seed 122 --length 1024 --initial 8 --hot 2 --cap 8 --pattern fast --warm 12 --repeats 2 --tick-ms 40 --copy-ms 66.66666666666667 --backed --stagger --committed 10 --physical --arms drain/path sany+pledge@3/path sany+order@3/path sany+immediate@3/path sanyfull+pledge@3/path sany+reserve@3/path sanyfull+wholecost@3/path
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_traffic.py" traffic36.json > traffic36_audit.json
```

```bash
N=docs/research/loop_reclaim/native
bash "$N/run.sh" "$GPU" 300 "$N/traffic_bench.py" traffic37.json --population 48 --horizon-ms 4000 --seed 121 --length 1024 --initial 8 --hot 2 --cap 8 --pattern fast --warm 12 --repeats 2 --tick-ms 40 --copy-ms 66.66666666666667 --backed --stagger --committed 10 --physical --arms drain/path sany+pledge@3/path sany+order@3/path sany+immediate@3/path sanyfull+pledge@3/path sany+reserve@3/path sanyfull+wholecost@3/path
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_traffic.py" traffic37.json > traffic37_audit.json
```

```bash
N=docs/research/loop_reclaim/native
bash "$N/run.sh" "$GPU" 300 "$N/traffic_bench.py" traffic38.json --population 48 --horizon-ms 4000 --seed 122 --length 1024 --initial 8 --hot 2 --cap 8 --pattern fast --warm 12 --repeats 2 --tick-ms 40 --copy-ms 66.66666666666667 --backed --stagger --committed 10 --physical --arms drain/path sany+pledge@3/path sany+order@3/path sany+immediate@3/path sanyfull+pledge@3/path sany+reserve@3/path sanyfull+wholecost@3/path
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_traffic.py" traffic38.json > traffic38_audit.json
```

已完成到第 k 批时，按实际编号设置 k。由包含原始文件的目录运行以下汇总。

```bash
CUDA_VISIBLE_DEVICES="" python -B "$N/horizon_report.py" . "$k" > horizon_report.json
```

## 第 33 批，每秒 8 条，种子 121

[原始记录](traffic33.json) · [审计](traffic33_audit.json) · [汇总](horizon_report.json) · [逐请求得失](coverage_changes.md)。14 次运行、13216 个计时内输出与原生 R32 贪心参照一致，共 812 次交接。退出后监控查询超时，复查设备空闲通过。

表中达标为两次独立计时的结果。中间组按完整到达区间内的第 9 到 32 条统计。新到量和借用次数按轮取平均，时间单位为 ms，传输量为每轮双向 GB。原有完成只统计六条可抢占的原有请求。所有方法的原有 8 条均达标，所有新到请求后续间隔均未超过 750 ms。

| 方法 | 达标 | 每秒达标 | 中间组达标 | 借用 | 原有完成 | 新到第一项 | 新到第二项 | 新到完成 | 新到 P95 完成 | 传输 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| drain | 43、43 | 6.91 | 23、23 | 0 | 662 | 288 | 334 | 1068 | 1419 | 114.72 |
| order | 45、46 | 7.29 | 23、24 | 0 | 670 | 296 | 342 | 1075 | 1462 | 114.72 |
| pledge | 43、43 | 6.87 | 22、22 | 11 | 720 | 279 | 386 | 1147 | 1776 | 132.88 |
| immediate | 43、42 | 6.74 | 22、21 | 14 | 837 | 337 | 457 | 1231 | 2004 | 137.82 |
| 完整搬运 pledge | 41、41 | 6.36 | 20、20 | 14 | 744 | 350 | 467 | 1254 | 2034 | 196.01 |
| reserve | 43、43 | 6.87 | 22、22 | 10 | 723 | 276 | 380 | 1138 | 1757 | 131.26 |
| 完整搬运 wholecost | 41、41 | 6.38 | 20、20 | 14 | 745 | 347 | 465 | 1250 | 2033 | 196.01 |

pledge 比完整搬运的 wholecost 每秒达标提高 7.62%，传输降低 32.21%。二者实际借用次数不同，字节差异不能都归结为每次借用的压缩。相对更简单的 order，pledge 每秒达标低 5.82%，新到 P95 完成晚 21.45%。借用者的第二项没有出现问题，但多余借用造成其他请求错失首项时限。完整搬运和分段搬运都无法在此输入上超过单独的准入排序。

## 第 34 批，每秒 8 条，种子 122

[原始记录](traffic34.json) · [审计](traffic34_audit.json)。14 次运行、12768 个计时内输出和 950 次交接。进程正常退出后监控查询超时，重新检查 GPU 空闲通过。所有方法原有 8 条均达标。新到用户没有超过 750 ms 的后续停顿。

| 方法 | 达标 | 每秒达标 | 中间组达标 | 借用 | 原有完成 | 新到第一项 | 新到第二项 | 新到完成 | 新到 P95 完成 | 传输 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| drain | 41、41 | 6.78 | 22、22 | 0 | 790 | 302 | 346 | 1048 | 1498 | 114.78 |
| order | 45、45 | 7.44 | 23、23 | 0 | 779 | 292 | 337 | 1038 | 1452 | 114.78 |
| pledge | 45、45 | 7.33 | 23、23 | 19 | 816 | 280 | 411 | 1167 | 1591 | 146.39 |
| immediate | 45、45 | 7.34 | 23、23 | 19 | 814 | 279 | 410 | 1166 | 1589 | 146.39 |
| 完整搬运 pledge | 43、44 | 6.70 | 22、23 | 19 | 830 | 362 | 491 | 1269 | 1855 | 225.49 |
| reserve | 44、45 | 7.23 | 22、23 | 21.5 | 815 | 277 | 420 | 1183 | 1626 | 150.46 |
| 完整搬运 wholecost | 43、43 | 6.73 | 22、22 | 19 | 830 | 360 | 494 | 1271 | 1796 | 225.46 |

同样每轮 19 次借用，pledge 对完整换入 wholecost 少传 35.07%，每秒达标多 8.99%。相比不借用的 order，虽然新到第一项快 4.13%，第二项却慢 22.24%，平均完成慢 12.46%。实际达标的请求集合完全一致。

### 每秒 8 条的两组输入

| 方法 | 达标 / 192 | 全组每秒达标 | 中间组每秒达标 | 新到 P95 完成均值 | 双向 GB |
|---|---:|---:|---:|---:|---:|
| drain | 168 | 6.84 | 6.77 | 1458 | 114.75 |
| order | 181 | 7.36 | 6.99 | 1457 | 114.75 |
| pledge | 176 | 7.10 | 6.77 | 1684 | 139.63 |
| immediate | 175 | 7.03 | 6.69 | 1797 | 142.10 |
| 完整搬运 pledge | 169 | 6.53 | 6.39 | 1944 | 210.75 |
| reserve | 175 | 7.05 | 6.69 | 1692 | 140.86 |
| 完整搬运 wholecost | 168 | 6.55 | 6.32 | 1915 | 210.73 |

96 条不同输入，各自正逆序各一次。pledge 的全组达标速率比完整换入 wholecost 高 8.29%，传输量低 33.74%。它对 drain 的达标速率高 3.70%，中间组持平。相对 order 则全组低 3.61%，中间组低 3.23%，新到 P95 完成慢 15.57%。[60 次借用全都达标](coverage_changes.md)，但它们在 order 也全部达标。接下来用[无借用轨迹](admission_forecast.md)检查能否在动作之前识别多余借用。

## 每秒 6.25 条

[分种子结果及逐请求得失](horizon_tables.md)由 n33 CPU 读取三份汇总生成。生成方式如下，k 与复现命令中相同。

```bash
CUDA_VISIBLE_DEVICES="" python -B "$N/coverage_changes.py" . "$k" > coverage_changes.json
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_forecast.py" . "$k" > admission_forecast.json
CUDA_VISIBLE_DEVICES="" python -B "$N/horizon_tables.py" . "$k" > horizon_tables.md
```

第 35 批与第 33 批使用相同的输入、起始状态和 R32 参照。两轮合计，order 的 48 个 R24 新请求观测全都达标，pledge 借用 10 次向原本就能按时的请求提供首项服务，但其它新到中有两条额外超时。相对 order，新到首项平均从 197 缩到 188 ms，第二项从 239 增至 257 ms。所有方法中间组每秒达标相同，差异在边界。退出后监控重查通过。

第 36 批与第 34 批使用相同输入和参照。除先到先服务达标 88/96 外，其余六种策略都达标 92/96。相对 order，pledge 让新到首项提前 16 ms，平均完成晚 19 ms，新到 P95 完成从 1170 增到 1300 ms。退出后监控重查通过。

两组合并，order 达标 186/192，pledge 为 184/192，完整换入 wholecost 为 182/192。pledge 相比 order 每秒达标低 1.13%，新到 P95 平均增加 8.06%。相比 wholecost，传输少 15.04%，每秒达标高 1.04%。七种策略在中间到达组都是每秒 5.64 条。order 对 106 个 R24 到达观测全部按时，21 次借用没有直接增加受益者。两个预测器在 24 个可见决策点均未误报，无正例可用于检验召回率。

## 每秒 10 条

第 37 批与第 33、35 批输入和参照一致。order 与 pledge 两轮各达标 68/96，drain 仅 35/96，整份搬运 wholecost 为 60/96。pledge 相比 wholecost 每秒达标高 14.97%，相比 order 却低 2.15%。中间组比 order 高 6.25%，但全体没有受益。时限设成 500 和 750 ms 时，是否将更能赶上期限的请求提前对结果影响很大。

与 order 逐个请求匹配，28 次借用全部成功，其中 6 次原本会超时。其它新请求有 6 次由超时转为达标，12 次由达标转为超时，刚好抵消。新到请求首项等待超过 1250 ms 的数量从 18 增至 26，P95 完成从 2402 增至 2624 ms。预估空位和取消预估的 immediate 取得相同达标集合，两者传输相同。只改变准入排序就能取得同样的达标数，不足以证明空位预测本身能提高服务能力。退出后监控重查通过。

第 38 批和第 34、36 批共用输入与参照。两轮中，order 达标 59/96，pledge 为 61/96，取消空位预测的 immediate 为 62/96。三者中间组都是每秒 5.11 条。完整搬运的两种调度均为 58/96，先到先服务仅 19/96，后者的中间组没有用户达标。监控查询在进程成功退出后超时，随后复查通过。

两批合计，pledge 全部 46 次借用都达标。但与 order 相比，仅 9 次改变了借用者的达标状态。其它新到请求有 14 次获益和 21 次受损。总计从 127 增到 129，按时间计算仅高 0.44%，新到 P95 完成晚 6.29%，原有可被抢占组完成晚 8.61%。首项等待超过 1250 ms 的新请求从 38 增至 52。与 wholecost 比，pledge 每秒达标高 11.20%，少传 21.29%。相对原先的 reserve 每秒达标高 30.34%，但轻量的 immediate 达标 130/192，略高于 pledge。

## 三种到达速率的判断

| 速率 | 相对 order 每秒达标 | 相对 order 新到 P95 完成时间 | 相对 wholecost 每秒达标 | 相对 wholecost 传输量 |
|---|---:|---:|---:|---:|
| 6.25 | −1.13% | +8.06% | +1.04% | −15.04% |
| 8 | −3.61% | +15.57% | +8.29% | −33.74% |
| 10 | +0.44% | +6.29% | +11.20% | −21.29% |

分段传输在三档下都优于完整搬运的临时借用，但不能稳定超过同时具备循环进度、可行性和等待年龄信息的非抢占调度。最值得保留的算法问题是，能否找出真正需要临时借用的请求并且避免拖慢被挤出的用户。[新候选](need.md)把第一项是否会迟到和第二项是否有机会按时交付放进同一次决策。这六批的测量均先于新候选，不能视为它的实测结果。

## 复核范围

在 n33 的项目环境中将 LOOP_ROOT 指向含有模型资产、Python 环境和输入数据的工程根目录。在检出的仓库根目录运行以下命令。若原始记录另存于独立目录，把那个目录作为脚本的第一个参数传入。

```bash
bash docs/research/loop_reclaim/native/verify_queues.sh
```

[脚本](verify_queues.sh)关闭 GPU 可见性，运行调度和审计测试，核对第 1–38 批原始事件、逐批的贪心参照、实际换入换出记录、独立统计与各阶段的汇总文件。输出里的 input_fingerprints 按输入指纹去重。即使指纹不同，拼接历史的末尾问题仍可能相同。该脚本不重新推理模型。重跑第 33–38 批 GPU 实验使用 [8fd99e76](https://github.com/BaideBear/LoopSpec_bench/tree/8fd99e76/docs/research/loop_reclaim/native) 的推理脚本和本页列出的运行参数。后续算法只在后续独立批次运行。
