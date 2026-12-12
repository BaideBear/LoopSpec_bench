# 调优抢占粒度与限制重复借用

[上一阶段的公平性反例](continuation.md#原有会话的代价) · [调度](traffic.py) · [交接审计](audit_traffic.py) · [集群测试](test_traffic.py)

上一阶段允许已交付过若干项的会话短暂使用另一个槽位的最后一段长历史。R24 位置在 R32 完成后可交付一项，较浅的后继要等再次入场。此前两批新输入中，6 条可抢占的原有会话完成时间均值分别增加约 449 和 276 ms。在 15 号第一轮记录中，ID 2 收到第 9 项后发生两次短驻留和两次完整恢复，四段离开设备的时间合计约 1791 ms。仅限制最长相邻间隔无法控制整体完成时间。

## 定义与事先固定的选择方法

每次普通驻留至少交付 q 个 token 才可成为被抢占方，剩余不超过两个的会话继续跑完。短驻留请求也必须在本计时区间累计交付至少 q 个 token，根已在 R24，剩余至少三个。短驻留只交付一项，接着归还或继续服务另一位。对每个请求统计主动短驻留次数，不把作为原持有者暂时借出槽计为一次短驻留。q 从 2、3、4、5、6 选择，标签如 `urgent@3/path`。所有方法共享到达时钟和每一步的抢占触发预算，使用相同的按依赖恢复顺序。一个调度步走 8 轮，始终到 R32 后才交付。

| 方法 | 等待排序 | 短驻留 |
|---|---|---|
| urgent | 下一项绝对期限 | 关闭 |
| slack | 期限减去当前根还差的额外计算时间 | 关闭 |
| sany | 同 slack | 只加载最后一段长历史和必要状态，允许重复 |
| sany+cap | 同 slack | 同一请求最多一次，剩余配额不超过 2q 时必须完整恢复 |

所有方法在原有 115、116 两个种子上分别以五档 q 运行，正、反序各一次。旧输入现用作调优集。每种方法跨两种负载固定一个 q，先按四次累计达标请求数除以累计秒数最大化，平局时依次选可抢占的原有组完成时间更低、传输更少、q 更小者。再从 urgent 和 slack 中按同一规则选一个整请求基线。候选限制策略也用同样的调优预算。保留未限制的 sany 及用同一个 q 的单因素对照。选择完后用新种子 117、118，分别测试突发且有备份与快速指数到达且初次抢占需保存历史。不会根据这两份结果重选 q。

主指标仍为首项等待不超过 500 ms 且之后每个相邻间隔不超过 750 ms 的完成请求数除以从零到排空的秒数。另看 6 条可抢占的原有会话平均完成、平均 token 交付、16 条新到第二项与完成、全体平均完成和传输量。时间从每条会话的继续生成请求到达时算起。每条会话在之前实际运行了 4 至 12 步，4 条新到仅保存已确认历史。主机传输和输出确认计时，初始快照建立及预填充在计时外，逻辑槽上限为 8。这里只比较有限队列。

## 第一批调优

[17 号事件](traffic17.json) · [审计](traffic17_audit.json) · [联合选择脚本](fairness_report.py)。种子 115，突发到达。40 次运行、18560 个计时内输出、2430 次交接。输入、到达、停止步、裁剪前后状态、生成配额和参照逐一与 15 号核对。下表为每秒按时完成的请求数，按同一参数的两次累计完成数和累计时间计算。

| 方法 | q=2 | q=3 | q=4 | q=5 | q=6 |
|---|---:|---:|---:|---:|---:|
| urgent | 7.18 | 6.83 | 4.37 | 1.90 | 2.02 |
| slack | 7.30 | 7.15 | 3.46 | 2.25 | 1.33 |
| sany | 7.57 | 7.57 | 7.56 | 3.22 | 2.24 |
| sany+cap | 7.66 | 7.39 | 7.50 | 2.14 | 2.02 |

这一批 q=2 的 slack 两次达标 22 和 23 条，sany+cap 两次各 24 条。q=2 的 sany 每轮有 4 次重复借用，限制后为 0，可抢占的原有会话平均完成从 2212 降至 2110 ms，仍慢于 slack 的 2004 ms 和 urgent 的 1829 ms。单个阈值容易受整批时钟波动影响，urgent@4 在本批是最先及最后执行的配置，分别只有 9、18 条达标。15 号曾观察到两次各 18 条，保留全部实测结果。调参后普通整请求换入明显更有竞争力，不沿用固定 q=4 得出的相对增幅。

```bash
N=docs/research/loop_reclaim/native
bash "$N/run.sh" "$GPU" 295 "$N/traffic_bench.py" traffic17.json --seed 115 --length 768 --initial 8 --hot 2 --cap 8 --pattern burst --warm 12 --repeats 2 --tick-ms 40 --copy-ms 50 --backed --stagger --committed 4 --arms urgent@4/path slack@4/path sany@4/path sany+cap@4/path slack@2/path sany@2/path sany+cap@2/path urgent@2/path sany@6/path sany+cap@6/path urgent@6/path slack@6/path sany+cap@3/path urgent@3/path slack@3/path sany@3/path urgent@5/path slack@5/path sany@5/path sany+cap@5/path
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_traffic.py" traffic17.json > traffic17_audit.json
```

## 联合选参

[18 号事件](traffic18.json) · [审计](traffic18_audit.json) · [含全部参数与重复的汇总](fairness_report.json)。种子 116，与 16 号输入条件一致。17–18 合计 80 次运行、37280 个输出、4878 次交接。每个单元格的分母包含这两批共四次运行的耗时。

| 方法 | q=2 | q=3 | q=4 | q=5 | q=6 | 选定 q |
|---|---:|---:|---:|---:|---:|---:|
| urgent | 7.15 | 7.18 | 5.80 | 3.73 | 2.02 | 3 |
| slack | 7.40 | 7.28 | 5.54 | 3.87 | 1.93 | 2 |
| sany | 7.44 | 7.49 | 7.30 | 4.17 | 3.53 | 3 |
| sany+cap | 7.38 | 7.47 | 7.06 | 2.66 | 2.44 | 3 |

选定 slack@2 作为整请求基线，sany@3 与 sany+cap@3 分别是未限制、受限制的候选。在相同 q=3 下加入限制，可抢占组完成均值从 2144 降至 1900 ms，整组达标速率从 7.49 变为 7.47。此时可抢占组仍慢于 slack@2 的 1857 ms。调优集上大量原先相对固定 4 项的差距可以用简单整请求调参消除。

验证组的方法清单由 [选参脚本](fairness_report.py) 的 plan 函数根据 17、18 的结果直接生成。一次借用限制和临近尾部的限制单独开启分别记成 +once、+tail。sanyfull+cap 与 sany+cap 有相同的资格检查和暂时驻留期，但每次都把长历史完整搬过来。

```bash
N=docs/research/loop_reclaim/native
bash "$N/run.sh" "$GPU" 295 "$N/traffic_bench.py" traffic18.json --seed 116 --length 768 --initial 8 --hot 2 --cap 8 --pattern fast --warm 12 --repeats 2 --tick-ms 40 --copy-ms 50 --stagger --committed 4 --arms urgent@4/path slack@4/path sany@4/path sany+cap@4/path slack@2/path sany@2/path sany+cap@2/path urgent@2/path sany@6/path sany+cap@6/path urgent@6/path slack@6/path sany+cap@3/path urgent@3/path slack@3/path sany@3/path urgent@5/path slack@5/path sany@5/path sany+cap@5/path
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_traffic.py" traffic18.json > traffic18_audit.json
```
