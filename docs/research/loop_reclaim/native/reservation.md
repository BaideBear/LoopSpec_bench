# 让短驻留与下一次完整入场一起决策

[前一轮的反例](window.md) · [调度与空槽估计](traffic_reserve.py) · [设备执行](traffic.py) · [逐步复算](audit_traffic.py) · [比较程序](reserve_report.py)

## 问题

在 25、26 号已知过载场景中，按首项压力选择的 16 次借用都错过了第二项。两次都等原有用户先完成的 drain 在这两个场景始终让 8 条初始请求达标，但 16 条新到流中没有一条全程达标。本实验尝试在保护原有请求的同时，允许一部分新到会话先用末段 KV 交付一项，等另一个请求自然完成后再入场。

## 算法

主候选为 **sany+reserve@3/path**。普通请求一旦完整进入就继续服务至完成。仅在没有空位、没有上一次借用或未完成的换入时尝试下列操作。每次只允许一个槽处于临时借出状态。

1. 选择最早到达、尚未交付、根刚好位于 R24 且预计能赶上首项期限的请求 B。用一次完整复制时间的 36/132 和一个 8 轮步估计这次服务。此处 36 层包含 4 个首尾层和最后 8 × 4 个循环层。尚未到达的请求不可见。
2. 选一个能借出最后一段的原有流 A。本次驻留已交付三项、还剩三项以上、下一项期限有四个计算步加两次完整传输的余量。保护最初两条长流，优先让剩余配额最多的会话借出，留出其它接近完成的会话。
3. 估计下一批空位出现的时间。根完成 d 段、尚需输出 L 项的会话按 L+3−d 个步长估计完成，假设无纠错且之后每步交付一个。对 A 额外加入两步与一次整条复制。已在等待重入的流使用当前根的实际剩余深度，预留从它上次交付开始至 750 ms 的时间。对 B 暂按纠错后回到 R0、还需四步计算做保守估计，期限从当前时刻开始算 750 ms。
4. 将这些期限与最早出现的空位一一配对。先给借出和归还的深层历史各计 36 层。每个配对取空位出现和上一次完整复制结束两者较晚的时间，再加一次完整复制和该流剩余计算。任一估计超过期限，本步就不借用。通过则只换入 B 的最后一段、首尾层和动态状态，交付一个 R32 确认的 token 后立即归还。每个请求只允许首次如此借用。
5. 空位实际出现时，等待已超过 1250 ms 的流优先，接着是等待第二项的流，然后是按当前深度和所需段估计仍赶得上首项的请求，最后是其它流。优先级组内按剩余计算修正期限。没有为未来请求保留空闲物理槽，也没有刻意延迟已经确认的输出。

这是按已知输出上限估计未来占用的启发式策略。预测不会锁定某个具体槽位。多位置同时成熟、纠错、动态短尾和竞争都会带来误差。每次正式入场后都用原生 Huginn 的真实预测，保留固定 32 轮贪心语义。

## 比较方案

选择原先的四组负载复查机制，对应 25–28 号，29、30 号为 1536，31、32 号为 1024。全部都是开发用输入。每个场景正逆序各一次，首项 500 ms、后续任意间隔 750 ms，计时边界与之前一致。首要比较是相同空槽排序但禁止借用的 order，并同时报告 drain。只有超过简单准入策略、保护原有流的同时增加新到达标数，才值得继续。

| 方法 | 判定首次短驻留的方式 | 空槽排序 |
|---|---|---|
| drain | 无 | 到达优先 |
| order | 无 | 与主候选相同 |
| reserve | 预测是否来得及恢复所有借用者 | 等待过长、重入、预计可行、其它 |
| eager | 所有满足基本条件者 | 与主候选相同 |
| blind | 最多一条借用者等待重入 | 与主候选相同 |
| fifo | 同 reserve | 下一项绝对期限 |
| reservefifo | 同 reserve | 到达优先 |
| sanyfull+reserve、sanyfull+eager | 与同名方法使用相同选择规则，但实际搬回全部历史 | 与主候选相同 |
| win、all、slack@2 | 沿用此前普通抢占策略 | 沿用此前策略 |

表中的简称省略了 sany 前缀和 @3/path。完整传输对照沿用分段版本的时间估计，实际时钟反馈仍然会改变决策。多个同时命中的空槽实际立即分发。独立审计检查每次发起的预测与借出资格、归还、传输字节及确认结果。全组同时报告达标数、平均完成、原有请求代价、新到第二项时延和借用者后续表现。

[集群测试](test_traffic.py)覆盖空位不足、一个待恢复流占用唯一的近期空位、计算深度回退到 R0、强制错误猜测与多种到达场景。监控进程在退出时查询超时且确认子进程已经退出的情况下，等 1.2 秒再重新检查设备，避免立即复查时读到前一秒的占用。该等待没有存活的实验进程。查询发生于工作进程仍运行时继续按原逻辑处理。

## 复现命令

在 n33 的项目 Python 环境，从原始记录目录按批次运行，GPU 仅选空闲的一张。执行前设置 LOOP_ROOT 和 GPU。命令保留每批的限时设置。

```bash
N=docs/research/loop_reclaim/native
bash "$N/run.sh" "$GPU" 300 "$N/traffic_bench.py" traffic29.json --seed 117 --length 1536 --initial 8 --hot 2 --cap 8 --pattern burst --warm 12 --repeats 2 --tick-ms 40 --copy-ms 100 --backed --stagger --committed 4 --physical --arms drain/path sany+reserve@3/path sany+order@3/path sany+eager@3/path sany+blind@3/path sanyfull+reserve@3/path sany+fifo@3/path sany+reservefifo@3/path sanyfull+eager@3/path sany+win@3/path sany+all@3/path slack@2/path
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_traffic.py" traffic29.json > traffic29_audit.json
```

```bash
N=docs/research/loop_reclaim/native
bash "$N/run.sh" "$GPU" 300 "$N/traffic_bench.py" traffic30.json --seed 118 --length 1536 --initial 8 --hot 2 --cap 8 --pattern fast --warm 12 --repeats 2 --tick-ms 40 --copy-ms 100 --stagger --committed 4 --physical --arms drain/path sany+reserve@3/path sany+order@3/path sany+eager@3/path sany+blind@3/path sanyfull+reserve@3/path sany+fifo@3/path sany+reservefifo@3/path sanyfull+eager@3/path sany+win@3/path sany+all@3/path slack@2/path
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_traffic.py" traffic30.json > traffic30_audit.json
```

```bash
N=docs/research/loop_reclaim/native
bash "$N/run.sh" "$GPU" 280 "$N/traffic_bench.py" traffic31.json --seed 119 --length 1024 --initial 8 --hot 2 --cap 8 --pattern burst --warm 12 --repeats 2 --tick-ms 40 --copy-ms 66.66666666666667 --backed --stagger --committed 4 --physical --arms drain/path sany+reserve@3/path sany+order@3/path sany+eager@3/path sany+blind@3/path sanyfull+reserve@3/path sany+fifo@3/path sany+reservefifo@3/path sanyfull+eager@3/path sany+win@3/path sany+all@3/path slack@2/path
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_traffic.py" traffic31.json > traffic31_audit.json
```

```bash
N=docs/research/loop_reclaim/native
bash "$N/run.sh" "$GPU" 280 "$N/traffic_bench.py" traffic32.json --seed 120 --length 1024 --initial 8 --hot 2 --cap 8 --pattern fast --warm 12 --repeats 2 --tick-ms 40 --copy-ms 66.66666666666667 --stagger --committed 4 --physical --arms drain/path sany+reserve@3/path sany+order@3/path sany+eager@3/path sany+blind@3/path sanyfull+reserve@3/path sany+fifo@3/path sany+reservefifo@3/path sanyfull+eager@3/path sany+win@3/path sany+all@3/path slack@2/path
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_traffic.py" traffic32.json > traffic32_audit.json
```

## 第 29 批，1536 位置突发

[原始记录](traffic29.json) · [审计](traffic29_audit.json) · [全体请求结果](reserve_report.json) · [重建预算](inspect_reservation.py) · [每次借用后的交付](reservation_audit.json)。24 次运行、11808 个计时内输出、753 次交接。原始输入与参照等同于 25 号。退出时监控查询超时，实验进程已成功退出，重新检查通过且设备已释放。

时间按每条会话从请求继续生成的时刻算起，单位为 ms。原有完成仅统计可抢占的 6 条。原有达标包括 2 条保护流，和 16 条新到分别按两次取均值。传输是双向 GB。达标列给出独立两轮的全组达标数。

| 方法 | 原有达标 | 新到达标 | 原有完成 | 新到首项 | 新到第二项 | 全组完成 | 传输 | 达标 | 每秒达标 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| drain | 8 | 0 | 936 | 1387 | 1448 | 1888 | 68.71 | 8、8 | 2.32 |
| order | 8 | 3 | 935 | 1409 | 1471 | 1901 | 68.71 | 11、11 | 3.10 |
| reserve | 8 | 5 | 1043 | 1232 | 1535 | 1974 | 83.50 | 13、13 | 3.66 |
| eager | 8 | 4 | 1081 | 1166 | 1583 | 2040 | 85.96 | 12、12 | 3.33 |
| blind | 8 | 4 | 973 | 1363 | 1555 | 1982 | 78.47 | 12、12 | 3.39 |
| sanyfull+reserve | 8 | 4.5 | 1059 | 1323 | 1549 | 1993 | 112.15 | 12、13 | 3.49 |
| fifo | 8 | 0 | 995 | 1082 | 1508 | 1953 | 76.06 | 8、8 | 2.30 |
| reservefifo | 8 | 2 | 998 | 1316 | 1491 | 1934 | 76.06 | 10、10 | 2.87 |
| win | 4 | 1 | 2416 | 524 | 712 | 2622 | 184.05 | 5、5 | 1.27 |

两轮共 12 次借用，10 次成功全程交付，另 2 次第二项间隔超时。eager 中按当时队列复算，14 次借用中 6 次会通过预测，全部达标。其余 8 次仅 2 次达标。该复算只标出原轨迹上的相关性，不能推断拒绝后会做同样的排队选择。

相对 drain 多达标的 5 条中，仅改变排队顺序的 order 就能多达标 3 条。reserve 在 order 上再多两条，却增加传输，并让原有可抢占组平均晚 108 ms 完成。新到组中 9/16 更早完成，最不利的一条平均多等 1535 ms。全体 P95 完成从 2942 增至 2971 ms。完整搬运的 reserve 只少达标半条，但平均每轮多传约 29 GB。105 组时限中 reserve 有 79 组高于 order，只有 41 组高于完整搬运对照。证据支持保留分段机制作为候选，不能证明它在所有时限下更好。

## 第 30 批，1536 位置快速到达

[原始记录](traffic30.json) · [审计](traffic30_audit.json)。24 次运行、12000 个计时内输出、710 次交接，输入和参照与 26 号一致。监控在进程成功退出时出现查询超时，随后重新检查设备空闲通过。

| 方法 | 原有达标 | 新到达标 | 原有完成 | 新到首项 | 新到第二项 | 全组完成 | 传输 | 达标 | 每秒达标 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| drain | 8 | 0 | 972 | 1460 | 1526 | 1936 | 68.73 | 8、8 | 2.28 |
| order | 8 | 2 | 969 | 1421 | 1484 | 1909 | 68.73 | 10、10 | 2.80 |
| reserve | 8 | 4 | 1098 | 1359 | 1639 | 2031 | 86.75 | 12、12 | 3.17 |
| eager | 8 | 4 | 1083 | 1385 | 1609 | 2010 | 86.71 | 12、12 | 3.26 |
| blind | 8 | 2 | 987 | 1433 | 1535 | 1957 | 74.71 | 10、10 | 2.74 |
| sanyfull+reserve | 8 | 4 | 1088 | 1472 | 1618 | 2025 | 111.95 | 12、12 | 3.24 |
| fifo | 8 | 0 | 1080 | 1090 | 1644 | 2043 | 83.12 | 8、8 | 2.30 |
| reservefifo | 8 | 2 | 1077 | 1373 | 1621 | 2020 | 83.12 | 10、10 | 2.71 |
| win | 2 | 3 | 3184 | 545 | 1194 | 2655 | 195.22 | 5、5 | 1.27 |

reserve 两次共 10 次借用，8 次全程达标，2 次第二项超时。本批 eager 中推算无法通过预算的 6 次借用却都能达标，预测自身有误差。reserve 与完整换入和 eager 的两轮达标数一样，排空稍慢。

### 1536 位置合并

reserve 达标 50/96，order 42/96，drain 32/96。全部方法中的这三种初始会话都达到 32/32。对 order，reserve 每秒达标提高 15.43%，代价是多传 23.87%，可抢占组平均完成晚 12.42%，全组平均完成晚 5.13%，每轮 P95 完成的均值增加 3.15%。对 sanyfull+reserve，reserve 的平均传输从 112.05 降至 85.12 GB，少 24.03%，达标条数仅多一个，达标速率高 1.32%。尚无法从这两批证明按段传输有显著独立的达标收益。

### 两个预测通过却超时的例子

29 号第一轮的 23 号请求在 1154 ms 完成第一项。随后在 1195 ms 调回先前借用的 14 号，1397 ms 时优先恢复 9 号，此时 9 号已等待 1280 ms。23 号距离第二项期限还有约 506 ms。接下来的空槽又给了多条等待超过 1250 ms 的请求，23 号到 2567 ms 才再次调入。30 号第一轮的 21 号会话在 1099 ms 交付第一项。1549 ms 出现两个空位，但 10、11 号已等了约 1500 ms，按防止过长等待的规则先恢复它们。21 号最终到 2759 ms 才再次调入。

预测预算把最早空槽分配给等待第二项的会话，实际排序却允许超龄请求优先，两处规则不一致。后续应实测优先兑现已经发出的借用，同时在长等待请求存在时停止发放新的借用。还要检查是否因此进一步拖慢这些长等待用户。

## 第 31 批，1024 位置突发

[原始记录](traffic31.json) · [审计](traffic31_audit.json)。24 次运行、11232 个计时内输出、778 次交接，输入和参照与 27 号一致。退出后监控重查确认设备已释放。

| 方法 | 原有达标 | 新到达标 | 原有完成 | 新到首项 | 新到第二项 | 全组完成 | 传输 | 达标 | 每秒达标 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| drain | 8 | 1 | 606 | 993 | 1045 | 1475 | 45.91 | 9、9 | 3.04 |
| order | 8 | 4.5 | 697 | 1103 | 1157 | 1579 | 45.91 | 12、13 | 4.08 |
| reserve | 8 | 6.5 | 713 | 1053 | 1196 | 1608 | 55.76 | 14、15 | 4.48 |
| eager | 8 | 7 | 678 | 1019 | 1161 | 1573 | 55.76 | 15、15 | 4.68 |
| blind | 8 | 6 | 645 | 992 | 1095 | 1526 | 54.13 | 14、14 | 4.48 |
| sanyfull+reserve | 8 | 7 | 691 | 1007 | 1140 | 1568 | 74.86 | 15、15 | 4.89 |
| fifo | 8 | 2 | 677 | 699 | 1099 | 1526 | 52.47 | 10、10 | 3.28 |
| reservefifo | 8 | 3 | 677 | 905 | 1116 | 1536 | 52.47 | 11、11 | 3.58 |
| win | 3 | 4 | 1975 | 331 | 538 | 2091 | 136.01 | 7、7 | 2.12 |

reserve 两轮共借用 12 次，仅有一次首项超时，全部第二项间隔达标。eager 做了相同的 12 次借用，全部达标。此批可见的决策里，空槽预测没有拒绝任何一次借用。完整换入对照只借了 10 次，却在最终达标数、平均完成和每秒达标上都优于分段换入。相对 order，reserve 在 105 组时限上每秒达标都更高，但它让一条新到会话平均晚约 1148 ms 才完成。即使所有借用者都能按时继续，也要考察没有借到槽位的用户。
