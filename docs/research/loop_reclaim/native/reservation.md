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
