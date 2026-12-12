# 长上下文会不会放大分段恢复的价值

在 [8 槽短上下文](fairness.md)里，主机和设备之间少搬动历史的收益能够直接测到。对服务质量的影响还取决于普通调度的抢占参数和负载。本阶段检验一件事。随着每次恢复需要传输的长历史翻倍，部分换入能否在相同 SLO 下稳定多完成请求。

## 运行前固定的设置

复用 21、22 号的两套到达和配额，将每个会话的长历史从 768 个位置扩到 1536 个位置。先检查每条新历史的最后 768 个位置、下一输入和末尾题目与原始输入一致。因为条件文本加长，生成轨迹、预热后的在途状态和草稿接受率也会改变。只能在同一批长上下文内比较各方法，跨长度变化包含模型行为变化。

- Huginn-3.5B BF16，32 轮贪心确认。每批 24 条，初始 8 条，保护 2 条，8 槽 32 行图。保留相同的四条仅确认历史、检查点步数以及 12–40 的后续输出配额。到达至首项不超过 500 ms，所有相邻间隔不超过 750 ms，仍统计每秒达标请求和每条流的完成时延。
- 每个长历史的传输预算从 50 线性放大到 100 ms，计算步预算仍为 40 ms，所有方法共用。每种方法和 q 沿用之前的清单，分别按正逆序测一次。主对照固定为 slack@2，同时披露同 q 的 slack@3、urgent@3、此前短上下文下有时更快的 urgent@4。单次长度外推不代表长上下文上充分调参的结果。
- 比较 sany+cap@3 与只限次数、只限尾部、无限制、相同短驻留但全历史传输四个对照。若仅比搬运全部历史的短驻留强，无法支撑服务收益。若所有方法普遍超时，直接报告过载，并分别列出第一次与后续超时和排空时长。避免用小分母下的相对比例突出优势。
- 增长的是模型实际使用的历史。没有占位张量、空跑等待、限速传输或人为插入的延时。计时不含构建最初的主机快照或预填充。

[核对输入后缀](check_suffix.py) · [已核对的题目与哈希](suffix_manifest.json)。n33 CPU 已重新构造所有输入，核对了原始 768 个位置、下一输入 token、来源题目顺序和原始记录的哈希。

```bash
N=docs/research/loop_reclaim/native
bash "$N/run.sh" "$GPU" 300 "$N/traffic_bench.py" traffic23.json --seed 117 --length 1536 --initial 8 --hot 2 --cap 8 --pattern burst --warm 12 --repeats 2 --tick-ms 40 --copy-ms 100 --backed --stagger --committed 4 --physical --arms urgent@3/path slack@2/path sany@3/path sany+cap@3/path slack@3/path sany+once@3/path sany+tail@3/path sanyfull+cap@3/path urgent@4/path sany@4/path
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_traffic.py" traffic23.json > traffic23_audit.json
```

```bash
N=docs/research/loop_reclaim/native
bash "$N/run.sh" "$GPU" 300 "$N/traffic_bench.py" traffic24.json --seed 118 --length 1536 --initial 8 --hot 2 --cap 8 --pattern fast --warm 12 --repeats 2 --tick-ms 40 --copy-ms 100 --stagger --committed 4 --physical --arms urgent@3/path slack@2/path sany@3/path sany+cap@3/path slack@3/path sany+once@3/path sany+tail@3/path sanyfull+cap@3/path urgent@4/path sany@4/path
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_traffic.py" traffic24.json > traffic24_audit.json
```

## 首项等待的分解

[复算程序](pressure_report.py)从每条新到请求的事件中定位首次调入决策和对应的复制完成时间。设根已完成 d 个 8 轮段。首个确认至少需要剩余的 4−d 段以及短尾。当前运行器把首尾层和短尾一起换入，所以统计首次换入中这些部分与所需循环段全部就绪的最晚时间。首项等待从预定到达开始，包含轮询、等待槽位、主机与设备之间复制、执行与主机确认。主机与设备的时钟以每轮开始为共同起点，对齐有轻微开销。

对超过 500 ms 才拿到首项的新到会话，统计时限到达时所处阶段。三个阶段分别为尚未分配槽位、已经分配但所需数据未就绪、上述数据均已就绪却未交付。计算可能和复制重叠，这个分解记录检查点，无法直接换算出各组件耗时。首次等待、相邻间隔可能同时超时，复算时以请求为单位去重。

另外统计每个新到请求第一次恢复时，从当前深度到 R32 要用的长历史及首尾层字节量。4 个首尾层加每个剩余段 32 层。该值不含短尾、借出者的回传、第二项及后续读写。它描述单独推进根位置的历史需求，不能直接从总传输量中减去。
