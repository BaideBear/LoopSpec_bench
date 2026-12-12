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

## 新输入验证

验证前已把方法、参数和选择规则推送到 [05c0e337](https://github.com/BaideBear/LoopSpec_bench/tree/05c0e337/docs/research/loop_reclaim/native)。[逐个请求与阈值复核](heldout_audit.py)在每条请求内先对两次时延取均值，再与预选基线比较。每组时限的速率用该组两次达标总数除以两次总耗时。[审计结果](heldout_summary.json)还列出每组时限内测得的其它所有方法中最高速率，包含同一方法的不同 q 和实验性消融。这种事后择优给出强参照，无法当作预先固定的线上策略。

### 19 号，种子 117 突发到达

[原始记录](traffic19.json) · [逐次审计](traffic19_audit.json)。20 次运行、9840 个计时内输出、1437 次交接。原有组仅指 6 条可抢占请求，新到组固定 16 条，时间为 ms，传输量为双向十进制 GB。末两列涵盖全部 24 条。

| 方法 | 原有完成 | 新到第二项 | 新到完成 | 全体平均完成 | 传输 GB | 两次达标数 | 每秒达标 |
|---|---:|---:|---:|---:|---:|---:|---:|
| slack@2 | 2231 | 288 | 2411 | 2296 | 154.24 | 22、22 | 6.43 |
| urgent@3 | 1861 | 385 | 2470 | 2243 | 149.94 | 24、24 | 7.11 |
| slack@3 | 2208 | 290 | 2465 | 2327 | 161.02 | 22、22 | 6.62 |
| sany@3 | 2445 | 299 | 2210 | 2215 | 118.03 | 19、19 | 5.60 |
| sany+once@3 | 2322 | 300 | 2218 | 2189 | 115.46 | 19、19 | 5.69 |
| sany+tail@3 | 2195 | 298 | 2217 | 2157 | 122.17 | 24、24 | 7.29 |
| sany+cap@3 | 2121 | 298 | 2242 | 2156 | 124.48 | 24、24 | 7.17 |
| sanyfull+cap@3 | 2079 | 314 | 2307 | 2189 | 145.21 | 5、8 | 1.95 |
| urgent@4 | 1825 | 404 | 2346 | 2151 | 136.70 | 24、24 | 7.33 |
| sany@4 | 2595 | 318 | 2299 | 2312 | 122.94 | 24、24 | 7.40 |

相对预选 slack@2，sany+cap@3 达标速率高 11.50%，平均完成早 6.11%，传输少 19.30%。原有组 4/6 更早完成，均值提前 109 ms，最不利者晚 180 ms。新到组 11/16 更早完成，但第二项均值慢 10 ms。固定 q=3，仅限制借用次数没有多交付达标请求，限制尾部短驻留能从 19 提到 24，再加次数上限有利于原有组完成时间。普通 urgent@4 达标速率高于组合策略，且原有组完成更早，新到第二项则慢约 106 ms。105 组时限中组合策略高于预选基线 84 组，没有一组高于各自的事后最佳对照。

```bash
N=docs/research/loop_reclaim/native
bash "$N/run.sh" "$GPU" 260 "$N/traffic_bench.py" traffic19.json --seed 117 --length 768 --initial 8 --hot 2 --cap 8 --pattern burst --warm 12 --repeats 2 --tick-ms 40 --copy-ms 50 --backed --stagger --committed 4 --arms urgent@3/path slack@2/path sany@3/path sany+cap@3/path slack@3/path sany+once@3/path sany+tail@3/path sanyfull+cap@3/path urgent@4/path sany@4/path
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_traffic.py" traffic19.json > traffic19_audit.json
```

### 20 号，种子 118 快速到达

[原始记录](traffic20.json) · [逐次审计](traffic20_audit.json)。20 次运行、10000 个计时内输出、1454 次交接。原有会话首次换出要保存历史。

| 方法 | 原有完成 | 新到第二项 | 新到完成 | 全体平均完成 | 传输 GB | 两次达标数 | 每秒达标 |
|---|---:|---:|---:|---:|---:|---:|---:|
| slack@2 | 2539 | 367 | 2486 | 2422 | 166.22 | 24、24 | 7.21 |
| urgent@3 | 2231 | 425 | 2524 | 2370 | 159.55 | 22、20 | 6.35 |
| slack@3 | 2444 | 367 | 2451 | 2376 | 162.82 | 24、24 | 7.26 |
| sany@3 | 2441 | 364 | 2567 | 2451 | 141.02 | 23、23 | 6.71 |
| sany+once@3 | 2419 | 364 | 2510 | 2408 | 141.92 | 23、23 | 6.93 |
| sany+tail@3 | 2510 | 364 | 2269 | 2270 | 132.72 | 24、23 | 7.10 |
| sany+cap@3 | 2430 | 364 | 2299 | 2270 | 131.90 | 23、23 | 7.02 |
| sanyfull+cap@3 | 2468 | 388 | 2334 | 2303 | 160.48 | 5、5 | 1.49 |
| urgent@4 | 2266 | 438 | 2469 | 2343 | 157.48 | 21、14 | 5.21 |
| sany@4 | 2422 | 365 | 2493 | 2397 | 139.49 | 23、23 | 6.99 |

相对 slack@2，sany+cap@3 传输少 20.65%，平均完成早 6.31%，原有组的 4/6、新到组的 13/16 更早完成，最慢的相对变化分别为多等 73、358 ms。原有组虽然平均提前 110 ms 完成，组内平均 token 交付时间却晚了 7.78%。每轮有一条原有会话未达标，最差相邻间隔均值 756 ms，预选整请求策略每轮都达标，组合策略达标速率低 2.63%。105 组时限内分别有 90 组超过预选基线、30 组超过事后最佳对照。时限扫描共享交付记录，不代表 105 次独立实验。两批留出输入均支持减传输与降低平均完成时间，固定时限下的收益有正有负。

```bash
N=docs/research/loop_reclaim/native
bash "$N/run.sh" "$GPU" 260 "$N/traffic_bench.py" traffic20.json --seed 118 --length 768 --initial 8 --hot 2 --cap 8 --pattern fast --warm 12 --repeats 2 --tick-ms 40 --copy-ms 50 --stagger --committed 4 --arms urgent@3/path slack@2/path sany@3/path sany+cap@3/path slack@3/path sany+once@3/path sany+tail@3/path sanyfull+cap@3/path urgent@4/path sany@4/path
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_traffic.py" traffic20.json > traffic20_audit.json
```

## 把调度上限落实到物理缓存

[执行器](document_engine.py) · [入口](traffic_bench.py) · [形状和参照核对](capacity_report.py)。19、20 号旧版数据可用 [7fdc685a](https://github.com/BaideBear/LoopSpec_bench/tree/7fdc685a/docs/research/loop_reclaim/native) 的执行器重跑。旧版的 12 个前缀槽只允许调度 8 个，循环图仍处理 48 行。加入 `--physical` 后只分配 8 个前缀槽，按三批而非两批准备用于恢复的 24 份主机快照。图缩至 32 行，短尾另有一个用于填充的虚槽。每个真实槽包含 132 层位置、每层 768 个前缀 token，每个位置的键和值各占 55 × 96 个 BF16 数。审计脚本从这些维度计算应有的字节数，与池中实际分配的张量核对。另记 PyTorch 已分配峰值，包含准备与参照阶段。

两次验证沿用 19、20 号输入和方法清单，固定相同 q、触发预算和生成配额。形状可能改变 BF16 舍入，逐请求比较保存点、初始投机进度及实际用到的 R32 参照位置。每个形状内的所有策略必须与各自的参照逐项一致。改变图大小与缓存数量同时发生，两个形状之间的时间差不能归因于分段借用。此处没有人为占满显存，池大小由配置决定，主机仍保留快照。

### 留出集的重叠

输入来自 GSM8K、MATH-500 和 HumanEval。将同类问题拼接后从末尾截取定长历史，末尾是本次要续写的问题。19、20 号共 48 条完整输入的哈希互不相同，且没有出现在 01–18 号中。末尾题目有重复，两批各 24 道，其中 3 道重合，且分别有 5 道与 1 道在调优集作过末尾问题。这里验证了新上下文和新到达轨迹，不能据此主张能泛化到未见任务或独立用户。21、22 号有意重复这两批输入。

### 21 号，8 槽突发到达

[原始记录](traffic21.json) · [逐次审计](traffic21_audit.json) · [与 19 号的交叉比对](capacity_report.json)。20 次运行、9840 个计时内输出、1378 次交接。所有请求起点一致，包括已确认前缀在内的 578 个 R32 位置无差异。长历史池实际占用 17.128 GB，短尾含填充占 1.606 GB。实测分配峰值从 44.370 变为 35.151 GB，所有方法共享同一池。

| 方法 | 原有完成 | 新到第二项 | 新到完成 | 全体平均完成 | 传输 GB | 两次达标数 | 每秒达标 |
|---|---:|---:|---:|---:|---:|---:|---:|
| slack@2 | 1963 | 328 | 2356 | 2191 | 145.38 | 24、24 | 7.27 |
| urgent@3 | 1736 | 392 | 2420 | 2176 | 143.28 | 24、24 | 7.53 |
| slack@3 | 2112 | 328 | 2382 | 2245 | 149.93 | 24、24 | 7.08 |
| sany@3 | 2282 | 311 | 2203 | 2167 | 117.97 | 24、24 | 7.38 |
| sany+cap@3 | 1960 | 332 | 2169 | 2065 | 116.59 | 24、24 | 7.44 |
| sanyfull+cap@3 | 2001 | 347 | 2222 | 2111 | 141.93 | 14、15 | 4.42 |
| urgent@4 | 1819 | 395 | 2326 | 2135 | 138.99 | 24、24 | 7.56 |

sany+cap@3 与 slack@2 在两次中均达标 24 条。组合策略平均完成早 5.74%，传输少 19.81%，排空早 2.34%，每秒达标多 2.40%。新到组中 14/16 更早完成，原有组仅 3/6 更早完成，原有组均值几乎相同，其中一条平均晚 429 ms，原有组平均 token 交付晚 5.06%。组合策略在 105 组时限下都超过预选基线，仅 5 组超过事后最佳对照。普通 urgent@4 在主时限下依旧更快排空，但比组合策略平均更晚完成，第二项交付也更晚。必须分开报告排空时间、请求平均与单流代价。

```bash
N=docs/research/loop_reclaim/native
bash "$N/run.sh" "$GPU" 270 "$N/traffic_bench.py" traffic21.json --seed 117 --length 768 --initial 8 --hot 2 --cap 8 --pattern burst --warm 12 --repeats 2 --tick-ms 40 --copy-ms 50 --backed --stagger --committed 4 --physical --arms urgent@3/path slack@2/path sany@3/path sany+cap@3/path slack@3/path sany+once@3/path sany+tail@3/path sanyfull+cap@3/path urgent@4/path sany@4/path
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_traffic.py" traffic21.json > traffic21_audit.json
```

### 22 号，8 槽快速到达

[原始记录](traffic22.json) · [逐次审计](traffic22_audit.json)。20 次运行、10000 个计时内输出、1460 次交接。起始状态与 20 号完全相同，601 个 R32 位置无差异，分配峰值从 44.403 变为 35.165 GB。

| 方法 | 原有完成 | 新到第二项 | 新到完成 | 全体平均完成 | 传输 GB | 两次达标数 | 每秒达标 |
|---|---:|---:|---:|---:|---:|---:|---:|
| slack@2 | 2373 | 363 | 2449 | 2354 | 162.89 | 24、24 | 7.19 |
| urgent@3 | 2212 | 437 | 2446 | 2313 | 157.38 | 22、22 | 6.55 |
| slack@3 | 2313 | 363 | 2462 | 2348 | 161.74 | 24、24 | 7.17 |
| sany@3 | 2601 | 380 | 2400 | 2384 | 137.23 | 24、7 | 4.57 |
| sany+cap@3 | 2528 | 361 | 2362 | 2334 | 143.61 | 24、24 | 7.30 |
| sany+tail@3 | 2527 | 361 | 2307 | 2297 | 136.62 | 24、24 | 7.32 |
| sanyfull+cap@3 | 2544 | 394 | 2484 | 2420 | 167.33 | 4、4 | 1.20 |
| urgent@4 | 2128 | 427 | 2435 | 2284 | 154.06 | 19、19 | 5.74 |

相对 slack@2，sany+cap@3 的传输少 11.84%，平均完成仅早 0.87%，达标速率高 1.46%。新到组 8/16 更早完成，原有组 4/6 更早完成，但原有组最不利的请求晚 618 ms，平均完成晚 155 ms，平均 token 交付晚 12.60%。组合策略在 105 组时限中高于预选基线 93 组，没有一组高于事后最强对照。无限制的 sany@3 两轮达标数从 24 掉到 7，仍计入汇总。

```bash
N=docs/research/loop_reclaim/native
bash "$N/run.sh" "$GPU" 270 "$N/traffic_bench.py" traffic22.json --seed 118 --length 768 --initial 8 --hot 2 --cap 8 --pattern fast --warm 12 --repeats 2 --tick-ms 40 --copy-ms 50 --stagger --committed 4 --physical --arms urgent@3/path slack@2/path sany@3/path sany+cap@3/path slack@3/path sany+once@3/path sany+tail@3/path sanyfull+cap@3/path urgent@4/path sany@4/path
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_traffic.py" traffic22.json > traffic22_audit.json
```

## 两种物理配置分别汇总

[全量复核程序](audit_study.py) · [合并指标与输入重叠](study_summary.json)。在每种形状内部累计两批、每批正逆序两次。96 次请求来自相同 48 条完整输入各测两次。只在两批上复测，无法对独立生产轨迹的总体效果估计置信区间。

| 分配槽数 | 方法 | 达标 | 每秒达标 | 平均完成 ms | 原有完成 ms | 每轮传输 GB |
|---|---|---:|---:|---:|---:|---:|
| 12 | slack@2 | 92/96 | 6.81 | 2359 | 2385 | 160.23 |
| 12 | sany+cap@3 | 94/96 | 7.10 | 2213 | 2276 | 128.19 |
| 8 | slack@2 | 96/96 | 7.23 | 2272 | 2168 | 154.14 |
| 8 | sany+cap@3 | 96/96 | 7.37 | 2199 | 2244 | 130.10 |

用 8 个真实槽位时，分段恢复减少 15.60% 传输和 3.22% 平均完成时间，达标速率高 1.93%，全部来自更快排空。可抢占原有组平均完成反而晚 3.51%，组内 token 平均交付晚 9.16%。这限定了当前主张。分段借用能让调度器少传数据，是否改善每个用户的流式体验仍未解决。仅做一次交付却搬回全部历史的 sanyfull+cap@3 达标 37/96，验证分段对这个动作本身的价值。它不能替代已调优的整请求基线。

在 n33 上从存有原始记录及汇总的目录复核，D 指向分支中的 native 源码目录，使用项目 Python 环境。审计时关闭 CUDA 可见性。

```bash
export CUDA_VISIBLE_DEVICES=""
python -B "$D/test_traffic.py"
python -B "$D/fairness_report.py" . 20 | cmp - fairness_report.json
python -B "$D/capacity_report.py" . 22 | cmp - capacity_report.json
python -B "$D/heldout_audit.py" . 22 | cmp - heldout_summary.json
python -B "$D/audit_study.py" . | cmp - study_summary.json
```
