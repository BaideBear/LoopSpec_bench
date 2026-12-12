# 连续交付能否消除借用后的第二项停顿

[上一阶段](traffic.md)的单段借用把 10 号负载的达标请求数从 22 提到 24，但新到请求的第二项比完整恢复平均晚了 537 ms。这一阶段把第一、二、三项的总等待放在一起看，再检查每个请求的最长停顿、平均完成及双向传输。

## 规则与对照

所有方法沿用 [时钟、基线和资源边界](traffic.md#实验问题与边界)。在 Huginn-3.5B BF16 上，每步执行 8 轮循环，输出经过 32 轮贪心确认。使用已经生成过若干项的会话，计入到达后的等待、实际传输、计算和 CPU 确认。每次 24 个请求，初始驻留 8 个，前两个受保护。固定图有 12 槽，限制只能访问前 8 槽。交接时可以继续使用原请求没有借出的长历史。主指标仍是首项 500 ms 以内、后续任何间隔不超过 750 ms 的完成请求数除以有限批次耗时。

仅当等待请求的前两个位置分别在 R24 和 R16 时，以下三种策略才允许短驻留，否则按照普通整请求抢占处理。连续借用至多三人，共用原请求期限检查。三种策略都在最后两段就绪后将两个位置同时推进到 R32 和 R24。已交付第一项的请求若发生纠错，新的根从 R0 开始，该次短驻留结束。调度器只看真实生成状态。

| 方法 | 长历史 | 验证通过后 |
|---|---|---|
| pairone/head2 | 借出第 3、2 段 | 立刻归还或接待下一条，保留 R24 根 |
| two/head2 | 借出第 3、2 段 | 下一步用第 3 段完成第二项后离开 |
| fulltwo/head2 | 传输全部四段 | 同样立即完成第二项，两次借用间需等传输结束 |

三种方法都把借用中的槽位计入暂不可用数量。比较 two 与 pairone 估计多算一步的影响，比较 two 与 fulltwo 判断部分传输本身的价值。决策会随真实计时变化，各方法最终借用的次数和请求集合可能不同。固定按所有 16 条新到请求比较，不仅看发生了借用的子集。每臂正反序各一次，重复只验证同一批内部波动。

[调度实现](traffic.py) · [所有权与交付审计](audit_traffic.py) · [集群测试](test_traffic.py)。n33 CPU 检查覆盖 6 组、每组 26 种调度和恢复顺序组合，并重新审计 01–11，结果逐字节一致。

## 12 号实测

[原始事件](traffic12.json) · [逐次审计](traffic12_audit.json) · [分组结果](continuation_report.json) · [复算代码](continuation_report.py)。复用 10 号的突发负载。16 个新到请求中 14 个的前两位置为 R24、R16。6 种方法、12 次运行、5952 个输出位置、768 次交接。首项至第三项均为新到请求从到达开始的平均毫秒数。后四列统计全部 24 个请求。

| 方法 | 首项 | 第二项 | 第三项 | 平均完成 ms | 传输 GB | 达标数 | 每秒达标 |
|---|---:|---:|---:|---:|---:|---:|---:|
| urgent/head2 | 267 | 316 | 367 | 2342 | 151.35 | 21 | 6.26 |
| urgent/path | 268 | 314 | 362 | 2324 | 149.06 | 22 | 6.53 |
| series/head2 | 248 | 850 | 904 | 2029 | 114.22 | 24 | 7.36 |
| pairone/head2 | 293 | 768 | 849 | 2087 | 126.57 | 24 | 7.06 |
| fulltwo/head2 | 371 | 415 | 1105 | 2003 | 124.07 | 11 | 3.45 |
| two/head2 | 320 | 357 | 1026 | 2022 | 115.50 | 13 | 3.75 |

每次 two 实际借用 13 次，全都连续交付两项。pairone 有 11 次借用，fulltwo 有 12 次。与 pairone 配对，two 有 14 条新到请求第二项更早，只有 1 条第三项更早。两次都各有 11 条请求在第二、三项间超过 750 ms，另 13 条全程达标。fulltwo 同一间隔也有 11 条超时。不能靠多交付一项解决后续的服务停顿。这批没有触发草稿拒绝后的立即归还，需要单独构造拒绝分支的检查。

用衡量所有交付的补充指标检查分配。对每个请求将各输出时间减去到达时刻、求平均，再在组内等权平均，记为 mean_token。新到组 urgent/path 为 1514 ms，series 为 1642 ms，two 为 1630 ms。相对 urgent/path，series 有 12 条新到请求更早完成，只有 1 条的 mean_token 更低。服务前半段和最终完成可以得出不同结论。后续将限制短驻留的使用对象，检查能否在维持相邻间隔的同时改善整个过程。

```bash
N=docs/research/loop_reclaim/native
bash "$N/run.sh" "$GPU" 235 "$N/traffic_bench.py" traffic12.json --seed 114 --length 768 --initial 8 --hot 2 --cap 8 --pattern burst --warm 12 --repeats 2 --tick-ms 40 --copy-ms 50 --backed --arms urgent/head2 urgent/path series/head2 pairone/head2 fulltwo/head2 two/head2
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_traffic.py" traffic12.json > traffic12_audit.json
```

## 把短驻留留给已经生成过的请求

对 12 号 urgent/path 首轮记录按决策点复核。抢占时重新入场的旧请求中，31 次根已经到 R24，其中 23 次距下一项期限不足 200 ms。另有 5 次回到较浅的位置。11 号稀疏到达在相同条件下没有旧请求抢占其他活跃请求的事件。这个差异支持先测试下列不使用未来到达的规则。

- **renew/path** 对新到者进行普通整请求换入。对在本计时区间已经交付至少 4 项、还有至少 3 项、根已到 R24 的等待者，若距下次交付期限不超过 3 个计算步和 2 次传输的估计时间，即 3 × 40 + 2 × 50 = 220 ms，则允许借用一个循环段。实际只交付一项，再归还或接待另一名同样符合条件的请求。
- **anyrenew/path** 去掉 220 ms 的时限门槛，其它条件相同。**fullrenew/path** 使用相同的门槛和短驻留规则，每次换入完整历史。三者与 urgent/path 共用按依赖恢复顺序、临近期限才触发主动抢占的条件。短驻留的槽在整个借用期内都计为不可用于其他抢占，完整换入也如此。
- 额外的 CPU 反例把已保存的第二个候选改成错误 token，同时更改其模拟的 KV 输入，核对 two 和 fulltwo 均在 R32 撤销候选、立即离开，之后仍能生成完整正确序列。7 组各 29 种组合在 n33 通过，包含全部新策略实际进入借用分支，以及前 12 份结果复核。

## 13 号实测

[原始事件](traffic13.json) · [审计](traffic13_audit.json)。12 次运行、5952 个输出、842 次交接。监控进程最后一次查询 nvidia-smi 超过 5 秒，外层命令报错。实验进程退出码 0，原始文件状态 ok，全部 12 次的输出和抽样 KV 校验通过，设备已释放，CPU 复核通过。仍是同一组开发输入。时延单位为 ms，前两列时间仅统计新到 16 条。

| 方法 | 第二项 | mean_token | 全体平均完成 | 传输 GB | 两次达标数 | 每秒达标 |
|---|---:|---:|---:|---:|---:|---:|
| urgent/path | 313 | 1514 | 2323 | 149.07 | 22、22 | 6.58 |
| series/head2 | 851 | 1641 | 2030 | 113.10 | 24、24 | 7.25 |
| anyrenew/path | 314 | 1428 | 2300 | 118.35 | 20、20 | 6.09 |
| fullrenew/path | 318 | 1479 | 2303 | 150.23 | 6、6 | 1.71 |
| renew/path | 312 | 1478 | 2288 | 126.26 | 19、22 | 6.08 |

renew 与普通 urgent/path 相比，新到的前四项等待相近，传输少约 23 GB，但达标速率下降。anyrenew 每次借用 22 次，22 次都按时交付，仍有 4 条请求在之后超时。逐次追踪两轮 anyrenew，各有 19 次短驻留后回来时根处于 R16、2 次 R8、1 次 R0。单段借用能交付当前 token，留给下一次的根却少了至少一步。下一项实验将把这段额外工作计入排队顺序，同时给完整换入相同的优先级规则。

```bash
N=docs/research/loop_reclaim/native
bash "$N/run.sh" "$GPU" 240 "$N/traffic_bench.py" traffic13.json --seed 114 --length 768 --initial 8 --hot 2 --cap 8 --pattern burst --warm 12 --repeats 2 --tick-ms 40 --copy-ms 50 --backed --arms urgent/head2 urgent/path series/head2 anyrenew/path fullrenew/path renew/path
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_traffic.py" traffic13.json > traffic13_audit.json
```

## 排队时计入离交付还有多少轮

在共享等待队列中，以最近期限 D 减去根还需的额外计算时间作为优先级，数值更小者先恢复。若根已完成 d 个 8 轮计算段，排序键为 D − (3 − d) × 40 ms。所有请求都至少还需要一步，因此减去相同的最后一步不会影响排序。按此顺序选择空槽的使用者、下一名等待者和连续借用者。触发抢占时仍使用原始期限、原始计算与传输预算，避免重复计入。已有请求的选择、到达输入和模型执行方式不变。

| 方法 | 下一项期限排序 | 扣除根还需的额外计算后排序 |
|---|---|---|
| 普通整请求调度 | urgent/path | slack/path |
| 临近期限的单段借用 | renew/path | srenew/path |
| 临近期限的完整换入与归还 | fullrenew/path | sfull/path |
| 无 220 ms 门槛的单段借用 | anyrenew/path | sany/path |

新的分组核查逐次记录每位借用者下一次进入设备时的根深度和交付超时情况，数组下标 0、1、2、3 分别指 R0、R8、R16、R24。某个间隔若在重新入场前已经超时，也计在该次恢复上。仅覆盖恢复后下一项的间隔，不能代替整个生成过程的最长间隔。n33 CPU 上 7 组各 35 种组合、独立排序检查和 01–13 的审计复算通过。

## 14 号消融

[原始事件](traffic14.json) · [审计](traffic14_audit.json)。仍复用突发种子 114。14 次运行、6944 个输出、1011 次交接。前两列针对 16 条新到，后面统计全部请求。表中时间单位为 ms。

| 方法 | 第二项 | mean_token | 平均完成 | 全体最长间隔 | 传输 GB | 两次达标数 | 每秒达标 |
|---|---:|---:|---:|---:|---:|---:|---:|
| urgent/path | 313 | 1504 | 2303 | 757 | 147.94 | 22、22 | 6.59 |
| slack/path | 315 | 1520 | 2321 | 756 | 146.76 | 22、22 | 6.49 |
| renew/path | 311 | 1477 | 2294 | 783 | 124.97 | 19、19 | 5.71 |
| anyrenew/path | 314 | 1426 | 2300 | 785 | 118.35 | 20、20 | 6.07 |
| sfull/path | 319 | 1489 | 2295 | 890 | 146.83 | 6、6 | 1.72 |
| srenew/path | 312 | 1463 | 2250 | 784 | 120.69 | 20、18 | 5.72 |
| sany/path | 314 | 1413 | 2432 | 723 | 128.26 | 24、24 | 7.43 |

单改排序的 slack 没有多交付达标请求。anyrenew 加上相同排序得到 sany，每次有 23 次短驻留、全部按时交付，下一次恢复也没有超时。与 urgent 相比消除了这一批的两次超时，且新到第二项时间接近。但全体平均完成变慢了约 129 ms，不能认定它对所有用户都有优势。另一个局限是主基线的最差间隔只比 750 ms 多约 7 ms。14 号只能用于开发，不作为独立泛化证据。

```bash
N=docs/research/loop_reclaim/native
bash "$N/run.sh" "$GPU" 240 "$N/traffic_bench.py" traffic14.json --seed 114 --length 768 --initial 8 --hot 2 --cap 8 --pattern burst --warm 12 --repeats 2 --tick-ms 40 --copy-ms 50 --backed --arms urgent/path slack/path renew/path anyrenew/path sfull/path srenew/path sany/path
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_traffic.py" traffic14.json > traffic14_audit.json
```

## 新输入与异质保存点

选定 sany/path，不再调整 40、50、500、750 ms 的估计值和期限。用不同种子试验突发且已有备份，以及指数快到达且首次换出需要保存历史。加入 sanyfull/path 作为逐项对应的完整传输对照，取消额外 220 ms 门槛且使用相同的按剩余轮数排序。仍保留整请求调度与首项借用。从条件差异看，两组都只是对混合到达的压力测试，不能用它们的差值估计主机备份的因果影响。

- 用独立随机流为 24 条会话各自选取 4 至 12 个真实模型调度步作为保存点。对已经停止的请求跳过后续暖机步骤。暖机和生成参照仍在计时之外。
- 从 16 条稍后到达的请求中，按 ID 随机抽取 4 条丢弃在途候选，仅保留已确认输出对应的前缀和最后一个已确认 token。恢复时由这个已知输入从 R0 开始，未调整到达时间、输出配额或参照。其余请求使用自身实际的投机链。不同方法使用相同的初始状态。
- JSON 记录每条请求的停止步数、裁剪前后真实深度、仅保留已确认输出的 ID。独立审计检查这些字段、输出和事件流。在 n33 上检查了 7 × 36 种调度及顺序组合、排序、保存点生成，并复算 01–14。

### 15 号，种子 115 突发到达

[原始事件](traffic15.json) · [逐次审计](traffic15_audit.json) · [配对与阈值结果](continuation_report.json)。14 次运行、6496 个输出、839 次交接。新到请求中，初始有 9 条 R24 根，7 条同时有 R16 后继。4 条只保存确认历史的请求 ID 是 12、18、22、23。时间为 ms。前四列分别统计新到 16 条和原有 8 条的固定请求集合。最长间隔、达标数、速率、总传输均为全体。

| 方法 | 新到首项 | 新到第二项 | 新到完成 | 原有完成 | 最长间隔 | 传输 GB | 两次达标数 | 每秒达标 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| q8/head2 | 489 | 538 | 2146 | 1873 | 1087 | 101.40 | 3、3 | 0.98 |
| urgent/path | 341 | 389 | 2196 | 1732 | 791 | 124.25 | 18、18 | 5.82 |
| slack/path | 308 | 350 | 2223 | 1830 | 830 | 130.99 | 11、11 | 3.52 |
| series/head2 | 352 | 766 | 2192 | 1259 | 821 | 104.07 | 12、12 | 4.00 |
| anyrenew/path | 351 | 396 | 1948 | 1922 | 781 | 97.61 | 18、18 | 5.85 |
| sanyfull/path | 305 | 350 | 2158 | 2184 | 872 | 144.39 | 7、7 | 2.19 |
| sany/path | 295 | 339 | 2240 | 2066 | 745 | 117.82 | 24、24 | 7.55 |

对比 urgent/path，sany 的配对达标速率提高 29.83%，传输减少 5.16%。16 条新到请求中，13 条第二项更早，15 条最长停顿缩短。总耗时增加 2.70%，全体平均完成增加 6.91%，其中原有请求平均慢了约 334 ms。与同样允许短驻留的 sanyfull 相比，传输减少 18.40%。去掉按剩余计算量排序的 anyrenew 能更快完成，但仅 18 条达标。

按 400–600 ms 首项、500–1000 ms 间隔的 105 组原有阈值比较，每组先算正反序平均达标速率。sany 高于 urgent 的有 91 组，高于 anyrenew 的有 69 组，高于 series 的有 50 组。阈值并非独立样本。sany 的最长间隔离 750 ms 只剩约 5 ms，不能把全部达标外推为稳定保证。

```bash
N=docs/research/loop_reclaim/native
bash "$N/run.sh" "$GPU" 250 "$N/traffic_bench.py" traffic15.json --seed 115 --length 768 --initial 8 --hot 2 --cap 8 --pattern burst --warm 12 --repeats 2 --tick-ms 40 --copy-ms 50 --backed --stagger --committed 4 --arms q8/head2 urgent/path slack/path series/head2 anyrenew/path sanyfull/path sany/path
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_traffic.py" traffic15.json > traffic15_audit.json
```

### 16 号，种子 116 快到达

[原始事件](traffic16.json) · [逐次审计](traffic16_audit.json)。首次抢占时需要保存旧请求被覆盖的历史。14 次运行、6552 个输出、838 次交接。16 个新到请求中 10 条根在 R24，8 条同时有 R16 后继。只保存已确认历史的请求 ID 是 12、13、18、22。统计口径同上。

| 方法 | 新到首项 | 新到第二项 | 新到完成 | 原有完成 | 最长间隔 | 传输 GB | 两次达标数 | 每秒达标 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| q8/head2 | 519 | 570 | 2162 | 1757 | 1110 | 112.35 | 3、3 | 1.02 |
| urgent/path | 333 | 390 | 2239 | 1638 | 697 | 135.16 | 24、24 | 7.59 |
| slack/path | 318 | 368 | 2177 | 1649 | 698 | 136.24 | 24、24 | 7.46 |
| series/head2 | 332 | 696 | 2236 | 1265 | 824 | 119.00 | 20、20 | 6.35 |
| anyrenew/path | 336 | 388 | 2067 | 1794 | 692 | 110.37 | 24、24 | 7.44 |
| sanyfull/path | 341 | 393 | 2225 | 1709 | 840 | 146.27 | 12、13 | 3.92 |
| sany/path | 325 | 372 | 2009 | 1843 | 724 | 113.47 | 24、24 | 7.75 |

相对 urgent/path，sany 每轮同样有 24 条达标，平均完成缩短 4.14%，排空缩短 2.00%，传输减少 16.04%，达标速率提高 2.05%。105 组阈值中 101 组速率更高。但新到 16 条中只有 7 条第二项更早，最长相邻间隔的全体最大值增加约 26 ms，原有 8 条平均完成慢约 205 ms。两批新数据都缩短了新到组第二项的均值，原有组完成均值却都变慢。15 号的主要收益来自少超时，16 号来自更早排空，不能将两者作为相同幅度的吞吐收益报告。

```bash
N=docs/research/loop_reclaim/native
bash "$N/run.sh" "$GPU" 250 "$N/traffic_bench.py" traffic16.json --seed 116 --length 768 --initial 8 --hot 2 --cap 8 --pattern fast --warm 12 --repeats 2 --tick-ms 40 --copy-ms 50 --stagger --committed 4 --arms q8/head2 urgent/path slack/path series/head2 anyrenew/path sanyfull/path sany/path
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_traffic.py" traffic16.json > traffic16_audit.json
```

## 全量复核

[汇总清单](arrivals_manifest.json) · [归档校验脚本](check_arrivals.py)。01–16 共 144 条不同输入历史、212 次运行、11280 次槽位交接、100472 个计时内输出位置。12–16 新增 66 次运行、4298 次交接和 31896 个计时内输出，72 条历史中 24 条复用原开发输入。所有计时内输出与同后端逐位置贪心参照相同。初始预填充和快照建立未计时。按同一重复编号计算相对变化百分比再求均值，change_pct 正值始终表示候选方法的数值更大。主机字节数包含真实双向传输。清单记录每组原始文件的 SHA-256 及采集时自报的执行器源文件哈希集合摘要，不能替代重新运行 GPU。

在 n33 运行，工作目录中放置全部原始事件及汇总文件，使用与实测相同的 Python 环境。最后一条同时复核 01–11 的历史汇总以及 10–16 的分组统计。10、11 仅作交叉检查，全量计数不重复。

```bash
set -eo pipefail
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
D=docs/research/loop_reclaim/native
export PYTHONPATH="$PWD/$D:$PWD"
python -B "$D/test_traffic.py"
python -B "$D/continuation_report.py" traffic{10..16}.json | cmp - continuation_report.json
python -B "$D/check_arrivals.py" . 16 | cmp - arrivals_manifest.json
```
