# 同一末段暂存区依次验证多条暂停的投机链

[动机](staged_deadline.md) · [策略](relay.py) · [设备与主机交接](relay_memory.py) · [GPU 入口](relay_bench.py) · [调度测试](test_relay.py) · [事件核对](audit_band.py)

## 研究问题

上一组 [spare](band.md) 的暂存区从选中请求到它完整入场之间只服务一人。50 次超时中只有 6 次可能靠单独提前首项解决。用同一块空间轮流确认不同请求的 R24 根，能否在不抢占任何完整槽的条件下，同时提高全程达标速率并减少传输？

固定 Huginn-3.5B 的原生流水自投机，每个位置以 8 轮为一步，最多四个在途位置，保持各循环 BF16 KV，最终 R32 贪心确认。实现、检查点和实测均独立于 LoopMax。所有组都分配 8 个完整槽、1 块含 34 份长历史的暂存区和私有短尾，合计最多 32 个执行行。临时请求只在有空行时推进一次。原始历史留在主机，正式入场前的验证只读最后 8 轮和输出层的长历史。

## 决策与代价

1. 满槽且所有传输就绪时，考虑已经到达且未输出、根已达 R24 的请求。预估能够按时完成首项，且最早空槽加整份复制和四步计算不超过 750 ms。有人已等 1250 ms 时停止新增临时服务。除 relay_all 外，沿用固定的排队预测，仅在预测普通等待会迟到时启用。预测器假定已交付一次的请求按第二项期限优先。所有组共享这条预估规则，实际排序由下表决定。
2. 只有当下一人确实入选时才轮换。已验证一项的暂存请求将能够继续执行的短尾、候选状态写回主机，CPU 保留令牌与循环进度。下一位加载自己的末段及短尾。复制流先写回后覆盖。被轮换者正式入场时从更新的检查点恢复，不重新验证已经交付的一项。若暂存区保留到正式入场则用设备内复制直接交接。每次轮换相对只搬一次的基线，多出 34 份长历史的上传及更新后短尾的一次往返。另记设备内复制量。
3. 首项验证完毕后，读取实际后继的剩余循环量。若草稿被拒绝，后继可能仍在 R0。取 d 为后继深度除以 8，T 为计算步估计，C 为全量传输估计。正式换入时先传四份首尾层历史，再传所需的循环段。以 L₀ = 0 开始递推 Lₖ = max(Lₖ₋₁, C(4 + 32k)/132) + T，计算到 k = 4 − d。第二项最晚开始时间取首项交付时间加 750 ms 减去这个估计。这里忽略短尾字节和时钟量化，属于在线估计。
4. 保护第二项时，已交付一次者优先，按最晚开始时间排序。联合检查时把它们和潜在新客各分配给不同的预计空位，串行计入每次完整复制。新客按 R0 后继和当前时刻加 750 ms 预算，暂存者按可能被替换计完整恢复。只有全部能赶上才启动下一次临时服务。此判断只看当时已到达的请求、已发生的交付、生成上限和循环进度。预测的空位可能因后续纠正而推迟。

## 预定对照与主要指标

| 方案 | 作用 |
|---|---|
| order | 普通完整入场，按期限与剩余循环排序 |
| need | 旧的强对照，允许临时借用正在运行请求的末段 |
| prefetch | 只预取单个等待请求的末段，给下一空位，不提前验证 |
| one_normal | 一次只提前服务一人，完整入场时与普通请求按各自期限一起排序 |
| spare | 同时只有一人等待完整入场，预留下一个空位 |
| rotate | 轮换暂存区，已提前服务的人和普通请求一起排序 |
| protect | 允许轮换，已服务者按后继最晚开始时间优先 |
| **relay** | 在 protect 基础上增加所有待交付第二项的联合检查 |
| relay_all | 在 relay 基础上省略普通排队首项迟到预测 |

首要比较是 relay 相对 need、spare、order、prefetch 的全程达标速率，以及原有会话、传输、新到完成时间的变化。另以 protect 对 rotate、relay 对 protect 衡量保护第二项及预测的独立作用。时限沿用首项 500 ms，后续最大间隔 750 ms。固定负载排空，预填充和初始检查点不计时。每份输入正反顺序各一次。对照可使用相同的额外暂存空间。开发批 49、50 使用已知输入 47、48。新批 51、52 事先固定种子 123 和 124，将检验完整输入哈希与已有负载的重合情况。新历史由相同数据集构造，不能推断题目本身无重叠。

## 复现

第 49–52 批原版运行代码固定在 [4ad16ce0](https://github.com/BaideBear/LoopSpec_bench/tree/4ad16ce0/docs/research/loop_reclaim/native)。新代码额外支持[同一步确认与重入](joint.md)，下面显式指定原来的九组。在 n33 项目的实验目录设置环境、LOOP_ROOT 和一张空闲 GPU 的编号。每次运行完成即释放，串行执行。所有测试与复算均在 n33 上运行。

```bash
N=docs/research/loop_reclaim/native
bash "$N/run.sh" "$GPU" 300 "$N/relay_bench.py" traffic49.json --seed 117 --length 1536 --initial 8 --hot 2 --cap 8 --pattern burst --warm 12 --repeats 2 --tick-ms 40 --copy-ms 100 --backed --stagger --committed 4 --arms sany+order@3/path sany+need@3/path prefetch spare one_normal rotate protect relay relay_all
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_band.py" traffic49.json > traffic49_audit.json
```

```bash
N=docs/research/loop_reclaim/native
bash "$N/run.sh" "$GPU" 300 "$N/relay_bench.py" traffic50.json --seed 118 --length 1536 --initial 8 --hot 2 --cap 8 --pattern fast --warm 12 --repeats 2 --tick-ms 40 --copy-ms 100 --stagger --committed 4 --arms sany+order@3/path sany+need@3/path prefetch spare one_normal rotate protect relay relay_all
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_band.py" traffic50.json > traffic50_audit.json
```

```bash
N=docs/research/loop_reclaim/native
bash "$N/run.sh" "$GPU" 300 "$N/relay_bench.py" traffic51.json --seed 123 --length 1536 --initial 8 --hot 2 --cap 8 --pattern burst --warm 12 --repeats 2 --tick-ms 40 --copy-ms 100 --backed --stagger --committed 4 --arms sany+order@3/path sany+need@3/path prefetch spare one_normal rotate protect relay relay_all
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_band.py" traffic51.json > traffic51_audit.json
```

```bash
N=docs/research/loop_reclaim/native
bash "$N/run.sh" "$GPU" 300 "$N/relay_bench.py" traffic52.json --seed 124 --length 1536 --initial 8 --hot 2 --cap 8 --pattern fast --warm 12 --repeats 2 --tick-ms 40 --copy-ms 100 --stagger --committed 4 --arms sany+order@3/path sany+need@3/path prefetch spare one_normal rotate protect relay relay_all
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_band.py" traffic52.json > traffic52_audit.json
```

## 第 49 批，突发到达

[原始事件](traffic49.json) · [复核](traffic49_audit.json) · [配对汇总](relay_report.json) · [完整表格](relay_tables.md)。与第 47 批按输入、检查点、生成上限、到达时间和逐位置 R32 参照核对一致。18 次运行、8856 个计时内输出均匹配。监控查询在进程成功退出时超时，复查空闲通过。

两轮合计，order 达标 22/48，need 为 28/48，prefetch 为 20/48，spare 为 26/48。只轮换的 rotate 为 26/48，protect 和 relay 均为 30/48。与 need 相比，relay 这两轮每轮多达标一个请求，每秒达标分别提高 9.69% 和 9.51%。主机传输平均少 10.88%，原有六条非保护会话平均完成缩短 7.64%，新到 P95 完成缩短 4.84%。与单人暂存的 spare 相比，传输增加 8.28%，新到 P95 完成延后 4.21%。

同样提前服务 12 次、轮换 10 次，rotate 的提前服务者有 8 次超出第二项间隔上限，protect 和 relay 均为零。protect 对 rotate 挽回 8 次，另损失 4 次。relay 与 protect 的达标者完全相同。不能归因于新增的联合检查。在 relay 下，只有已确认状态的 8 个观测全部超时。这组用户不具备 R24 根，需要单独跟踪。保留了 order 中最长约 200 ms 的单步，其他组最长不超过 47 ms，对 order 的速率差异需谨慎解读。

## 核验命令

在 n33 实验目录，把 k 设为最新已完成的批次号。汇总对已知输入和新种子分开计数。重合度按全输入哈希、题号分别报告。代码见[配对程序](relay_report.py)与[表格](relay_tables.py)。

```bash
export CUDA_VISIBLE_DEVICES=""
python -B "$N/test_relay.py"
python -B "$N/relay_report.py" . "$k" > relay_report.json
python -B "$N/relay_tables.py" . "$k" > relay_tables.md
python -B "$N/relay_decisions.py" . "$k" > relay_decisions.json
```

## 第 50 批和两批开发输入

[快速到达](traffic50.json) · [核验](traffic50_audit.json)。与第 48 批配对。第 50 批 18 次运行、9000 个计时内输出均符合 R32 参照，监控查询在进程成功退出时超时，复查空闲通过。need、protect 和 relay 各两轮均达标 13/24。相比 need，relay 两轮每秒达标分别高 2.17% 和 2.10%，来自排空时间差。

两批已知输入合计 96 次观测。order 达标 42，prefetch 达标 36，spare 达标 46，need 达标 54，relay 达标 56。与 need 相比，relay 挽回 6 次，另有 4 次由达标变为超时。每秒达标由 3.668 增至 3.888，提高 6.00%，主机传输减少 11.25%，原有非保护流平均完成时间缩短 9.11%，新到 P95 完成缩短 2.92%。同一组时钟换用 105 组时限，达标速率有 65 组领先，40 组落后。与 order 相比，每秒达标高 32.15%，同时传输多 9.92%，原有非保护流完成时间多 2.54%。仅保留已确认状态的 16 个观测在这三个方案下均超时。

### 贡献来自哪一步

[按实际决策复算](relay_decisions.py) · [每条请求的交付间隔](relay_decisions.json)。逐个重建当时已到达的队列、根深度、已交付数量和预计空位。只对同一决策点换一种排序或准入规则，不预测后续时钟。

- rotate 在 28 次提前服务中有 22 次第二项间隔超时。protect 同样提前服务 28 次，只有 8 次第二项间隔超时。protect 全组多 8 次达标，但新到 P95 完成晚 6.40%。
- relay 将第二项间隔超时减到 6 次，提前服务同步减到 26 次，全组达标和 protect 相同。两种算法每秒达标只差 0.32%。这还不足以把联合预测列为独立贡献。
- 在 relay 的 22 次多人争取重入的决定中，实际选择全部与优先处理最早交付过首项者相同。观察到后继 R16 共 22 次，R8 共 4 次。当前证据支持轮换与优先重入配合使用，尚未证明按循环深度重排有效。
- 第 50 批第一轮，请求 12、14、15 的第一项到第二项分别间隔约 766、849、1010 ms。1128 ms 时一个预取后尚未得到空行的请求 22 直接进入了空位，请求 12 在 1171 ms 才获准进入。后续值得检查暂存者尚未确认时是否也应当遵守第二项优先规则。

## 第 51 批，新种子 123

[突发负载](traffic51.json) · [核验](traffic51_audit.json)。24 份完整输入均与此前不同，其中 15 个题号曾出现。18 次运行、8136 个计时内输出通过 R32 逐项核对。监控查询在进程成功退出时超时，复查已空闲。

预先选定的 relay 在两轮中均达标 12/24，need、rotate 和 protect 均为 14/24。相比 need，relay 每秒达标下降 10.18%，主机传输少 12.05%，六条非保护原有流平均完成缩短 6.36%，新到 P95 完成缩短 4.44%。相对 order 达标总数持平，有 4 次挽回和 4 次损失。仅采用单人暂存的 spare 和 prefetch 都是每轮 11/24。

relay 提前服务 8 次，其中 4 次第二项间隔超时。protect 提前服务 12 次，6 次第二项间隔超时。复算 relay 的 42 个可考察决策点，有 14 个决策点加上联合预测会阻止本来可以进行的预取。多个决策点可以对应同一个请求。这是对开发数据正向结果的第一次反例。不能用表现较好的对照替代预先选定的主方案。

## 第 52 批与新输入总结果

[快速到达](traffic52.json) · [核验](traffic52_audit.json) · [开发与新输入分列](relay_tables.md)。24 份完整输入与在先负载均不同，另有 13 个题号重复。18 次运行、8856 个输出与 R32 贪心一致。监控查询在进程正常退出时超时，设备复查空闲。need 的最长一步为 100 ms，其他策略不超过 46 ms，保留原始时间。relay 两轮各达标 14/24，need 各达标 11/24。每秒达标分别高 33.10% 和 28.09%，与另一组新输入的方向相反。

| 新输入方案 | 达标 / 96 | 每秒达标 | 每轮主机 GB | 每轮设备交接 GB | 原有完成 ms | 新到 P95 完成 ms |
|---|---:|---:|---:|---:|---:|---:|
| order | 44 | 3.232 | 68.74 | 0 | 880 | 3019 |
| need | 50 | 3.576 | 82.36 | 0 | 976 | 2922 |
| prefetch | 40 | 2.916 | 68.74 | 3.21 | 890 | 2971 |
| spare | 42 | 3.062 | 68.74 | 3.21 | 891 | 2971 |
| rotate | 54 | 3.844 | 74.42 | 3.21 | 900 | 3121 |
| protect | 56 | 4.015 | 74.42 | 3.21 | 900 | 2948 |
| relay | 52 | 3.855 | 73.84 | 1.92 | 899 | 2847 |

原有完成统计六条非保护流。relay 对 need 挽回 8 次、损失 6 次。每秒达标提高 7.81%，主机传输减少 10.35%，原有完成缩短 7.88%，新到 P95 完成缩短 2.54%。105 组时限中速率 65 胜 40 负。对 order，每秒达标高 19.27%，传输多 7.42%，原有完成晚 2.16%。两组新输入的 16 次仅保留已确认状态的观测均未在 relay 下达标。重复运行没有增加独立输入数。

去掉联合预测的 protect 每秒达标还高于 relay。protect 相对 need 每秒达标高 12.29%，主机传输少 9.64%，新到 P95 完成多 0.91%。相对 rotate，第二项间隔超时由 14 次降到 6 次，代价由别的请求分担，最终达标净增两次。protect 在 18 次多人等待第二项时的选择均与优先最早交付首项者一致。结合开发负载，目前证据更支持复用可执行的末段暂存区和保护重入。没有证据支持将复杂的队列预测或按深度重排作为稳定收益来源。两个新种子不足以证明持续流量下的可服务容量。

## 入场时间限制

[离线匹配](relay_calendar.py) · [固定时间线](relay_calendar.json)。将实际发生的正式入场时刻当作一组不可更改的开始机会。对于已提前交付者 j，固定正式入场至第二项的实测时长 cⱼ，则它能按时拿到第二项的开始区间是从首项发出时刻到首项加 750 ms 再减 cⱼ。按时刻顺序在已可开始者中选择右端最早者，可得最大匹配。程序另对三项请求、含同时入场的离散小例子穷举检查。这个复算忽略入场顺序对后续耗时的反馈，也不扣除被替代请求的损失，只用于判断可调空间。

| relay | 提前服务次数 | 实际间隔达标 | 仅互换提前服务者的入场时刻 | 可用全部入场时刻 |
|---|---:|---:|---:|---:|
| 开发 | 26 | 20 | 22 | 24 |
| 新输入 | 18 | 14 | 14 | 18 |

新输入上的差距全部出现在第 51 批。仅调换提前服务者的排序没有余地。若能使用其他入场时刻，四次超时才都有机会补救。下一步直接检验在有已交付首项者排队时，预取完成但尚未确认的请求能否留在暂存区继续计算，空出的正式槽同时用于重入。还要和简化的先来先服务比较。原始 R24 恢复之外的更浅检查点、真实预填充开销、自然停止和持续到达仍须独立测试。

[批次 1–52 的复算脚本](verify_relay.sh)会重新生成已有审计、汇总、逐决策检查和固定时间线匹配，并从 n33 上的原始题集重建这四批输入。以 n33 上保存 JSON 的目录作为参数执行。

```bash
CUDA_VISIBLE_DEVICES="" bash "$N/verify_relay.sh" .
```
