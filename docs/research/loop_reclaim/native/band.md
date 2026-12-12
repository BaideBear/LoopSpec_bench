# 等待完整驻留时先验证一个 token

## 机制与可证伪的主张

一条暂停的 Huginn 会话如果最早未完成的位置已经走过 R24，仅用 R25–32 与输出层就能继续验证这个位置。此时能否让它与仍占用 8 个完整槽的请求一起计算？[先前的分段借用](need.md)要求一条当前请求暂时让出最后一段，归还后又需搬回。这里尝试把过去仅用于传输的缓冲区直接作为最后一段计算的读写位置。用户只会收到已经通过 R32 的连续输出。

底层是自行实现的免训练流水自投机，与 [LoopSpec](https://arxiv.org/abs/2609.17184)、[WaveFront Decoding](https://arxiv.org/abs/2609.23033) 同类。每个位置每步运行 8 轮，最多四个位置在途，候选不匹配时撤销后继。参见 [step](frontier.py) 和 [advance](document_cadence.py)。所有模式都从原始 Huginn-3.5B 和各自的 BF16 历史开始。[LoopMax](https://github.com/haiquanlu/LoopMax) 使用专门训练的注意力投影、并行块起草与投机验证。这里没有引入它的模型、起草器、代码、轨迹或运行环境。底层解码算法、常规预取和优先排队均作为已有思路处理。

**要验证的命题**　在相同的主机传输字节、相同的暂存空间和相同的计算图容量下，在正式入场以前验证最深的根，能否比仅预取相同循环段多挽回全程达标的请求，且不拖慢现有用户？若仅预取就能解释结果，或者收益仅由调换入场顺序造成，就不支持将提前验证单列为贡献。这里测试的是已有在途进度的长会话恢复。对只保存了已确认前缀的请求，没有可以提前验证的 R24 根。

## 固定资源与依赖

- 所有组共用同一个 [执行器](document_engine.py)。每块长历史有 132 份 BF16 KV，含两个输入层、32 × 4 个循环层和两个输出层。保留 8 个完整槽。为新到的一个请求额外分配末 34 份长历史、长 64 的完整私有短尾及少量索引。相对先前 8 槽需要额外显存，不能直接跨实验推断同预算加速。新增区域放不下第 9 份完整长历史。
- [注意力](document_attention.py)把暂存区映射到物理层 98–131。执行器限制临时请求只能以层 98 和 114 启动两次四轮核心计算，再从 130 走输出层。没有在临时区执行输入层或使用别的请求的 KV。8 个正式槽与临时请求共享原来的 32 个图行，输出路径不变。
- [调度](band.py)只在所有槽已满且就绪、无人等候超过或达到 1250 ms 时启动。要求待选根为 R24，按末段传输加一个计算步估计首项不超过 500 ms。以最早空位的预计时间加完整传输和 4 步，要求不超过 750 ms。默认还要判断若正常等待首项是否会迟到。按到达时间和请求编号选择一个人，并保证下个空位给它。预测只用当前已到达请求、在途深度和生成配额，拒绝会令预测失准。
- [搬运](band_memory.py)用复制流加载该请求自己的短尾、末 8 轮和输出层。复制就绪后至多执行一次提前确认。正式槽空出后，将已驻留的 34 份长历史和整个短尾在设备内复制到正式槽，从主机补充其余 98 份长历史。每份长历史只从主机搬一次。设备内复制另计，包括短尾的无效部分。这里统计显式复制载荷，未计核函数内部读写和总线协议开销。
- 提前确认只推进根一个位置。若后继猜测被拒绝，下一个输入可能须从 R0 重算。因此首项变快不一定使整条会话达标。若在入场前没有合适的计算机会，就按预取方式完成交接。

## 预定对照

| 名称 | 作用 |
|---|---|
| order | 按期限及循环进度分配普通空位 |
| need | 先前的有条件分段借用，允许临时打断原有流 |
| reserve | 只改变谁先入场 |
| prefetch | 与 reserve 同规则选择，将末段预取到暂存区，正式入场前不计算 |
| **spare** | 主方案，只在计算图有空行时提前验证 |
| trim | 32 行都已用满时，允许将一条非保护长流的最末猜测延后一步，腾出一行做确认 |
| prefetch_all、spare_all、trim_all | 分别移除普通排队会迟到的判断，保留其他条件 |

首要对照是 spare 与 prefetch、order、need。另比 trim 与 prefetch、prefetch 与 reserve、reserve 与 order。实际时钟影响选择时机，若入选者改变，这些对比反映整套策略的效果。每次运行的首项限 500 ms，之后任意间隔限 750 ms。每秒达标为达标观测总数除以排空总秒数。记录原有组平均完成、新到组每轮 P95 完成、第二项到达时间、逐请求变化，以及 105 组时限复算。原有组分开报告最初两条保护流和另六条。预填充和最初快照不计时。每份输入正逆序各一次，两次观测不能视作独立样本。

## 复现与核验

第 47、48 批计划复用 39、40 的开发输入。每条输入均须核对开始状态、到达时刻、配额、Huginn 清单与逐位置 R32 贪心参照。在 n33 的独立工作目录设置 LOOP_ROOT、GPU 和项目环境，仅在设备空闲时串行执行。以下命令列出实验设计，实测以文末记录为准。

```bash
N=docs/research/loop_reclaim/native
bash "$N/run.sh" "$GPU" 300 "$N/traffic_bench.py" traffic47.json --seed 117 --length 1536 --initial 8 --hot 2 --cap 8 --pattern burst --warm 12 --repeats 2 --tick-ms 40 --copy-ms 100 --backed --stagger --committed 4 --physical --final-band --arms sany+order@3/path sany+need@3/path reserve prefetch spare trim prefetch_all spare_all trim_all
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_band.py" traffic47.json > traffic47_audit.json
```

```bash
N=docs/research/loop_reclaim/native
bash "$N/run.sh" "$GPU" 300 "$N/traffic_bench.py" traffic48.json --seed 118 --length 1536 --initial 8 --hot 2 --cap 8 --pattern fast --warm 12 --repeats 2 --tick-ms 40 --copy-ms 100 --stagger --committed 4 --physical --final-band --arms sany+order@3/path sany+need@3/path reserve prefetch spare trim prefetch_all spare_all trim_all
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_band.py" traffic48.json > traffic48_audit.json
```

[集群 CPU 测试](test_band.py)覆盖两个到达安排、三组错误及负载设置、七种策略，检查未来到达改变不会影响此前决策，并刻意破坏设备内复制字节以测试核验。[逐事件核验](audit_band.py)复算阶段选择、已就绪层、每步行数、输出和传输。[配对汇总](band_report.py)检查同输入及相同源码摘要。把 k 设为已经完成的最后一批，在结果目录执行。

```bash
export CUDA_VISIBLE_DEVICES=""
python -B "$N/test_band.py"
python -B "$N/band_report.py" . "$k" > band_report.json
```

## 第 47 批，突发到达

[实测表](band_tables.md) · [逐请求复算](band_report.json) · [原始事件](traffic47.json) · [核验](traffic47_audit.json)。第 47 批共 18 次运行，8856 个计时内输出与同后端 R32 贪心完全一致。监控查询在进程正常退出时超时，设备重查已释放。每个方案均多分配约 1.28 GB 张量，包括索引和私有短尾。

| 策略 | 全程达标 / 48 | 每秒达标 | 主机传输 GB | 交接 D2D GB | 原有完成 ms | 新到 P95 完成 ms |
|---|---:|---:|---:|---:|---:|---:|
| order | 22 | 3.115 | 68.71 | 0 | 927 | 2964 |
| need | 26 | 3.611 | 83.49 | 0 | 1060 | 3213 |
| reserve | 20 | 2.846 | 68.71 | 0 | 935 | 2933 |
| prefetch | 20 | 2.842 | 68.71 | 3.85 | 939 | 2938 |
| spare | 26 | 3.694 | 68.71 | 3.85 | 940 | 2938 |

spare 的 6 次提前确认平均发生在正式入场前 140 ms。这 6 次在 prefetch 下均超时，提前确认以后全部达标，其他人达标状态不变。与 order 比，仍然挽回这 6 次，但另外 2 次失去达标机会。每秒达标高 18.57%，全组平均完成却延后 1.59%，另六条原有流平均完成延后 1.40%。相对 need，每秒达标仅高 2.30%，且在 105 组时限下有 84 组落后。当前证据支持在部分恢复时提前确认有价值，尚不能认为能稳定胜过临时借用。trim 没有一次实际推迟叶子，无法凭本组比较它的取舍。
