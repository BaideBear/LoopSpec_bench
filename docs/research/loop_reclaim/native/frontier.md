# 从抢占时的投机进度恢复循环模型

## 计时前约定

在一次正常的解码步结束后，刚刚提交的 token 可能已经作为输入走完 24 次循环。下一位置也可能已经走了 16 次。暂停请求时保存这些进度。重新获得显存时，先送回私有状态和输出层的历史，再根据在途位置的深度选择要送回的历史区段。检验能否在只拿到部分 KV 时交付几个经过 32 轮确认的输出，同时维持其他活跃请求的节奏。

**独立实现**　只使用 Huginn-3.5B 原生循环和真实推理中仍存活的推测。沿用同一后端 R8 起草、复查、R32 贪心确认。直接相关工作包括 [LoopSpec](https://arxiv.org/abs/2609.17184) 的流水投机、[LoopCache](https://arxiv.org/abs/2611.24301) 的按循环访问历史、[PackLoop](https://arxiv.org/abs/2611.30205) 的高并发行内投机和[循环模型服务系统测量](https://arxiv.org/abs/2611.05150)。[Stint](https://arxiv.org/abs/2611.20106) 的快照恢复和 [SpecStream](https://arxiv.org/abs/2609.33184) 的计算传输重叠提供通用系统思路。当前文献核查不足以宣称首创。需要辨析的是在途后继能改变**哪部分历史最早必须可见**，以及多请求共享同一条链路时的传输次序。

### 依赖与对照

- 每个请求快照包含长历史的 132 个物理层、短私有尾部的逐层 KV、已算位置的输入嵌入和循环隐藏状态，以及 CPU 上的 token、深度与待确认顺序。不依赖恢复后才知道的命中信息。输入、KV、状态或模型变化均不可沿用旧进度。
- 把 32 轮分成 4 段，每段含 32 个物理层，另有 2 层前置和 2 层输出。若一个位置已走完 d 段，完成它需要历史的第 d 到第 3 段以及输出层。对于一条深度为 3、2、1、0 的在途链，第一项只需第 3 段。接下来若连续猜中，第二项还需要第 2 段。若中途猜错，所有依赖猜错 token 的后继都要从零重算。只要存在尚未确认的依赖，就不得提交。
- 对照包括全量恢复、先恢复完一条就启动、从浅到深逐段恢复、从当前根的深度开始循环回绕。另比较按在途候选的需要顺序传输，以及多个请求之间交错传输。对照共用相同检查点、拷贝次数、字节数、硬件和执行图。任何请求仅在所需数据确实到达后才有资格进入一次解码。未被换出的请求继续生成。
- 同一 GPU 上用页锁定主机内存执行实际 D2H/H2D。回传前用 NaN 覆盖冷请求对应空间。记录保存耗时和回传字节，恢复计时不含此前的保存、显存分配、初始预填充和图捕获。从请求开始恢复至 CPU 可见的第 1、2、4、8 项及末项，核对所有目标输出。分别统计未被换出的请求的进度和间隔。若只改善第一项但扩大后续停顿或损害热请求，不作普遍加速主张。
- 第一轮使用等长独立历史，真实提示串接构造上下文。固定解码步数后统一冻结，绝不按投机命中筛选检查点。先检查恢复时机，再考察真实换入换出、不同输出长度、缓存切分与传输开销。

## 第一次真实回传

[传输计划和解码](frontier.py) · [页锁定快照与独立复制流](frontier_memory.py) · [实测](frontier_bench.py) · [CPU 测试](test_frontier.py) · [核账脚本](audit_frontier.py) · [原始记录](frontier01.json) · [结果](frontier01_audit.json)

同一张 H800 PCIe，Huginn-3.5B BF16，12 条各 1024 个历史位置的独立请求，GSM8K、MATH-500、HumanEval 轮换。用同任务的其他输入依次向左填充，左截断到相同上下文长度，最后留一个真实输入 token 启动生成。每条都执行 12 次 8 轮推理后冻结。前四条作为恢复请求，八条常驻。保留 13 列私有槽位，私有区快照中含少量未使用的列。恢复均从同一快照开始，目标为每条再生成 16 个输出。没有把保存、停止期间的等待计入恢复时延。快照保存实测一次 217.88 ms，历史传输 11,418,992,640 字节，私有区 146,065,920 字节。单独的复制流将私有状态、前置和输出两组历史先行恢复。每个 8 轮区段再分 K、V 两次连续拷贝。所有方法都允许热请求独立运行。下表为正反序两次均值，单位 ms。T1 为恢复后第一个新输出。最长停顿为四条冷请求所有相邻输出间隔的最大值。

| 传输方式 | T1 | T2 | T4 | T8 | T16 | 最长停顿 | 热请求 T16 | 整队排空 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bulk 全部复制后才恢复 | 272 | 343 | 464 | 625 | 991 | 162 | 793 | 1063 |
| page 逐条复制、完整后恢复 | 191 | 263 | 386 | 547 | 935 | 162 | 804 | 1064 |
| layer 逐条从浅到深、可部分使用 | 191 | 263 | 385 | 547 | 935 | 162 | 803 | 1064 |
| rotate 逐条从根起步，随后回绕 | 161 | 254 | 377 | 539 | 929 | 162 | 805 | 1039 |
| path 逐条按候选先后恢复依赖 | 161 | 243 | 376 | 538 | 929 | 162 | 804 | 1039 |
| stripe 所有请求从浅到深轮换 | 246 | 317 | 438 | 600 | 972 | 163 | 796 | 1063 |
| roots 每人一段，按各自候选需要轮换 | 98 | 239 | 419 | 583 | 959 | 280 | 798 | 1037 |
| turn 各请求先满足首项，再满足次项，依次类推 | 98 | 219 | 420 | 582 | 960 | 200 | 798 | 1013 |

这次四条请求的第一个位置全部处于 R24，利于优先恢复深层。turn 每次有 6 个输出在**自身请求**的历史未完整到达时已交付。仅在取回预测并处理完成后，CUDA 事件仍不全就绪才计入。复制约 205 ms，和整队 GPU 同步相互独立。相对从根开始回绕，交错回传改善第一项，但 turn 在第 4 项已落后，最长停顿增至 200 ms。需保留逐条回绕和逐条按候选依赖恢复对照。16 次执行中 3072 个新输出均与同后端单位置 R32 参照相同。首遍逐方法在计时外比对了整个长历史和主机快照。该实验覆盖真实回传，未复现抢占间隙中显存被其他请求重新使用。

仅在已确认空闲的 n33 单卡使用下列命令，输出文件须为新文件。设置 LOOP_ROOT 为资产根，GPU 为核查后的物理编号。实验代码版本 [c2601fa4](https://github.com/BaideBear/LoopSpec_bench/tree/c2601fa4/docs/research/loop_reclaim/native)。

```bash
N=docs/research/loop_reclaim/native
CUDA_VISIBLE_DEVICES="" python -B "$N/test_frontier.py"
bash "$N/run.sh" "$GPU" 155 "$N/frontier_bench.py" frontier01.json --seed 71 --length 1024 --warm 12 --cold 4 --steps 16 --repeats 2
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_frontier.py" frontier01.json > frontier01_audit.json
```

## 六条请求同时恢复

[原始记录](frontier02.json) · [核账](frontier02_audit.json)　换输入和随机种子，在统一第 9 步结束后冻结。6 条恢复请求、6 条热请求。仍有 6 条恢复请求的最左位置都已到 R24，其中一条在途链缺少 R8 推测。平均传输约 306 ms。又有 3072 个新输出通过参照。不同构造历史可能有相同的末尾问题。

| 方法 | T1 | T2 | T4 | T8 | T16 | 最长停顿 | 热请求 T16 | 整队排空 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| page | 242 | 283 | 388 | 562 | 899 | 170 | 743 | 956 |
| rotate | 209 | 283 | 388 | 562 | 898 | 169 | 743 | 956 |
| path | 210 | 264 | 382 | 558 | 896 | 168 | 745 | 957 |
| roots | 116 | 228 | 452 | 627 | 953 | 195 | 729 | 1006 |
| turn | 116 | 228 | 458 | 632 | 956 | 194 | 728 | 1005 |

turn 平均有 12 个新输出在各自历史返回完之前已交付。它需要的首项时间大约是 path 的一半，但平均第 4 项晚约 76 ms。两条轨迹上热请求的第 16 项未变慢。交错传输的代价是下一条所需历史可能被其他请求延后。下一轮增加每次只在 2 或 3 个请求间交错，以及每次先为单条请求恢复足够支持两个后继的历史。还要和固定按物理层深度逆序的做法比较。若同一个固定顺序就能解释收益，不能把它归为基于候选的调度。

```bash
bash "$N/run.sh" "$GPU" 155 "$N/frontier_bench.py" frontier02.json --seed 72 --length 1024 --warm 9 --cold 6 --steps 16 --repeats 2
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_frontier.py" frontier02.json > frontier02_audit.json
```

## 识别进度信息的增量

同一组 12 条新历史、前 6 条冻结，先按正常的 4 行上限执行，再做一次异质配额压力测试。后者在抢占**之前**按请求序号把各自可推进的位置数限制为 1、2、3、4，循环分配。所有策略均从同一次正常前向得到的状态恢复，恢复后每请求最多 4 行。两组之间已交付数量可能不同，禁止跨组直接比时延。异质配额用于测边界，没有证据表明它等于线上深度分布。

- back 对所有请求按固定顺序先取最后一段，再取倒数第二段，以此类推。无需知道实际进度。turn 按当前各自的未完成位置排序，先凑齐每个首项需要的段，再安排次项。相同位置序号需要段数少者先传。
- pair、trio 分别只在相邻的 2 或 3 个请求内用 turn。burst2 每条请求先一次性传足前两项，剩余按位置排序。spare 先依次满足各首项，然后逐条传齐余下的历史。
- first 按各首项还差几段排序，逐条用 path 传输。couple 也按首项差几段排序，随后每两条一组。所有排序均在计时内。

### 满额起草下的直接对照

[记录](frontier03.json) · [核账](frontier03_audit.json)　冷请求全部保留了 R24、R16、R8、R0 四个位置。此时 turn 与 back 的传输顺序完全相同，T1 都约 115 ms，T4 都约 458 ms。没有证据表明读出复杂的进度能改善这个场景。两个请求一组时 T1 为 189 ms，T4 为 389 ms。三个一组时分别为 167 和 406 ms。作为对照，逐条回绕约为 211 和 370 ms。小组限制使代价和收益同时减小。burst2 在第 2 项只需 197 ms，但 T4 也接近 458 ms。两遍执行的 4608 个新输出匹配。

```bash
bash "$N/run.sh" "$GPU" 170 "$N/frontier_bench.py" frontier03.json --seed 73 --length 1024 --warm 12 --cold 6 --steps 16 --repeats 2 --policies page layer rotate path back turn pair trio burst2 spare first couple
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_frontier.py" frontier03.json > frontier03_audit.json
```

### 异质配额压力测试

[记录](frontier04.json) · [核账](frontier04_audit.json)　n33 CPU 复核第 3 和 4 组的完整输入指纹与 R32 输出相同。前 6 条的首个在途位置依次处于 R0、R8、R24、R24、R0、R16。两遍 4608 个新输出均匹配。

| 方法 | T1 | T2 | T4 | T16 | 全部冷输出的平均时刻 | 冷请求最长停顿 | 热请求 T16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| layer | 281 | 330 | 421 | 918 | 621 | 126 | 775 |
| rotate | 266 | 335 | 426 | 922 | 625 | 126 | 774 |
| back | 275 | 385 | 526 | 998 | 705 | 237 | 751 |
| turn | 190 | 358 | 471 | 959 | 658 | 276 | 765 |
| pair | 245 | 333 | 438 | 931 | 632 | 160 | 772 |
| trio | 231 | 344 | 448 | 943 | 642 | 167 | 770 |
| burst2 | 224 | 283 | 460 | 951 | 646 | 321 | 767 |

对照固定逆序，turn 确实利用不同进度改善了第 1、4、16 项，但固定逆序本身弱于均匀顺序的逐条回传。相较 layer，turn 把首项时间降低 32.56%，同时把第 4 项推迟 11.89%，最长停顿从 126 增至 276 ms。当前不据此认定服务整体加速。接下来分离**保存未确认进度**与**排列历史的回传次序**。还需要从相同冻结点只保存已提交 KV、只多保存根状态、保留在途链三种对照，并允许较小快照传输较少的字节。

```bash
bash "$N/run.sh" "$GPU" 170 "$N/frontier_bench.py" frontier04.json --seed 73 --length 1024 --warm 12 --cold 6 --steps 16 --repeats 2 --policies page layer rotate path back turn pair trio burst2 spare first couple --pressure
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_frontier.py" frontier04.json > frontier04_audit.json
```

## 单独检验保存投机中的计算

[原始记录](frontier05.json) · [核账](frontier05_audit.json) · [配对](frontier05_compare.json) · [不同快照的代码](https://github.com/BaideBear/LoopSpec_bench/tree/2f4adc42/docs/research/loop_reclaim/native)

前四组让所有策略保存相同的在途状态。这里对每种检查点都按实际需求收集 KV 和激活。每个请求已算完的输入位置保存每个物理层的 KV，尚在计算的位置若完成 d 段，则只保存前置和已经执行过的 32d 个层的 KV、该位置的输入嵌入和当前循环状态。暂存输出层 KV 由恢复后第一次读出重写。传输计入私有区收集后的主机到设备拷贝、在 GPU 上按索引写回和调度。不计快照索引的预创建。表中为同一批 6 条恢复、6 条热请求，统一第 12 步结束时冻结，均按每条下一位置的需要回传历史。时间单位 ms。每种策略两次反序均值。

| 保存范围 | 实际回传字节 | T1 | T2 | T4 | T8 | T16 | 冷输出平均时刻 | 热请求 T16 | 整队排空 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| restart 已确认 KV，下一输入从零算 | 17270668800 | 325 | 367 | 467 | 658 | 958 | 662 | 723 | 1002 |
| root 另保留根进度 | 17283214080 | 204 | 366 | 451 | 642 | 943 | 641 | 717 | 994 |
| hint 根进度和下一个猜测的 ID | 17283214080 | 206 | 342 | 426 | 618 | 918 | 619 | 716 | 983 |
| chain 在途链的有效状态和 KV | 17295400320 | 209 | 263 | 374 | 571 | 880 | 575 | 721 | 927 |

额外回传量相对 restart 为 0.1432%。相对 hint，第 4 项提前 12.11%，第 16 项提前 4.16%，排空提前 5.68%，六条恢复请求的平均输出时刻各自均提前。第一项和热请求第 16 项分别变慢 1.27% 和 0.74%。需要允许恢复方保留更多候选 ID，尝试在恢复时同时从零计算多个位置，排除仅靠记住候选内容就可以取得同样收益的解释。只有六条恢复请求，不作稳态或显著性结论。

```bash
bash "$N/run.sh" "$GPU" 185 "$N/frontier_bench.py" frontier05.json --seed 74 --length 1024 --warm 12 --cold 6 --steps 16 --repeats 2 --ablate --policies layer rotate path turn
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_frontier.py" frontier05.json > frontier05_audit.json
CUDA_VISIBLE_DEVICES="" python -B "$N/compare_frontier.py" frontier05.json > frontier05_compare.json
```

## 强对照　一次重算全部已知猜测

[第六组原始记录](frontier06.json) · [核账](frontier06_audit.json) · [逐请求与各指标最佳对照](frontier06_compare.json)　代码见 [db5d6ee5](https://github.com/BaideBear/LoopSpec_bench/tree/db5d6ee5/docs/research/loop_reclaim/native)。

继续用 1024 个历史位置、6 条恢复和 6 条常驻请求，换输入。所有新对照都把已知猜测的 token ID 留在 CPU。ids 只保留已确认 KV，把整条在途链放在第 0 轮一起起算。root_ids 和 pair_ids 分别保留最前面一或两个位置的真实状态，剩余猜测一起重新起算。相同深度允许一起到达 R32。按照因果顺序从左到右交付，首个不符后丢弃剩余结果。每个请求最多 4 个在途位置，不额外使用上下文查找。每个策略都用 path 和 rotate，同一批 28 次测量共 5376 个新输出均对齐。下表只列 path 的两次均值，单位 ms。

| 范围 | T1 | T2 | T4 | T8 | T16 | 冷输出平均时刻 | 热请求 T16 | 排空 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| restart | 321 | 370 | 454 | 662 | 960 | 662 | 761 | 1105 |
| hint | 200 | 338 | 421 | 631 | 933 | 627 | 759 | 1047 |
| ids | 316 | 330 | 344 | 649 | 950 | 639 | 746 | 1095 |
| root_ids | 203 | 336 | 343 | 600 | 908 | 594 | 754 | 1040 |
| pair_ids | 199 | 266 | 362 | 596 | 907 | 590 | 764 | 1047 |
| chain | 205 | 266 | 371 | 584 | 893 | 582 | 763 | 1041 |

**重要修正**　第五组中 chain 相比 hint 的 T4 收益在新输入上仍有 12.07%，但让对照保留全部猜测后，root_ids 的 T4 反而更早，chain 的 T4 晚 8.14%。重算可以让几个位置一起算完，提前第四项并不意味着前两项也更早。chain 比 pair_ids 冷输出平均时刻提前 1.35%，T16 提前 1.54%。和 root_ids 比，排空差异不足 1 ms，热请求 T16 慢 1.22%。因此需把所有候选 ID 的保留列为基本对照。未发现完整保存比稀疏保存有普遍优势。

```bash
bash "$N/run.sh" "$GPU" 180 "$N/frontier_bench.py" frontier06.json --seed 75 --length 1024 --warm 12 --cold 6 --steps 16 --repeats 2 --replay --policies path rotate
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_frontier.py" frontier06.json > frontier06_audit.json
CUDA_VISIBLE_DEVICES="" python -B "$N/compare_frontier.py" frontier06.json > frontier06_compare.json
```

## 512 位置的历史

[第七组原始记录](frontier07.json) · [核账](frontier07_audit.json) · [配对](frontier07_compare.json)　另换 12 条请求，在第 16 次 8 轮推理后冻结，前 6 条作为冷请求。它们的在途位置数分别为 3、2、4、3、4、4。再确认 5376 个恢复输出。按 path 逐条回传时，完全在第 0 轮重算所有 ID 的 T1、T2、T4、T16 分别为 222、244、298、844 ms。保存前两位置并重算其余 ID 时分别为 134、183、272、793 ms。完整链为 134、184、279、786 ms。交错回传 turn 能将前两位置保存策略的 T1 缩短至 85 ms，但 T4 延至 291 ms。这些测量仅支持依据服务目标区分首项和后续交付。

```bash
bash "$N/run.sh" "$GPU" 170 "$N/frontier_bench.py" frontier07.json --seed 76 --length 512 --warm 16 --cold 6 --steps 16 --repeats 2 --replay --policies path turn
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_frontier.py" frontier07.json > frontier07_audit.json
CUDA_VISIBLE_DEVICES="" python -B "$N/compare_frontier.py" frontier07.json > frontier07_compare.json
```
