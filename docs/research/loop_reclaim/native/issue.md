# 在完整入场前执行验证有没有独立价值

[前一轮时间约束](holdout.md)表明，在同一调度步里又恢复一个请求又确认另一个请求，有可能只起到改变入场次序的作用。本轮沿用第 53–56 批的输入，包含三个有入场冲突的场景和一个未观察到冲突的场景。分开报告前两组特意挑选的负载和后两个已测新种子。本轮四批都属于已知输入上的机制验证。

## 预先确定的干预

[实现](relay.py)保留末段暂存、轮换、首项筛选和按先后重入。R24 请求在暂存区就绪且有空闲计算行时，当前调度步若同时将完整槽分配给已交付过一次的会话，称为一次冲突。以下四组使用相同的入场规则，差别发生在有机会提前执行时。

| 方案 | 一般情况 | 冲突时 |
|---|---|---|
| joint_fifo | 立即验证 | 立即验证 |
| next_graph | 立即验证 | 首次推迟一个计算步，到下次有机会再验证，已进完整槽则在槽内执行 |
| on_admit | 立即验证 | 保留优先重入次序，等完整槽分配后才验证 |
| ticket | 只保留优先重入次序 | 只保留优先重入次序 |

没有执行验证的请求可以登记一个队列位置。以当前计算步结束时刻作为排序键，继续按真实深度、未完成的输出数量做等待预测。此操作不向用户发送任何结果。下一位可以覆盖干净的暂存区，不产生无效回写。记录实际搬运量。各组规则相同不保证后续状态相同，须对比实际选人序列、完整槽分配序列和未提前执行的请求受益情况。

**主要对照**为 joint_fifo 与 ticket，检查保留轮换和队列优先级后，全程达标数、每秒达标能否从提前执行中获益。另比较 next_graph 和 on_admit，拆开恰好在冲突当步执行与在完整入场前执行。若 next_graph 可取得相同达标集合，不将同一步执行单列为贡献。若冲突没有发生，仍计入全体并单独标记。普通排序 order、旧短借槽 need 和仅预取一人且预留下一槽的 prefetch 作为外部策略对照。输出必须与同后端逐位置 R32 贪心参照一致。

每批 24 条会话，8 条常驻，16 条陆续恢复，4 条只有已确认状态。初始预填充与快照不计时，按固定生成上限排空。首项时限 500 ms，后续最大间隔 750 ms。每个方案正反序各一次。所有组使用 8 个完整槽、同一个约 1.28 GB 的额外暂存区和 32 个计算行。所有测试、实机和复算都在 n33 执行。

## 复现

激活集群项目环境并设置 LOOP_ROOT，工作目录为实验目录。N 指向当前脚本。每一批启动前重新确认 GPU 空闲，前一进程退出后方可启动下一批。

```bash
N=docs/research/loop_reclaim/native
CUDA_VISIBLE_DEVICES="" python -B "$N/test_relay.py"
```

```bash
bash "$N/run.sh" "$GPU" 300 "$N/relay_bench.py" traffic57.json --seed 118 --length 1536 --initial 8 --hot 2 --cap 8 --pattern fast --warm 12 --repeats 2 --tick-ms 40 --copy-ms 100 --stagger --committed 4 --arms sany+order@3/path sany+need@3/path prefetch ticket on_admit next_graph joint_fifo
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_band.py" traffic57.json > traffic57_audit.json
```

```bash
bash "$N/run.sh" "$GPU" 300 "$N/relay_bench.py" traffic58.json --seed 123 --length 1536 --initial 8 --hot 2 --cap 8 --pattern burst --warm 12 --repeats 2 --tick-ms 40 --copy-ms 100 --backed --stagger --committed 4 --arms sany+order@3/path sany+need@3/path prefetch ticket on_admit next_graph joint_fifo
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_band.py" traffic58.json > traffic58_audit.json
```

```bash
bash "$N/run.sh" "$GPU" 300 "$N/relay_bench.py" traffic59.json --seed 125 --length 1536 --initial 8 --hot 2 --cap 8 --pattern burst --warm 12 --repeats 2 --tick-ms 40 --copy-ms 100 --backed --stagger --committed 4 --arms sany+order@3/path sany+need@3/path prefetch ticket on_admit next_graph joint_fifo
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_band.py" traffic59.json > traffic59_audit.json
```

```bash
bash "$N/run.sh" "$GPU" 300 "$N/relay_bench.py" traffic60.json --seed 126 --length 1536 --initial 8 --hot 2 --cap 8 --pattern fast --warm 12 --repeats 2 --tick-ms 40 --copy-ms 100 --stagger --committed 4 --arms sany+order@3/path sany+need@3/path prefetch ticket on_admit next_graph joint_fifo
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_band.py" traffic60.json > traffic60_audit.json
```
