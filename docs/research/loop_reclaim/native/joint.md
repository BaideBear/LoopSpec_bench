# 在同一步完成正式重入与末段确认

[前一轮](relay.md)有两个负载暴露了一个分配冲突。普通槽空出时，已预取但尚未确认第一项的请求会立刻占用这个槽。若还有另一个等待第二项的请求，后者只能继续等。[离线匹配](relay_calendar.json)提示这种选择会浪费完整入场的机会，但没有测量改变顺序后的计算与传输成本。

## 干预

在 [relay.py](relay.py) 中，保留已经预取请求的末段位置，先把普通槽分给已出首项的请求。若有多余的完整槽，预取者照常进入。否则预取者在暂存区就绪后只用一个图行做 R24 到 R32 的计算。正式槽的复制与这个计算可在同一个调度步发起。这里的同时指同一调度步，不声称 CUDA 时间线上完全重叠。仍使用单张 GPU、8 个完整槽、同一末段暂存区、总共 32 个计算行。无需新增 KV 空间。

| 方案 | 完整槽优先顺序 | 是否检查多个第二项的剩余预算 |
|---|---|---|
| protect | 预取后未确认者在先 | 否 |
| joint | 已交付一次者按后继剩余时间优先 | 否 |
| joint_fifo | 已交付一次者按首项交付先后优先 | 否 |
| relay | 预取后未确认者在先 | 是 |
| joint_checked | 已交付一次者按后继剩余时间优先 | 是 |

主对照为 joint 和 protect，以及 joint_checked 和 relay。joint_fifo 直接检验对已交付一次者做深度排序的必要性。另测普通排队 order、旧的分段借用 need 和单人暂存 spare。复用第 50、51 批中先前出现过第二项违约的输入。这是根据结果定位原因的开发实验，不能充当独立验证。

检查同一调度步发生正式恢复和暂存区确认的次数、第二项超时、全程达标、每秒达标、主机与设备传输和其他请求完成时间。若提前验证者获益却有更多其他请求超时，则整体假设不成立。实际入场顺序改变了后续空位时刻，单靠前一批固定时间线的匹配不能确定最终效果。

## 预定命令

在 n33 实验目录激活项目环境，设置 LOOP_ROOT 与一张空闲 GPU 的编号，串行运行。完整历史和压测形状与前一轮相同。仍按第一个输出不晚于 500 ms、后续间隔均不超过 750 ms 评价。

```bash
N=docs/research/loop_reclaim/native
bash "$N/run.sh" "$GPU" 300 "$N/relay_bench.py" traffic53.json --seed 118 --length 1536 --initial 8 --hot 2 --cap 8 --pattern fast --warm 12 --repeats 2 --tick-ms 40 --copy-ms 100 --stagger --committed 4 --arms sany+order@3/path sany+need@3/path spare protect relay joint joint_fifo joint_checked
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_band.py" traffic53.json > traffic53_audit.json
```

```bash
N=docs/research/loop_reclaim/native
bash "$N/run.sh" "$GPU" 300 "$N/relay_bench.py" traffic54.json --seed 123 --length 1536 --initial 8 --hot 2 --cap 8 --pattern burst --warm 12 --repeats 2 --tick-ms 40 --copy-ms 100 --backed --stagger --committed 4 --arms sany+order@3/path sany+need@3/path spare protect relay joint joint_fifo joint_checked
CUDA_VISIBLE_DEVICES="" python -B "$N/audit_band.py" traffic54.json > traffic54_audit.json
```

## 第 53 批，快速到达

[事件](traffic53.json) · [审计](traffic53_audit.json) · [完整对照](joint_tables.md) · [配对记录](joint_report.json)。16 次运行、8000 个计时内输出通过 R32 逐项比对。监控查询在进程成功退出时超时，复查空闲通过。源码摘要与第 50 批相比只有 relay.py 变化，所有方案在更新后的同一进程中重测。

joint 两轮合计达标 30/48，protect 为 26/48。多挽回 6 次，失去 2 次，均为 R24 请求。每秒达标提高 19.46%，主机传输增加 1.47%。第 53 批共有 4 步同时使用暂存区和普通空槽，6 次重入全部达标，4 次同步确认中只有 2 次最终达标。相比已测过的 need，joint 每秒达标提高 21.09%，传输少 10.31%，原有非保护流平均完成缩短 10.31%。但对 order，新到请求 P95 完成延后 4.03%。

有联合预测时，joint_checked 相比 relay 也多达标 4 次，其他人状态不变，主机传输相同。仅按首项交付时间排序的 joint_fifo 与 joint 达标者完全相同，速率高 0.36%。实际期限下三种新变体之间尚无可靠差异。

在 n33 的结果目录复算。将 k 设为最后一批编号，N 为本目录脚本在集群上的路径。

```bash
export CUDA_VISIBLE_DEVICES=""
python -B "$N/joint_report.py" . "$k" > joint_report.json
python -B "$N/joint_tables.py" . "$k" > joint_tables.md
```
