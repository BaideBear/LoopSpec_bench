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

## 第 54 批，突发到达

[原始数据](traffic54.json) · [审计](traffic54_audit.json)。复用第 51 批的全部 24 份输入。16 次运行、7232 个计时内输出通过 R32 逐项比对。监控查询在进程成功退出时超时，随后单独核对显卡空闲。两轮中每轮 joint、joint_fifo、joint_checked 均为 17/24，protect 和 need 均为 14/24，relay 为 12/24。joint 对 protect 和 need 都多挽回 6 次 R24 请求，无新增失约。对 need 每秒达标提高 19.00%，主机传输少 6.56%，新到请求 P95 完成时间却延长 2.39%。

## 两批开发结果

[完整数据表](joint_tables.md) · [逐请求配对](joint_report.json)。两个已知负载共 48 条会话，每条计时两次。每秒达标定义为满足整条流时限的次数除以这四轮从开始到排空的总秒数。

| 策略 | 达标次数 / 96 | 每秒达标 | 每轮主机传输 GB | 原有非保护流平均完成 ms | 新到 P95 完成 ms |
|---|---:|---:|---:|---:|---:|
| 普通排队 order | 44 | 3.220 | 68.75 | 903 | 2934 |
| 暂借末段 need | 54 | 3.755 | 85.06 | 1013 | 3012 |
| 暂存者优先 protect | 54 | 3.745 | 75.58 | 929 | 3047 |
| 重入与确认同一步 joint | 64 | 4.519 | 77.85 | 926 | 3041 |
| 重入按首项顺序 joint_fifo | 64 | 4.528 | 77.85 | 926 | 3041 |

1. **同一算法只改入场优先级。** joint 相对 protect 挽回 12 次，失去 2 次。每秒达标提高 20.68%，主机传输增加 3.01%。10 个调度步中同时发生 12 次重入、10 次暂存确认，最终分别有 12 次、8 次达标。全部提前服务中第二项间隔超时由 14/28 降至 4/36。保留多请求预算检查时，joint_checked 对 relay 的每秒达标也提高 24.78%。
2. **与先前最强的临时借用比较。** joint 相对 need 多达标 10 次，没有其他请求从达标变为失约。每秒达标提高 20.34%，排空时间只缩短 1.51%。主机传输减少 8.47%，原有非保护会话平均完成时间缩短 8.55%，新到 P95 完成延长 0.96%。固定时钟下改变时限，共 105 组中 80 组每秒达标更高。相对普通排队，主机传输仍增加 13.23%。
3. **适用范围。** 对 need 的增益全部来自 R24。没有投机进度的 16 次观测在所有组都超时。三种联合策略让完全相同的请求达标，重入者按先来先服务足以复现这里的结果。没有证据表明需要复杂的预测器。后续应先冻结简化方法，换未经挑选的种子，再检验持续到达、不同投机深度和自然结束。上述数字只描述指定输出上限的暂停会话，不包含预填充和初始快照。

### 谁付出了延迟代价

![同一步重入与确认，两个会话的交付时间线](joint_timeline.png)

第 53 批正序运行的两条请求。上图 relay 分给请求 22 一个完整槽，请求 12 的第二项因此比自己的时限晚约 17 ms。下图 joint_checked 在 1129 ms 先让 12 重入，22 在暂存区完成第一项。12 的间隔从 767 缩短到 724 ms，22 的间隔从 42 延长到 618 ms，两者均达标。这是对两次实测运行的展示，不能从横线长度推算 GPU 内核重叠时间。

[作图代码](joint_timeline.py)读取主机时钟，依赖 Pillow 和 Lato 字体。[完整复核](verify_joint.sh)同时检查第 1–54 批。第 49–52 批的旧代码从仓库历史 4ad16ce0 读取，也可在工作目录下保留 source_4ad16ce0/relay.py。

```bash
export CUDA_VISIBLE_DEVICES=""
python -B "$N/joint_timeline.py" .
bash "$N/verify_joint.sh" .
```
